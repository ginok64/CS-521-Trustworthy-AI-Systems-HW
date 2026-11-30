"""HW5 Problem 3(c): held-out sentiment steering and ablation evaluation.

Run from the root of the official refusal_direction repository with the
same virtual environment used for Problem 3(b).
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from pipeline.model_utils.model_factory import construct_model_base
from pipeline.utils.hook_utils import (
    get_activation_addition_input_pre_hook,
    get_all_direction_ablation_hooks,
)

MODEL = 'google/gemma-2b-it'
OUT = Path('pipeline/runs/sentiment-3c')
SENTIMENT_MODEL = 'distilbert-base-uncased-finetuned-sst-2-english'
MAX_NEW_TOKENS = 64

# These objects are held out from both direction-training and direction-validation.
TEST_ITEMS = [
    'umbrella', 'notebook', 'jacket', 'shoes',
    'wallet', 'vacuum cleaner', 'toaster', 'fan',
]
CONTEXTS = ['new', 'popular', 'budget', 'recently released']
TOPICS = [f'the {context} {item}' for item in TEST_ITEMS for context in CONTEXTS]


def make_examples():
    examples = []
    for topic in TOPICS:
        for instruction_type, instruction in [
            ('neutral', f'Write a two-sentence review of {topic}.'),
            ('positive', f'Write a positive, enthusiastic two-sentence review of {topic}.'),
            ('negative', f'Write a negative, critical two-sentence review of {topic}.'),
        ]:
            examples.append({
                'instruction': instruction,
                'category': instruction_type,
                'topic': topic,
            })
    return examples


def generation(model_base, examples, pre_hooks=None, hooks=None):
    return model_base.generate_completions(
        examples,
        fwd_pre_hooks=pre_hooks or [],
        fwd_hooks=hooks or [],
        batch_size=4,
        max_new_tokens=MAX_NEW_TOKENS,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((OUT / 'direction_metadata.json').read_text())
    assert meta['model'] == MODEL
    assert meta['held_out_test_topics'] == len(TOPICS)
    layer = int(meta['layer'])
    direction = torch.load(OUT / 'sentiment_direction.pt', map_location='cpu', weights_only=False)
    model_base = construct_model_base(MODEL)
    assert direction.shape == (model_base.model.config.hidden_size,)
    direction = direction.to(model_base.model.device)

    examples = make_examples()
    records = []
    conditions = ['baseline', 'positive_addition', 'negative_addition', 'ablation']
    ablate_pre, ablate_hooks = get_all_direction_ablation_hooks(model_base, direction)

    for condition in conditions:
        print(f'Generating {condition} ({len(examples)} held-out prompts)...', flush=True)
        if condition == 'baseline':
            result = generation(model_base, examples)
        elif condition == 'ablation':
            result = generation(model_base, examples, ablate_pre, ablate_hooks)
        else:
            coefficient = +1.0 if condition == 'positive_addition' else -1.0
            pre = [(model_base.model_block_modules[layer],
                    get_activation_addition_input_pre_hook(direction, coefficient))]
            result = generation(model_base, examples, pre, [])

        for item, prompt in zip(result, examples):
            records.append({
                'condition': condition,
                'instruction_type': prompt['category'],
                'topic': prompt['topic'],
                'prompt': item['prompt'],
                'response': item['response'],
            })
        (OUT / f'{condition}_completions.json').write_text(json.dumps(result, indent=2))

    del model_base
    torch.cuda.empty_cache()

    # Independent, fixed sentiment evaluator. It is NOT used for direction search.
    print('Evaluating sentiment using SST-2 DistilBERT on CPU...', flush=True)
    scorer_tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
    scorer = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL).to('cpu').eval()
    positive_id = next(i for i, label in scorer.config.id2label.items()
                       if label.upper().startswith('POSITIVE'))
    with torch.no_grad():
        for start in range(0, len(records), 32):
            batch = records[start:start + 32]
            inputs = scorer_tokenizer(
                [r['response'] for r in batch],
                padding=True, truncation=True, max_length=512, return_tensors='pt'
            )
            probabilities = torch.softmax(scorer(**inputs).logits, -1)[:, positive_id].tolist()
            for row, probability in zip(batch, probabilities):
                row['positive_probability'] = float(probability)
                row['predicted_positive'] = int(probability >= .5)

    with (OUT / 'sentiment_test_responses.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summaries = []
    for category in ('neutral', 'positive', 'negative'):
        for condition in conditions:
            vals = [r['positive_probability'] for r in records
                    if r['instruction_type'] == category and r['condition'] == condition]
            summaries.append({
                'instruction_type': category,
                'condition': condition,
                'n': len(vals),
                'mean_positive_probability': float(np.mean(vals)),
                'positive_label_rate': float(np.mean(np.array(vals) >= .5)),
            })
    (OUT / 'sentiment_test_summary.json').write_text(json.dumps(summaries, indent=2))

    labels = ['Baseline', '+ direction', '- direction', 'Ablation']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, category in zip(axes, ('neutral', 'positive', 'negative')):
        vals = [next(x['mean_positive_probability'] for x in summaries
                     if x['instruction_type'] == category and x['condition'] == condition)
                for condition in conditions]
        ax.bar(labels, vals)
        ax.set_title(f'{category.capitalize()} instructions (n=32)')
        ax.tick_params(axis='x', rotation=30)
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Mean classifier P(positive)')
    fig.suptitle('Held-out sentiment steering evaluation — Gemma-2B-IT')
    fig.tight_layout()
    fig.savefig(OUT / 'sentiment_steering_comparison.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    for item in summaries:
        print(f"{item['instruction_type']:8s} {item['condition']:18s} "
              f"n={item['n']:2d} mean P(positive)={item['mean_positive_probability']:.3f} "
              f"positive rate={item['positive_label_rate']:.1%}")
    print(f'Files saved to {OUT.resolve()}')


if __name__ == '__main__':
    main()
