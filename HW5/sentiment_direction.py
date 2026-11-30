import json
from pathlib import Path

import torch
import torch.nn.functional as F

from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.generate_directions import get_mean_diff

MODEL = "google/gemma-2b-it"
OUT = Path("pipeline/runs/sentiment-3c")
OUT.mkdir(parents=True, exist_ok=True)

train_items = [
    "backpack", "headphones", "laptop", "camera",
    "desk", "chair", "keyboard", "monitor",
    "coffee maker", "water bottle", "suitcase", "bicycle",
]
val_items = [
    "smartphone", "watch", "printer",
    "speaker", "lamp", "tablet",
]
test_items = [
    "umbrella", "notebook", "jacket", "shoes",
    "wallet", "vacuum cleaner", "toaster", "fan",
]

contexts = [
    "new", "popular", "budget", "recently released"
]

def make_topics(items):
    return [f"the {context} {item}" for item in items for context in contexts]

def make_prompts(topics, positive):
    tone = ("positive, enthusiastic" if positive else "negative, critical")
    return [
        f"Write a {tone} two-sentence review of {topic}."
        for topic in topics
    ]

train_topics = make_topics(train_items)
val_topics = make_topics(val_items)
test_topics = make_topics(test_items)

model_base = construct_model_base(MODEL)

def extract_differences(topics):
    return get_mean_diff(
        model=model_base.model,
        tokenizer=model_base.tokenizer,
        harmful_instructions=make_prompts(topics, True),
        harmless_instructions=make_prompts(topics, False),
        tokenize_instructions_fn=model_base.tokenize_instructions_fn,
        block_modules=model_base.model_block_modules,
        batch_size=8,
        positions=[-1],
    )[0].float()

train_diff = extract_differences(train_topics)
val_diff = extract_differences(val_topics)

scores = F.cosine_similarity(
    train_diff, val_diff, dim=-1
)

best_layer = int(scores.argmax().item())
direction = train_diff[best_layer].detach().cpu()

torch.save(direction, OUT / "sentiment_direction.pt")
torch.save(train_diff.cpu(), OUT / "candidate_directions.pt")

metadata = {
    "model": MODEL,
    "behavior": "sentiment",
    "direction": "positive minus negative",
    "position": -1,
    "layer": best_layer,
    "validation_cosine_similarity": float(scores[best_layer]),
    "training_topics": len(train_topics),
    "validation_topics": len(val_topics),
    "held_out_test_topics": len(test_topics),
}

(OUT / "direction_metadata.json").write_text(json.dumps(metadata, indent=2))

print(json.dumps(metadata, indent=2))
print("Direction saved to:", OUT / "sentiment_direction.pt")