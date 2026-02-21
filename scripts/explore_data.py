import os
import json
import math
from datasets import load_dataset
import matplotlib.pyplot as plt

hf_token = os.getenv("HF_TOKEN")

if not hf_token:
    raise EnvironmentError(
        "HF_TOKEN not found. Add it to your ~/.zshrc:\n  export HF_TOKEN=your_token_here"
    )

# ── Load dataset ──────────────────────────────────────────────────────────────
REPO_ID = "LouisChen15/ConstructionSite"
NUM_SAMPLES = 12

print(f"Loading dataset: {REPO_ID} ...")
ds = load_dataset(REPO_ID, token=hf_token)
print(ds)

split_name = list(ds.keys())[0]
split = ds[split_name]

print(f"\nUsing split: '{split_name}' ({len(split)} samples)")
print(f"Features: {split.features}")

image_col = "image"
label_col = "rule_4_violation"

# ── Filter to rule 4 violations ───────────────────────────────────────────────
rule4_samples = split.filter(lambda x: x["rule_4_violation"] is not None)
samples = rule4_samples.select(range(NUM_SAMPLES))

# ── Save images and metadata ──────────────────────────────────────────────────
output_dir = "rule4_samples"
os.makedirs(output_dir, exist_ok=True)

output = []
for i, sample in enumerate(samples):
    output.append({
        "index": i,
        "image_id": sample["image_id"],
        "reason": sample["rule_4_violation"]["reason"],
        "image_caption": sample["image_caption"],
        "view": sample["view"],
        "camera_distance": sample["camera_distance"],
    })
    sample["image"].save(f"{output_dir}/rule4_sample_{i}.png")

with open(f"{output_dir}/rule4_violations.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"Saved {NUM_SAMPLES} images and rule4_violations.json to {output_dir}/")

# ── Plot grid ─────────────────────────────────────────────────────────────────
cols = 4
rows = math.ceil(NUM_SAMPLES / cols)
fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
axes = axes.flatten()

for i, sample in enumerate(samples):
    img = sample[image_col]
    axes[i].imshow(img)
    axes[i].set_title(f"#{i}", fontsize=10)
    axes[i].axis("off")

for j in range(i + 1, len(axes)):
    axes[j].axis("off")

plt.suptitle(f"{REPO_ID} — rule_4_violation samples", fontsize=13)
plt.tight_layout()
plt.savefig(f"{output_dir}/grid.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved grid.png")

