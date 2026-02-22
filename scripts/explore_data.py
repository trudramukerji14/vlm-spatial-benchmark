import argparse
import anthropic
import os
import json
import math
import matplotlib.pyplot as plt

from datasets import load_dataset
from pathlib import Path



def count_workers_in_caption(caption: str, client) -> int:
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=20,
        messages=[{
            "role": "user",
            "content": f"How many workers are mentioned in this caption? Reply with just a number.\n\n{caption}"
        }]
    )
    try:
        return int(response.content[0].text.strip())
    except ValueError:
        return 1  # default to 1 if parsing fails


def main():
    parser = argparse.ArgumentParser(description="Sample hard multi-worker rule4 violation images.")
    parser.add_argument("--candidates", type=int, default=100, help="How many samples to screen (default: 100)")
    parser.add_argument("--samples", type=int, default=12, help="Max hard samples to save (default: 12)")
    parser.add_argument("--min-workers", type=int, default=2, help="Minimum worker count to keep (default: 2)")
    parser.add_argument("--output", type=str, default="rule4_hard_samples", help="Output directory (default: rule4_hard_samples)")
    args = parser.parse_args()

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise EnvironmentError(
            "HF_TOKEN not found. Add it to your ~/.zshrc:\n  export HF_TOKEN=your_token_here"
        )

    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if not anthropic_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY not set. Add it to your environment:\n"
            "  export ANTHROPIC_API_KEY=your_key_here"
        )


    # ── Load dataset ──────────────────────────────────────────────────────────────
    REPO_ID = "LouisChen15/ConstructionSite"
    print(f"Loading dataset: {REPO_ID} ...")
    ds = load_dataset(REPO_ID, token=hf_token)

    split_name = list(ds.keys())[0]
    split = ds[split_name]

    print(f"\nUsing split: '{split_name}' ({len(split)} samples)")
    print(f"Features: {split.features}")

    image_col = "image"
    label_col = "rule_4_violation"

    # ── Filter to rule 4 violations ───────────────────────────────────────────────
    rule4_samples = split.filter(lambda x: x["rule_4_violation"] is not None)
    print(f"Rule 4 violations: {len(rule4_samples)} samples")

    candidates = rule4_samples.select(range(min(args.candidates, len(rule4_samples))))
    print(f"Screening {len(candidates)} candidates...\n")

    # ── Filter for number of workers ───────────────────────────────────────────────
    client = anthropic.Anthropic(api_key=anthropic_key)
    hard = []

    for i, sample in enumerate(candidates):
        caption = sample.get("image_caption", "")

        count = count_workers_in_caption(caption, client)
        if count >= args.min_workers:
                hard.append(sample)

        if len(hard) >= args.samples:
                print(f"\nReached target of {args.samples} hard samples early.")
                break
        
    print(f"\nFound {len(hard)} hard samples (≥{args.min_workers} workers)")
    if not hard:
        print("No hard samples found. Try increasing --candidates or lowering --min-workers.")
        return
    
    # Cap to requested number
    hard = hard[: args.samples]


    # ── Save images and metadata ──────────────────────────────────────────────────
    output_dir = Path(args.output)
    os.makedirs(output_dir, exist_ok=True)

    output = []
    for i, sample in enumerate(hard):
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

    print(f"Saved {len(hard)} images and rule4_violations.json to {output_dir}/")

    # ── Plot grid ─────────────────────────────────────────────────────────────
    cols = 4
    rows = math.ceil(len(hard) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten()

    for i, sample in enumerate(hard):
        axes[i].imshow(sample["image"])
        axes[i].set_title(f"#{i}", fontsize=10)
        axes[i].axis("off")

    for j in range(len(hard), len(axes)):
        axes[j].axis("off")

    plt.suptitle(f"{REPO_ID} — rule_4_violation hard samples (≥{args.min_workers} workers)", fontsize=13)
    plt.tight_layout()
    grid_path = output_dir / "grid.png"
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved grid.png")

if __name__ == "__main__":
    main()