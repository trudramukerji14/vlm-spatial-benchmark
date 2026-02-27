"""
Scoring tool for VLM safety analysis results.

- CORRECT_WORKER and CORRECT_SPATIAL are scored automatically via Claude Haiku
- NO_FALSE_POSITIVES is scored manually (requires looking at the image)

Usage:
    python scripts/score_results.py
"""
import argparse
import json
import os
from pathlib import Path


CRITERIA = [
    ("correct_worker", "Correct worker identified?"),
    ("correct_spatial", "Correct spatial relationship (e.g. rear vs front vs side)?"),
    ("no_false_positives", "No false positives (didn't flag workers clearly not in danger)?"),
]

JUDGE_PROMPT = """
You are evaluating a VLM's construction safety analysis against a ground truth annotation.

Ground truth: {reason}

VLM Response:
{response}

Score each criterion with 0 or 1:

1. CORRECT_WORKER: Did the VLM identify the specific worker mentioned in the ground truth? (not just any worker)
2. CORRECT_SPATIAL: Did the VLM correctly describe that worker's position relative to the machine? (e.g. rear vs front vs side)
3. CORRECT_NUM: Did the VLM correctly identify the number of workers in the ground truth?
Reply in this exact format with no other text:
CORRECT_WORKER: 0 or 1
CORRECT_SPATIAL: 0 or 1
CORRECT_NUM: 0 or 1
REASONING: one sentence explaining your scores
"""


def auto_score(entry: dict) -> dict:
    """Use Haiku to score VLM response"""

    import anthropic

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY not set. Add it to your environment:\n"
            "  export ANTHROPIC_API_KEY=your_key_here"
        )
    client = anthropic.Anthropic(api_key=api_key)

    reason = entry["reason"]
    response = entry["vlm_response"]["response"]
    result = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=100,
        messages=[{
            "role": "user",
            "content": JUDGE_PROMPT.format(reason=reason, response=response)
        }]
    )

    text = result.content[0].text.strip()
    scores = {"reasoning": ""}

    for line in text.splitlines():
        if line.startswith("CORRECT_WORKER:"):
            try:
                scores["correct_worker"] = int(line.split(":")[1].strip())
            except ValueError:
                scores["correct_worker"] = 0
        elif line.startswith("CORRECT_SPATIAL:"):
            try:
                scores["correct_spatial"] = int(line.split(":")[1].strip())
            except ValueError:
                scores["correct_spatial"] = 0
        elif line.startswith("CORRECT_NUM"):
            try:
                scores["correct_num"] = int(line.split(":")[1].strip())
            except ValueError:
                scores["correct_num"] = 0
        elif line.startswith("REASONING:"):
            scores["reasoning"] = line.split(":", 1)[1].strip()

    return scores

def manual_score_entry(entry: dict) -> dict:
    """Interactively score a single entry. Returns score dict."""
    print("\n" + "=" * 60)
    print(f"Image #{entry['index']}")
    print(f"\nGround truth : {entry['reason']}")

    vlm = entry.get("vlm_response", {})
    if vlm.get("response"):
        print(f"\nVLM Response ({vlm.get('model', 'unknown')}):")
        print("-" * 40)
        print(vlm["response"])
        print("-" * 40)
    else:
        print("\n[No VLM response found]")

    scores = {}
    for key, label in CRITERIA:
        while True:
            val = input(f"\n{label} (0/1): ").strip()
            if val in ("0", "1"):
                scores[key] = int(val)
                break
            print("  Please enter 0 or 1")

    total = sum(scores.values())
    print(f"\nTotal score: {total}/3")

    notes = input("Notes (optional, press Enter to skip): ").strip()
    if notes:
        scores["notes"] = notes

    scores["total"] = total
    return scores

def main():
    parser = argparse.ArgumentParser(description="Analyze construction site safety with a VLM.")
    parser.add_argument("--folder_path", type=Path)
    args = parser.parse_args()

    folder_path = args.folder_path
    results_path = folder_path/"rule4_violations_claude-opus-4-6_results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")


    with open(results_path) as f:
        results = json.load(f)
    
    total_entries = len(results)

    summary = {'correct_worker': 0, 'correct_spatial': 0, 'correct_num': 0}
    

    for entry in results:
        if "score" in entry:
            print("Already scored...skipping")
            #adjust summary:
            summary['correct_worker'] += entry["score"]["correct_worker"]
            summary["correct_spatial"] += entry["score"]["correct_spatial"]
            summary["correct_num"] += entry["score"]["correct_num"]
            continue

        if "vlm_response" not in entry:
            print(f"[#{entry['index']}] Skipping — no VLM response")
            continue
        
        print("Auto-scoring with Haiku...", end=" ", flush=True)
        scores = auto_score(entry)
        print(f'scores are given as {scores}')
        entry["score"] = scores

        #adjust summary:
        summary['correct_worker'] += entry["score"]["correct_worker"]
        summary["correct_spatial"] += entry["score"]["correct_spatial"]
        summary["correct_num"] += entry["score"]["correct_num"]

        # Save after every image
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved.")

    print(summary)

if __name__ == "__main__":
    main()