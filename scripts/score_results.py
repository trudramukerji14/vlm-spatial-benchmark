"""
Scoring tool for VLM safety analysis results.

Scores each VLM response independently against ground truth using Claude Haiku as judge.
Supports comparing two results files (e.g. grounded vs ungrounded).

Usage:
    python scripts/score_results.py --results_file path/to/results.json
    python scripts/score_results.py --baseline path/to/baseline.json --grounded path/to/grounded.json
"""
import argparse
import json
import os
from pathlib import Path

from pipeline.prompts import JUDGE_PROMPT


def auto_score(entry: dict, client) -> dict:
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
    scores = {"score": 0, "reasoning": ""}

    for line in text.splitlines():
        if line.startswith("SCORE:"):
            try:
                scores["score"] = int(line.split(":")[1].strip())
            except ValueError:
                pass
        elif line.startswith("REASONING:"):
            scores["reasoning"] = line.split(":", 1)[1].strip()

    return scores


def score_file(results_path: Path, client) -> list:
    with open(results_path) as f:
        results = json.load(f)

    for entry in results:
        if "score" in entry:
            print(f"[#{entry['index']}] Already scored, skipping")
            continue
        if "vlm_response" not in entry:
            print(f"[#{entry['index']}] No VLM response, skipping")
            continue

        print(f"[#{entry['index']}] Scoring...", end=" ", flush=True)
        scores = auto_score(entry, client)
        entry["score"] = scores
        print(f"score={scores['score']}/10  — {scores['reasoning']}")

        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

    return results


def print_summary(label: str, results: list):
    scored = [e for e in results if "score" in e]
    if not scored:
        print(f"{label}: no scored entries")
        return
    n = len(scored)
    avg_score = sum(e["score"]["score"] for e in scored) / n
    print(f"{label}: n={n}  avg_score={avg_score:.2f}/10")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_file", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--grounded", type=Path, default=None)
    args = parser.parse_args()

    import anthropic
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set.")
    client = anthropic.Anthropic(api_key=api_key)

    if args.results_file:
        results = score_file(args.results_file, client)
        print()
        print_summary(args.results_file.name, results)

    elif args.baseline and args.grounded:
        print(f"=== Baseline: {args.baseline.name} ===")
        baseline_results = score_file(args.baseline, client)
        print(f"\n=== Grounded: {args.grounded.name} ===")
        grounded_results = score_file(args.grounded, client)

        print("\n=== Summary ===")
        print_summary("Baseline", baseline_results)
        print_summary("Grounded", grounded_results)

    else:
        parser.error("Provide --results_file or both --baseline and --grounded")


if __name__ == "__main__":
    main()
