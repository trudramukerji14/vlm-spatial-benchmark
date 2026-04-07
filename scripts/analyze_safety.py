"""
Analyze construction site images for safety violations using Claude or Gemini.

Usage:
    python scripts/analyze_safety.py <image_path> [--provider claude|gemini] [--model MODEL]

Examples:
    python scripts/analyze_safety.py site.jpg
    python scripts/analyze_safety.py site.jpg --provider gemini
    python scripts/analyze_safety.py site.jpg --provider claude --model claude-opus-4-6
    python scripts/analyze_safety.py site.jpg --provider gemini --model gemini-2.0-flash
"""

import argparse
import base64
import os
import json
import numpy as np
from datetime import datetime
from pathlib import Path


PROMPT = (
    "Analyze this construction site image for safety violations.\n\n"
    "Respond in this exact format:\n\n"
    "MACHINERY: [describe the heavy machinery visible]\n\n"
    "AT-RISK WORKERS:\n"
    "- [brief description e.g. 'worker in orange jacket'] | "
    "Position: [relative to machinery] | "
    "Danger: [one sentence]\n\n"
    "NOT AT RISK: [briefly list workers clearly outside the danger zone]\n\n"
    "If no workers are at risk, state: 'No violations detected.'"
)

MEDIA_TYPE_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

DEFAULT_MODELS = {
    "claude": "claude-opus-4-6",
    "gemini": "gemini-2.0-flash",
}


def analyze_with_claude(image_path: Path, model: str) -> str:
    import anthropic

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY not set. Add it to your environment:\n"
            "  export ANTHROPIC_API_KEY=your_key_here"
        )

    image_bytes = image_path.read_bytes()
    b64_image = base64.standard_b64encode(image_bytes).decode("utf-8")
    media_type = MEDIA_TYPE_MAP.get(image_path.suffix.lower(), "image/jpeg")

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model,
        max_tokens=256,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": b64_image,
                        },
                    },
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
    )
    return message.content[0].text


def analyze_with_gemini(image_path: Path, model: str) -> str:
    from google import genai
    from google.genai import types
    from PIL import Image

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not set. Add it to your environment:\n"
            "  export GEMINI_API_KEY=your_key_here"
        )

    client = genai.Client(api_key=api_key)
    image = Image.open(image_path)

    response = client.models.generate_content(
        model=model,
        contents=[image, PROMPT],
        config=types.GenerateContentConfig(max_output_tokens=1024),
    )
    return response.text

def run_batch(folder: Path, provider: str, model: str):
    """Process all images in folder using rule4_violations.json as ground truth."""

    violations_path = folder / "rule4_violations.json"
    with open(violations_path) as f:
        violations = json.load(f)
    
    output_path = folder / f"rule4_violations_{model}_results.json"

    #load if path exists:
    if output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        print(f"Resuming from existing results file: {output_path}")
    else:
        results = violations #start from original data
    
    #Look-up table
    results_by_index = {entry["index"]: entry for entry in results}

    for entry in results:
        index = entry["index"]
        image_path = folder / f"rule4_sample_{index}.png"

        #Skip if processed
        if 'vlm_response' in entry:
            print('already processed!')
            continue

        #Check if image path exists
        if not image_path.exists():
            print("image path not found")
            continue
        
        if provider == 'claude':
            response = analyze_with_claude(image_path, model)
        else:
             response = analyze_with_gemini(image_path, model)

        entry["vlm_response"] = {
            "provider": provider,
            "model": model,
            "response": response,
            "timestamp": datetime.utcnow().isoformat(),
        }
        print("done")

        # Save after every image so progress is never lost
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_path}")

def run_batch_grounded(folder: Path, model: str):
    from pipeline.combine    import get_object_info
    from pipeline.blind_spot import find_blind_spots
    from pipeline.describe   import analyze_image
    from PIL import Image

    sam3 = np.load("data/twelve_samples/sam3_results.npz", allow_pickle=True)
    ma   = np.load("data/twelve_samples/mapanything_results.npz", allow_pickle=True)

    masks_dict  = {k.replace("masks_",  "", 1): sam3[k] for k in sam3 if k.startswith("masks_")}
    boxes_dict  = {k.replace("boxes_",  "", 1): sam3[k] for k in sam3 if k.startswith("boxes_")}
    scores_dict = {k.replace("scores_", "", 1): sam3[k] for k in sam3 if k.startswith("scores_")}
    labels_dict = {k.replace("labels_", "", 1): sam3[k] for k in sam3 if k.startswith("labels_")}
    depth_dict  = {k.replace("depth_",  "", 1): ma[k]   for k in ma   if k.startswith("depth_")}
    pts3d_dict  = {k.replace("pts3d_",  "", 1): ma[k]   for k in ma   if k.startswith("pts3d_")}

    violations_path = folder / "rule4_violations.json"
    with open(violations_path) as f:
        violations = json.load(f)

    output_path = folder / f"rule4_violations_{model}_grounded_results.json"
    if output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        print(f"Resuming from existing results file: {output_path}")
    else:
        results = violations

    for entry in results:
        index = entry["index"]
        image_name = f"rule4_sample_{index}.png"

        if "vlm_response" in entry:
            print("already processed!")
            continue

        if image_name not in masks_dict:
            print(f"No npz data for {image_name}, skipping")
            continue

        objects = get_object_info(
            masks_dict[image_name],
            boxes_dict[image_name],
            scores_dict[image_name],
            labels_dict[image_name],
            depth_dict[image_name],
            pts3d_dict[image_name],
        )

        workers_with_dist = find_blind_spots(objects)
        worker_distances = {w["id"]: w["distance_m"] for w in workers_with_dist}
        for obj in objects:
            if obj["id"] in worker_distances:
                obj["distance_m"] = worker_distances[obj["id"]]

        image = Image.open(folder / image_name)
        response = analyze_image(image, objects, model=model)
        print(response)

        entry["vlm_response"] = {
            "provider": "claude",
            "model": model,
            "response": response,
            "timestamp": datetime.now().isoformat(),
        }

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved.")

    print(f"\nResults saved to: {output_path}")

        
def main():
    parser = argparse.ArgumentParser(description="Analyze construction site safety with a VLM.")
    parser.add_argument("image", type=Path, help="Path to image file or folder (use --batch for folder)")
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process all images in folder using rule4_violations.json",
    )
    parser.add_argument(
        "--provider",
        choices=["claude", "gemini"],
        default="claude",
        help="VLM provider to use (default: claude)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name override (default: claude-opus-4-6 or gemini-2.0-flash)",
    )
    parser.add_argument(
        "--grounded",
        action="store_true",
        help="Whether to use metric grounding in API call",
    )
    args = parser.parse_args()

    model = args.model or DEFAULT_MODELS[args.provider]
    print(f"Provider : {args.provider}")
    print(f"Model    : {model}\n")

    if args.batch:
        if not args.image.is_dir():
            raise NotADirectoryError(f"Expected a folder for --batch mode: {args.image}")
        if args.grounded:
            run_batch_grounded(args.image, model)
        else:
            run_batch(args.image, args.provider, model)

    else:
        if not args.image.exists():
            raise FileNotFoundError(f"Image not found: {args.image}")
        if args.provider == "claude":
            result = analyze_with_claude(args.image, model)
        else:
            result = analyze_with_gemini(args.image, model)

        print(result)




if __name__ == "__main__":
    main()
