import anthropic
import numpy as np
from PIL import Image
import os
import json
from datetime import datetime

from pipeline.combine    import get_object_info
from pipeline.blind_spot import find_blind_spots
from pipeline.describe   import analyze_image


# ── Load data ────────────────────────────────────────────────
sam3 = np.load("data/twelve_samples/sam3_results.npz", allow_pickle=True)
ma   = np.load("data/twelve_samples/mapanything_results.npz", allow_pickle=True)

masks_dict  = {k.replace("masks_",  "", 1): sam3[k] for k in sam3 if k.startswith("masks_")}
boxes_dict  = {k.replace("boxes_",  "", 1): sam3[k] for k in sam3 if k.startswith("boxes_")}
scores_dict = {k.replace("scores_", "", 1): sam3[k] for k in sam3 if k.startswith("scores_")}
labels_dict = {k.replace("labels_", "", 1): sam3[k] for k in sam3 if k.startswith("labels_")}
depth_dict  = {k.replace("depth_",  "", 1): ma[k]   for k in ma   if k.startswith("depth_")}
pts3d_dict  = {k.replace("pts3d_",  "", 1): ma[k]   for k in ma   if k.startswith("pts3d_")}

with open("rule4_hard_samples/rule4_violations.json") as f:
    violations = json.load(f)
ground_truth = {e["index"]: e["reason"] for e in violations}

MODEL = "claude-opus-4-6"
results = []

# ── Per-image pipeline ────────────────────────────────────────
for idx, image_name in enumerate(masks_dict):
    print(f"\n{'='*60}")
    print(f"Image: {image_name}")

    # Step 1: combine SAM3 + MapAnything
    objects = get_object_info(
        masks_dict[image_name],
        boxes_dict[image_name],
        scores_dict[image_name],
        labels_dict[image_name],
        depth_dict[image_name],
        pts3d_dict[image_name],
    )
    print("Objects found:")
    for obj in objects:
        print(f"  {obj['id']:3s}  {obj['label']:10s}  depth={obj['depth_m']}m")

    # Step 2: compute distances for all workers
    blind_spots = find_blind_spots(objects)
    print(f"\nAt risk:  {[w['id'] for w in blind_spots['at_risk']]}")
    print(f"Safe:     {[w['id'] for w in blind_spots['safe']]}")

    # merge distances back into objects
    all_workers = blind_spots["at_risk"] + blind_spots["safe"]
    worker_distances = {w["id"]: w["distance_m"] for w in all_workers}
    for obj in objects:
        if obj["id"] in worker_distances:
            obj["distance_m"] = worker_distances[obj["id"]]

    # Step 3: send to Opus
    image = Image.open(os.path.join("rule4_hard_samples", image_name))
    print("\nOpus safety assessment:")
    response = analyze_image(image, objects, model=MODEL)
    print(response)

    results.append({
        "index": idx,
        "image_id": os.path.splitext(image_name)[0],
        "reason": ground_truth.get(idx, ""),
        "vlm_response": {
            "provider": "claude",
            "model": MODEL,
            "response": response,
            "timestamp": datetime.now().isoformat(),
        },
    })

# ── Save results ──────────────────────────────────────────────
os.makedirs("results", exist_ok=True)
out_path = f"results/twelve_samples_{MODEL}_results.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {len(results)} results to {out_path}")
