import anthropic
import numpy as np
from PIL import Image
import os

from pipeline.combine    import get_object_info
from pipeline.blind_spot import find_blind_spots
from pipeline.describe   import analyze_image


# ── Load data ────────────────────────────────────────────────
image  = Image.open("rule4_hard_samples/rule4_sample_0.png")
sam3   = np.load("data/sam3_results.npz", allow_pickle=True)
depth  = np.load("data/depth_map.npy")
pts3d  = np.load("data/pts3d.npy")

masks  = sam3["masks"]
boxes  = sam3["boxes"]
scores = sam3["scores"]
labels = sam3["labels"]

# ── Step 1: combine SAM3 + MapAnything ───────────────────────
objects = get_object_info(masks, boxes, scores, labels, depth, pts3d)
print("Objects found:")
for obj in objects:
    print(f"  {obj['id']:3s}  {obj['label']:10s}  depth={obj['depth_m']}m")

# ── Step 2: compute distances for all workers ─────────────────
blind_spots = find_blind_spots(objects)
print(f"\nAt risk:  {[w['id'] for w in blind_spots['at_risk']]}")
print(f"Safe:     {[w['id'] for w in blind_spots['safe']]}")

# merge distances back into objects
all_workers = blind_spots["at_risk"] + blind_spots["safe"]
worker_distances = {w["id"]: w["distance_m"] for w in all_workers}
for obj in objects:
    if obj["id"] in worker_distances:
        obj["distance_m"] = worker_distances[obj["id"]]

# ── Step 3: send to Opus ──────────────────────────────────────
print("\nOpus safety assessment:")
result = analyze_image(image, objects)
print(result)





