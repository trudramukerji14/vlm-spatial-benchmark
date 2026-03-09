import anthropic
import numpy as np
from PIL import Image
import os


from pipeline.combine    import get_object_info
from pipeline.blind_spot import find_blind_spots
from pipeline.crop       import crop_all_detections
from pipeline.describe   import describe_all_crops, reason_blind_spots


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

# ── Step 2: compute blind spots ──────────────────────────────
blind_spots = find_blind_spots(objects)
print(f"\nAt risk:  {[w['id'] for w in blind_spots['at_risk']]}")
print(f"Safe:     {[w['id'] for w in blind_spots['safe']]}")

# ── merge distance_m back into objects ────────────────────────
at_risk_ids = {w["id"]: w["distance_m"] for w in blind_spots["at_risk"]}
for obj in objects:
    if obj["id"] in at_risk_ids:
        obj["distance_m"] = at_risk_ids[obj["id"]]

# verify it merged correctly
print("\nDistances after merge:")
for obj in objects:
    print(f"  {obj['id']}: distance_m={obj.get('distance_m', 'N/A')}")

# ── Step 3: crop each detection ──────────────────────────────
objects = crop_all_detections(image, objects, masks)
print(f"\nCropped {len(objects)} detections")

# ── Step 4: describe each worker crop with Opus ──────────────
api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise EnvironmentError(
        "ANTHROPIC_API_KEY not set. Add it to your environment:\n"
        "  export ANTHROPIC_API_KEY=your_key_here"
    )

client = anthropic.Anthropic(api_key=api_key)
objects = describe_all_crops(objects, client)
print("\nWorker descriptions:")
for obj in objects:
    if obj["label"] == "worker":
        print(f"  {obj['id']}: {obj.get('description', 'N/A')}")

# ── Step 5: reason with Haiku ────────────────────────────────
print("\nHaiku safety assessment:")
result = reason_blind_spots(objects, objects, client)
print(result)





