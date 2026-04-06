# pipeline/describe.py

import os
import anthropic
from pipeline.highlight import highlight_worker, image_to_base64, build_distances_str


def analyze_image(image, objects, model="claude-opus-4-6"):
    """
    Send the full image with metric distances to Opus for safety analysis.
    Highlights each worker in the image before sending.

    Args:
        image   : PIL Image (original full image)
        objects : list of dicts from get_object_info() with distance_m merged in
        model   : Anthropic model to use

    Returns:
        str: Opus safety assessment
    """
    # highlight all workers in the image
    annotated = image.copy()
    for obj in objects:
        if obj["label"] == "worker":
            annotated = highlight_worker(annotated, obj["box"])

    # build distances context
    distances_str = build_distances_str(objects)

    prompt = (
    "Analyze this construction site image for safety violations.\n\n"
    "METRIC DISTANCES (measured from 3D reconstruction — use these as ground truth, do not estimate your own):\n"
    f"{distances_str}\n\n"
    "Workers are highlighted with yellow boxes in the image.\n\n"
    "A worker is AT RISK if ANY of the following apply:\n"
    "- They are close to (within 3m of) machinery (high proximity risk)\n"
    "- They are in the operator's blind spot (typically rear or sides of the machine) and near the machine\n"
    "- If they are far away from the machines than they are safe from them\n"
    "Use the metric distances as context but also apply your visual judgment about "
    "the worker's position relative to the machine's orientation and blind spots.\n\n"
    "Respond in this exact format:\n\n"
    "MACHINERY: [describe the heavy machinery visible and its orientation]\n\n"
    "AT-RISK WORKERS:\n"
    "- [brief description e.g. 'worker in orange jacket'] | "
    "Distance: [from metric data] | "
    "Reason: [proximity / blind spot / swing radius — one sentence]\n\n"
    "NOT AT RISK: [briefly list workers with their measured distances]\n\n"
    "If no workers are at risk, state: 'No violations detected.'"
)

    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    b64 = image_to_base64(annotated)

    message = client.messages.create(
        model=model,
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64,
                }},
                {"type": "text", "text": prompt},
            ]
        }]
    )
    return message.content[0].text