# pipeline/describe.py

import os
import anthropic
from pipeline.highlight import highlight_worker, image_to_base64, build_distances_str
from pipeline.prompts import GROUNDED_PROMPT_TEMPLATE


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

    prompt = GROUNDED_PROMPT_TEMPLATE.format(distances_str=distances_str)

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