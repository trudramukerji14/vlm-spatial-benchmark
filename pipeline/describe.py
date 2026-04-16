# pipeline/describe.py

import os
import anthropic
from pipeline.prompts import GROUNDED_PROMPT_TEMPLATE
from PIL import Image, ImageDraw
import io
import base64


def highlight_worker(image, box, color="yellow", width=4):
    """
    Draw a highlighted rectangle around a specific worker
    in the full image, preserving spatial context.

    Args:
        image : PIL Image (original full image)
        box   : [x1, y1, x2, y2] in pixels
        color : outline color
        width : outline thickness

    Returns:
        PIL Image with highlighted bounding box
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = [int(v) for v in box]
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    return img


def image_to_base64(image):
    """Convert PIL image to base64 string for Anthropic API calls."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def build_distances_str(objects):
    """
    Build a human-readable distance summary to inject into the prompt.

    Example output:
        W0 (worker): 5.2m from nearest machine
        W1 (worker): 1.22m from nearest machine  ← AT RISK
        W2 (worker): 7.1m from nearest machine
        M0 (excavator): reference machine
    """
    lines = []
    for obj in objects:
        if obj["label"] == "worker":
            dist = obj.get("distance_m", "unknown")
            if dist != "unknown" and dist <= 2.0:
                flag = "  ← AT RISK"
            else:
                flag = ""
            lines.append(
                f"{obj['id']} (worker): {dist}m from nearest machine{flag}"
            )
        else:
            lines.append(
                f"{obj['id']} ({obj['label']}): reference machine"
            )
    return "\n".join(lines)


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