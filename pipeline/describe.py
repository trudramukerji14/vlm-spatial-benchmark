# pipeline/describe.py

import os
import numpy as np
import anthropic
from pipeline.prompts import GROUNDED_PROMPT_TEMPLATE
from PIL import Image
import supervision as sv
import io
import base64


def annotate_image(image, objects):
    """
    Annotate workers and machines using Supervision's annotators.
    
    Args:
        image   : PIL Image
        objects : list of dicts from get_object_info() with distance_m merged in
    
    Returns:
        PIL Image with annotated bounding boxes and labels
    """
    img_array = np.array(image)
    
    boxes = []
    labels = []
    
    for obj in objects:
        boxes.append(obj["box"])
        if obj["label"] == "worker":
            dist = obj.get("distance_m", "?")
            labels.append(f"{obj['id']} ({obj['image_region']}) {dist}m")
        else:
            labels.append(f"{obj['id']} ({obj['label']})")
    
    if not boxes:
        return image
    
    detections = sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
    )
    
    box_annotator = sv.BoxAnnotator(
        color=sv.Color.YELLOW,
        thickness=3,
        color_lookup=sv.ColorLookup.INDEX,
    )
    label_annotator = sv.LabelAnnotator(
        color=sv.Color.YELLOW,
        text_color=sv.Color.BLACK,
        text_scale=0.6,
        text_thickness=1,
        text_position=sv.Position.TOP_LEFT,
        color_lookup=sv.ColorLookup.INDEX,
    )
    
    annotated = box_annotator.annotate(scene=img_array.copy(), detections=detections)
    annotated = label_annotator.annotate(
        scene=annotated, detections=detections, labels=labels
    )
    
    return Image.fromarray(annotated)


def image_to_base64(image):
    """Convert PIL image to base64 string for Anthropic API calls."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def build_distances_str(objects):
    """
    Build a human-readable distance summary to inject into the prompt.
    """
    lines = []
    for obj in objects:
        if obj["label"] == "worker":
            dist = obj.get("distance_m", "unknown")
            region = obj.get("image_region", "unknown")
            lines.append(
                f"{obj['id']} (worker, {region} side of image): {dist}m from nearest machine"
            )
        else:
            lines.append(
                f"{obj['id']} ({obj['label']}): reference machine"
            )
    return "\n".join(lines)


def analyze_image(image, objects, model="claude-opus-4-6"):
    """
    Send the full image with metric distances to Opus for safety analysis.

    Args:
        image   : PIL Image (original full image)
        objects : list of dicts from get_object_info() with distance_m merged in
        model   : Anthropic model to use

    Returns:
        str: Opus safety assessment
    """
    annotated = annotate_image(image, objects)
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