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