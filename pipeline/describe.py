# pipeline/describe.py
import io, base64

def describe_crop(crop, client):
    """Ask Opus to describe a single masked crop."""
    # convert PIL to base64
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    b64 = base64.standard_b64encode(buf.getvalue()).decode()
    
    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=100,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text",  "text": "Describe this construction worker briefly: clothing color, helmet color, posture, and what they appear to be doing. One sentence."},
            ]
        }]
    )
    return message.content[0].text


def describe_all_crops(crops, client):
    for crop_data in crops:
        if crop_data["label"] == "worker":  # only describe workers
            crop_data["description"] = describe_crop(crop_data["crop"], client)
    return crops


def reason_blind_spots(crops_with_descriptions, objects, client):
    # build a text summary
    lines = []
    for obj in objects:
        if obj["label"] == "worker":
            desc = next(
                (c["description"] for c in crops_with_descriptions 
                 if c["id"] == obj["id"] and "description" in c),
                "N/A"
            )
        else:
            desc = "machinery"  # skip description for machines
        lines.append(
            f"{obj['id']}: {desc} | "
            f"depth={obj['depth_m']}m | "
            f"distance_to_machine={obj.get('distance_m', 'N/A')}m"
        )
    
    summary = "\n".join(lines)
    
    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{
            "role": "user",
            "content": f"""You are a construction site safety analyst.

Here are the detected workers and their measured distances from machinery:

{summary}

A worker is AT RISK if they are within 2m of machinery.

State which workers are at risk and which are safe, referencing their description and exact distance.
"""
        }]
    )
    return message.content[0].text

