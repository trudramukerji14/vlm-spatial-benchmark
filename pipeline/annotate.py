from PIL import Image, ImageDraw, ImageFont
import numpy as np
import numpy as np
from PIL import Image

def annotate_image_with_ids(image, boxes, labels):
    """
    Draw numbered labels on the image so Opus can match
    'Worker 0' in the prompt to 'Worker 0' in the image.
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    
    worker_id = 0
    machine_id = 0
    
    ids = []
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = box
        
        if label == "worker":
            tag = f"W{worker_id}"
            color = "red"
            worker_id += 1
        else:
            tag = f"M{machine_id}"
            color = "cyan"
            machine_id += 1
        
        # draw box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        
        # draw label tag
        draw.rectangle([x1, y1-20, x1+30, y1], fill=color)
        draw.text((x1+2, y1-18), tag, fill="black")
        
        ids.append(tag)
    
    return img, ids
