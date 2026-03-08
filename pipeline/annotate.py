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

# pipeline/crop.py
def crop_and_mask(image, mask, box, padding=20, mask_background=True):
    """
    Crop a detected object from the image, optionally blacking out
    everything outside its SAM3 mask.

    Args:
        image            : PIL Image (original full image)
        mask             : [H, W] boolean numpy array from SAM3
        box              : [x1, y1, x2, y2] in pixels
        padding          : pixels to add around the bounding box
        mask_background  : if True, black out pixels outside the mask
                           if False, keep the full background in the crop

    Returns:
        PIL Image of the cropped region
    """
    img_np = np.array(image)

    if mask_background:
        # black out everything outside the mask
        masked = img_np.copy()
        masked[~mask] = 0
    else:
        # keep full image, just crop to box
        masked = img_np

    # crop to bounding box with padding
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = img_np.shape[:2]

    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    cropped = masked[y1:y2, x1:x2]

    return Image.fromarray(cropped)


def crop_all_detections(image, objects, masks, padding=20, mask_background=True):
    """
    Crop each detection from the image using its SAM3 mask.

    Args:
        image            : PIL Image (original full image)
        objects          : list of dicts from get_object_info()
        masks            : [N, H, W] boolean numpy array (original resolution)
        padding          : pixels to add around each bounding box
        mask_background  : passed through to crop_and_mask()

    Returns:
        objects list with "crop" key added to each dict
    """
    img_np = np.array(image)
    img_h, img_w = img_np.shape[:2]

    for obj in objects:
        i = obj["mask_idx"]
        mask = masks[i]

        # resize mask back to image resolution if needed
        if mask.shape != (img_h, img_w):
            from scipy.ndimage import zoom
            h_ratio = img_h / mask.shape[0]
            w_ratio = img_w / mask.shape[1]
            mask = zoom(mask.astype(float), (h_ratio, w_ratio), order=0) > 0.5

        obj["crop"] = crop_and_mask(
            image,
            mask,
            obj["box"],
            padding=padding,
            mask_background=mask_background,
        )

    return objects