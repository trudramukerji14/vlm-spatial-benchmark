# pipeline/combine.py

import numpy as np
from scipy.ndimage import zoom


def resize_mask(mask, target_shape):
    """Resize a boolean mask to match depth map shape."""
    h_ratio = target_shape[0] / mask.shape[0]
    w_ratio = target_shape[1] / mask.shape[1]
    resized = zoom(mask.astype(float), (h_ratio, w_ratio), order=0)
    return resized > 0.5

def filter_detections(objects, img_h, img_w, min_score=0.75, min_box_area=2500, max_height_ratio=0.6):
    """
    Filter out bad detections: low confidence, tiny boxes, 
    full-frame boxes, and workers inside machinery bounding boxes.
    """
    machines = [o for o in objects if o["label"] != "worker"]
    
    filtered = []
    for obj in objects:
        box = obj["box"]
        w = box[2] - box[0]
        h = box[3] - box[1]
        area = w * h
        
        # skip low confidence workers
        if obj["label"] == "worker" and obj["score"] < min_score:
            continue
        
        # skip tiny boxes
        if obj["label"] == "worker" and area < min_box_area:
            continue
        
        # skip boxes that span most of the image height
        if obj["label"] == "worker" and h > max_height_ratio * img_h:
            continue
        
        # skip workers whose box center falls inside a machinery box (likely operator)
        if obj["label"] == "worker":
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            inside_machine = False
            for m in machines:
                mb = m["box"]
                if mb[0] <= cx <= mb[2] and mb[1] <= cy <= mb[3]:
                    inside_machine = True
                    break
            if inside_machine:
                continue
        
        filtered.append(obj)
    
    return filtered

def get_object_info(masks, boxes, scores, labels, depth, pts3d):
    """
    Combine SAM3 detections with MapAnything depth.
    
    Args:
        masks  : [N, H, W] boolean numpy array
        boxes  : [N, 4] XYXY pixel coordinates
        scores : [N] confidence scores
        labels : [N] string labels e.g. ['worker', 'worker', 'excavator']
        depth  : [H, W] metric depth in meters
        pts3d  : [H, W, 3] 3D point cloud in meters

    Returns:
        list of dicts, one per detection
    """
    depth_h, depth_w = depth.shape
    img_h, img_w = masks.shape[1], masks.shape[2]

    objects = []
    worker_id = 0
    machine_id = 0

    for i, (mask, box, score, label) in enumerate(zip(masks, boxes, scores, labels)):

        # assign stable ID
        label = str(label)
        if label == "worker":
            tag = f"W{worker_id}"
            worker_id += 1
        else:
            tag = f"M{machine_id}"
            machine_id += 1

        # resize mask to match depth map resolution
        mask_resized = resize_mask(mask, (depth_h, depth_w))

        # sample depth values inside the mask
        depth_vals = depth[mask_resized]
        valid_depth_vals = depth_vals[depth_vals > 0.1]  # filter zeros

        if len(valid_depth_vals) < 5:
            continue  # not enough valid pixels

        median_depth = np.median(valid_depth_vals)
        valid_mask = mask_resized & (depth > 0.1)
        centroid_3d = pts3d[valid_mask].mean(axis=0).tolist()

        # image region (left / center / right thirds)
        cx = (box[0] + box[2]) / 2
        if cx < img_w / 3:
            region = "left"
        elif cx < 2 * img_w / 3:
            region = "center"
        else:
            region = "right"

        objects.append({
            "id":           tag,
            "label":        label,
            "score":        round(float(score), 2),
            "depth_m":      round(float(median_depth), 2),
            "centroid_3d":  [round(v, 2) for v in centroid_3d],
            "image_region": region,
            "box":          [int(v) for v in box],
            "mask_idx":     i,
        })
    objects = filter_detections(objects, img_h, img_w)
    return objects

def get_scene_objects(masks_dict, boxes_dict, scores_dict, labels_dict, depth_dict, pts3d_dict):
    """Combine SAM3 + MapAnything outputs across all images."""
    all_objects = {}
    for file_name in depth_dict.keys():
        all_objects[file_name] = get_object_info(
            masks_dict[file_name],
            boxes_dict[file_name],
            scores_dict[file_name],
            labels_dict[file_name],
            depth_dict[file_name],
            pts3d_dict[file_name],
        )
    return all_objects

