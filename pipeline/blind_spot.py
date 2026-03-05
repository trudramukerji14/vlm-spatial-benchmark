import numpy as np

def find_blind_spots(objects, danger_radius_m=2.0):
    """
    Given a list of objects with 3D centroids with the format:
    {
            "label":       str(label),
            "score":       round(float(score), 2),
            "depth_m":     round(float(median_depth), 2),
            "centroid_3d": [round(v, 2) for v in centroid_3d],
            "image_region": region,
        }
    return which workers are within danger_radius of any machine.
    """
    machines = [o for o in objects if o["label"] != "worker"]
    workers  = [o for o in objects if o["label"] == "worker"]
    
    at_risk = []
    safe    = []
    
    for worker in workers:
        w_pos = np.array(worker["centroid_3d"])
        
        # check against every machine
        for machine in machines:
            m_pos = np.array(machine["centroid_3d"])
            dist  = np.linalg.norm(w_pos - m_pos)
            
            if dist <= danger_radius_m:
                at_risk.append({
                    **worker,
                    "nearest_machine": machine["label"],
                    "distance_m": round(dist, 2),
                })
                break  # no need to check other machines
        else:
            safe.append(worker)
    
    return {"at_risk": at_risk, "safe": safe}