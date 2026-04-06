import numpy as np

def find_blind_spots(objects, danger_radius_m=2.0):
    """
    Given a list of objects with 3D centroids, compute the distance
    from each worker to the nearest machine and classify as at_risk
    or safe based on danger_radius_m.

    Returns:
        {
            "at_risk": [...workers within danger_radius_m...],
            "safe":    [...workers beyond danger_radius_m...]
        }
        All workers have "distance_m" and "nearest_machine" added.
    """
    machines = [o for o in objects if o["label"] != "worker"]
    workers  = [o for o in objects if o["label"] == "worker"]

    #at_risk = []
    #safe    = []
    with_dist = []

    for worker in workers:
        w_pos = np.array(worker["centroid_3d"])

        # find distance to nearest machine
        min_dist = float("inf")
        nearest_machine = None
        for machine in machines:
            m_pos = np.array(machine["centroid_3d"])
            dist  = np.linalg.norm(w_pos - m_pos)
            if dist < min_dist:
                min_dist = dist
                nearest_machine = machine["label"]

        worker_with_dist = {
            **worker,
            "nearest_machine": nearest_machine,
            "distance_m": round(min_dist, 2),
        }

        #if min_dist <= danger_radius_m:
            #at_risk.append(worker_with_dist)
        #else:
            #safe.append(worker_with_dist)
        with_dist.append(worker_with_dist)

    return with_dist