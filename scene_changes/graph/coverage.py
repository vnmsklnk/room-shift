"""Measure how much of each reference instance is visible in the later RGB-D cloud."""

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import reference, transform
from scene_changes.features.proposals import bbox
from scene_changes.features.source_visibility import coverage
from scene_changes.geometry import rigid


@lru_cache(maxsize=1)
def source_mesh(scan):
    _, mesh, ids = reference(scan)
    return mesh, ids, cKDTree(mesh)


def coverage_measurements(ref, rev, cloud):
    mesh, ids, tree = source_mesh(ref)
    sample = cloud[::5]
    extra = np.eye(4)
    for radius in (0.12, 0.07, 0.045):
        aligned = transform(sample, extra)
        d, j = tree.query(aligned)
        valid = d < radius
        if valid.sum() > 30:
            extra = rigid(aligned[valid], mesh[j[valid]]) @ extra
    q = transform(cloud, extra)
    d, j = tree.query(q)
    owners = ids[j]
    near, _ = cKDTree(q).query(mesh)
    prior = coverage(ref, rev)
    out = {}
    for k in np.unique(ids):
        if k <= 0:
            continue
        use = ids == k
        hits = cloud[(owners == k) & (d < 0.065)]
        adjusted = transform(mesh[use], np.linalg.inv(extra))
        out[str(k)] = {
            "n": len(hits),
            "near": float((near[use] < 0.045).mean()),
            "coverage": prior[str(k)],
            "box": bbox(adjusted).tolist(),
            "robust": np.quantile(hits, [0.002, 0.998], axis=0).ravel().tolist()
            if len(hits)
            else None,
        }
    return out
