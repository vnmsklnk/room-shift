"""Estimate local, coherent feature flow where old and new object footprints overlap."""

import numpy as np

from scene_changes.data import transform
from scene_changes.features.proposals import bbox
from scene_changes.geometry import sift_poses


def nearby_motion(obj, target, rng):
    if len(obj.tp) < 6:
        return None
    size = obj.box[3:] - obj.box[:3]
    radius = min(0.48, max(0.20, 0.42 * np.linalg.norm(size)))
    center = (obj.box[3:] + obj.box[:3]) / 2
    js = target.tree.query_ball_point(center, 0.5 * np.linalg.norm(size) + radius)
    if len(js) < 6:
        return None
    xyz, features = target.p[js], target.f[js]
    dist = np.linalg.norm(obj.tp[:, None, :] - xyz[None, :, :], axis=2)
    affinity = obj.tf @ features.T
    weights = np.where(dist < radius, affinity - 0.28 * dist, -2.0)
    j = weights.argmax(1)
    i = np.arange(len(j))
    # Reciprocal patches can occupy adjacent voxels on a continuous surface.
    back = weights.argmax(0)[j]
    ok = (weights[i, j] > 0.48) & (np.linalg.norm(obj.tp - obj.tp[back], axis=1) < 0.07)
    x, y = obj.tp[ok], xyz[j[ok]]
    if len(x) < 6:
        return None
    quality = affinity[i[ok], j[ok]]
    scores = (1 - quality) * 370
    candidates = sift_poses(x, y, scores, rng)
    strongest = None
    for p, _ in candidates:
        error = np.linalg.norm(transform(x, p) - y, axis=1)
        original = np.linalg.norm(x - y, axis=1)
        good = error < 0.065
        if (
            good.sum() < 5
            or good.mean() < 0.35
            or np.linalg.norm(np.ptp(x[good], axis=0)) < 0.095
        ):
            continue
        reduction = np.median(original[good] - error[good])
        motion = np.median(np.linalg.norm(transform(obj.src, p) - obj.src, axis=1))
        if reduction < 0.023 or motion < 0.041 or motion > radius * 1.6:
            continue
        certainty = good.mean() * min(1, good.sum() / 10) * min(1, reduction / 0.06)
        if strongest is None or certainty > strongest[0]:
            strongest = (certainty, bbox(transform(obj.mesh, p), pad=0.006))
    return strongest
