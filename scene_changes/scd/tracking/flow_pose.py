"""Fit rigid motions to independent multi-view optical-flow tracks in world coordinates."""

import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import transform
from scene_changes.features.proposals import bbox
from scene_changes.geometry import rigid


def estimate(points, targets, frames, mesh):
    if len(points) < 20 or len(np.unique(frames)) < 2:
        return None
    # Retain one correspondence per occupied source voxel per camera view.
    cells = np.floor(points / 0.037).astype(int)
    _, keep = np.unique(np.column_stack((cells, frames)), axis=0, return_index=True)
    rng = np.random.default_rng(2026)
    if len(keep) > 1700:
        keep = rng.choice(keep, 1700, replace=False)
    x, y, f = points[keep], targets[keep], frames[keep]
    if len(x) < 18:
        return None
    still = np.linalg.norm(x - y, axis=1)
    tolerance = 0.048
    valid = still < 2.8
    if valid.sum() < 12:
        return None
    # Propose both local translations and full 3D rotations. Use pairwise
    # lengths to reject unrelated tracks before the batched rigid fit.
    pool = np.flatnonzero(valid)
    triples = rng.choice(pool, (650, 3), replace=True)
    a, b = x[triples], y[triples]
    av, bv = a - a[:, [0]], b - b[:, [0]]
    lengths = np.linalg.norm(av, axis=2)
    consistent = (abs(lengths - np.linalg.norm(bv, axis=2)).max(1) < 0.065) & (
        lengths.max(1) > 0.075
    )
    consistent &= np.linalg.norm(np.cross(av[:, 1], av[:, 2]), axis=1) > 0.003
    consistent &= (
        abs(
            np.linalg.norm(av[:, 1] - av[:, 2], axis=1)
            - np.linalg.norm(bv[:, 1] - bv[:, 2], axis=1)
        )
        < 0.065
    )
    a, b = a[consistent][:150], b[consistent][:150]
    matrices = [np.eye(4)]
    if len(a):
        left, _, right = np.linalg.svd(
            (a - a.mean(1, keepdims=True)).transpose(0, 2, 1)
            @ (b - b.mean(1, keepdims=True))
        )
        rot = right.transpose(0, 2, 1) @ left.transpose(0, 2, 1)
        right[:, -1] *= np.linalg.det(rot)[:, None]
        rot = right.transpose(0, 2, 1) @ left.transpose(0, 2, 1)
        poses = np.repeat(np.eye(4)[None], len(a), axis=0)
        poses[:, :3, :3] = rot
        poses[:, :3, 3] = b.mean(1) - np.einsum("nij,nj->ni", rot, a.mean(1))
        matrices.extend(poses)
    samples = rng.choice(pool, min(54, len(pool)), replace=False)
    translations = np.repeat(np.eye(4)[None], len(samples), axis=0)
    translations[:, :3, 3] = y[samples] - x[samples]
    matrices.extend(translations)

    def score(p):
        error = np.linalg.norm(transform(x, p) - y, axis=1)
        return np.maximum(0.0, 1 - (error / tolerance) ** 2).mean()

    pose = max(matrices, key=score)
    for tol in (0.075, 0.052, 0.044):
        inside = np.linalg.norm(transform(x, pose) - y, axis=1) < tol
        if inside.sum() >= 8 and np.linalg.norm(np.ptp(x[inside], axis=0)) > 0.08:
            pose = rigid(x[inside], y[inside])
    e = np.linalg.norm(transform(x, pose) - y, axis=1)
    good = e < tolerance
    if good.sum() < 10:
        return None
    fraction = good.mean()
    _, counts = np.unique(f[good], return_counts=True)
    view_count = (counts >= 3).sum()
    delta = np.median(still[good] - e[good])
    moving = np.linalg.norm(transform(mesh, pose) - mesh, axis=1)
    motion = float(np.quantile(moving, 0.65))
    coverage = (cKDTree(x[good]).query(mesh)[0] < 0.10).mean()
    confidence = (
        min(1.0, view_count / 4)
        * min(1.0, good.sum() / 38)
        * min(1.0, coverage / 0.30)
        * fraction
    )
    return dict(
        box=bbox(transform(mesh, pose), pad=0.005),
        confidence=float(confidence),
        views=int(view_count),
        fraction=float(fraction),
        delta=float(delta),
        motion=motion,
        still=float((still < 0.052).mean()),
        coverage=float(coverage),
        count=len(x),
    )
