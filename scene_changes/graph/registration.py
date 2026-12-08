"""Register reference surface samples to an observed revisit region."""

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from scene_changes.data import reference
from scene_changes.features.appearance import same_class
from scene_changes.features.proposals import bbox, canonical, iou
from scene_changes.geometry import rigid, yaw
from scene_changes.paths import WORK


def added_surface(name, anchor, measured, templates, names, boxes, xyz, rgb, tree):
    """Refine a partial mask using a similarly sized reference instance of its category."""
    category = {canonical(name)}
    target_size = np.maximum(0.01, np.sort(anchor[3:] - anchor[:3]))
    candidates = []
    for k, label in names.items():
        if k not in templates or not same_class(label, category):
            continue
        b = np.asarray(boxes[k])
        size = np.maximum(0.01, np.sort(b[3:] - b[:3]))
        distance = np.abs(np.log(size / target_size)).mean()
        if distance <= 1.0:
            candidates.append((distance, k))
    fits = []
    for _, k in sorted(candidates)[:3]:
        fit = fit_template(templates[k], anchor, xyz, rgb, tree, allow_rotate=True)
        if fit is not None:
            fits.append(fit)
    if not fits:
        return measured
    best = max(fits, key=lambda fit: fit["score"])
    box = np.asarray(best["box"])
    weight = best["fit"] * min(1.0, iou(box, anchor) / 0.5)
    target = (box + best["surface"]) / 2
    return measured + weight * (target - measured)


@lru_cache(maxsize=1)
def source_templates(scan):
    _, mesh, ids = reference(scan)
    with np.load(WORK / "dense-clouds" / (scan + ".npz")) as file:
        points, color = file["p"], file["c"].astype(float) / 255.0
    d, j = cKDTree(mesh).query(points)
    rng = np.random.default_rng(746)
    out = {}
    for i in np.unique(ids):
        pts = mesh[ids == i]
        surf = np.flatnonzero((ids[j] == i) & (d < 0.065))
        if not len(surf):
            continue
        if len(pts) > 3800:
            keep = rng.choice(len(pts), 3800, replace=False)
            keep = np.unique(np.r_[keep, pts.argmin(0), pts.argmax(0)])
            pts = pts[keep]
        if len(surf) > 450:
            surf = rng.choice(surf, 450, replace=False)
        out[int(i)] = (pts, points[surf], color[surf])
    return out


def fit_template(obj, center_box, xyz, rgb, scene_tree, allow_rotate):
    shape, template, color = obj
    lo, hi = center_box[:3], center_box[3:]
    center = (lo + hi) * 0.5
    size = hi - lo
    pad = np.maximum(0.12, 0.25 * size)
    ix = scene_tree.query_ball_point(center, np.linalg.norm(size / 2 + pad))
    ix = np.asarray(ix, int)
    ix = ix[(abs(xyz[ix] - center) < (size / 2 + pad)).all(1)]
    if len(ix) < 12:
        return None
    local = xyz[ix]
    lc = rgb[ix]
    ct = cKDTree(np.c_[local, 0.23 * lc])
    tree = cKDTree(local)
    refc = (shape.max(0) + shape.min(0)) / 2
    P = template - refc
    S = shape - refc
    best = None
    for theta in np.arange(12) * np.pi / 6 if allow_rotate else [0.0]:
        R = yaw(theta)
        rotated = S @ R.T
        pos = center - (rotated.min(0) + rotated.max(0)) / 2
        for radius in (0.14, 0.085, 0.055):
            xx = P @ R.T + pos
            distances, ix = ct.query(np.c_[xx, 0.23 * color])
            valid = distances < radius
            if valid.sum() < 12:
                continue
            u, v = xx[valid], local[ix[valid]]
            update = rigid(u, v)
            angle = Rotation.from_matrix(update[:3, :3]).as_rotvec()
            # Gravity is reliable. Limit pitch/roll while refining the correspondence.
            angle[:2] = np.clip(angle[:2], -0.04, 0.04)
            step = Rotation.from_rotvec(angle).as_matrix()
            pos = (pos - u.mean(0)) @ step.T + v.mean(0)
            R = step @ R
        xx = P @ R.T + pos
        d, _ = ct.query(np.c_[xx, 0.23 * color])
        g, _gj = tree.query(xx)
        located = S @ R.T + pos
        box = bbox(located)
        if max(box[3:] - box[:3]) < 0.001:
            continue
        fit = np.exp(-0.5 * (d / 0.07) ** 2).mean()
        coverage = (g < 0.065).mean()
        score = 0.6 * fit + 0.20 * coverage + 0.20 * iou(box, center_box)
        if best is None or score > best[0]:
            best = (score, located, xx, box, fit, coverage)
    if best is None:
        return None
    score, located, xx, box, value, coverage = best
    # Retain only the part of the template observed by the current depth sequence.
    d, _j = tree.query(located)
    ok = d < 0.06
    ds, _js = cKDTree(located).query(local)
    region = local[ds < 0.05]
    if ok.sum() < 4 or len(region) < 4:
        return None
    return {
        "box": box.tolist(),
        "visible": bbox(located[ok]).tolist(),
        "surface": bbox(region, 0.002).tolist(),
        "fit": value,
        "coverage": coverage,
        "score": score,
    }
