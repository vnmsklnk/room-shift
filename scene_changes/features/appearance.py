"""Dense, multi-view visual correspondences and rigid object pose selection."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import transform
from scene_changes.features.proposals import bbox, canonical, iou
from scene_changes.geometry import (
    fit_at,
    refine,
    sift_poses,
    support,
    template_poses,
    yaw,
)
from scene_changes.paths import WORK
from scene_changes.scd.tracking.transfer import refine_visual


def normalized(features):
    return features / np.maximum(np.linalg.norm(features, axis=-1, keepdims=True), 1e-8)


def load_pair(ref, rev, alignment):
    with (
        np.load(WORK / "tokens3d" / f"{ref}.npz") as r,
        np.load(WORK / "tokens3d" / f"{rev}.npz") as v,
    ):
        rxyz, vxyz = r["p"], transform(v["p"], alignment)
        rf, vf = (
            normalized(r["features"].astype("f")),
            normalized(v["features"].astype("f")),
        )
    mean = 0.5 * (rf.mean(0) + vf.mean(0))
    return rxyz, normalized(rf - mean), vxyz, normalized(vf - mean)


def bounded(array, limit):
    return array[np.linspace(0, len(array) - 1, min(len(array), limit), dtype=int)]


def same_class(name, labels):
    key = canonical(name)
    return any(
        key == s or key.endswith(" " + s) or s.endswith(" " + key) for s in labels
    )


class TokenCloud:
    def __init__(self, p, f):
        self.p, self.f = p, f
        self.tree = cKDTree(p)

    def supports(self, p, f):
        if not len(p):
            return np.empty(0)
        d, j = self.tree.query(p, k=5, distance_upper_bound=0.19)
        sims = np.einsum("ni,nki->nk", f, self.f[np.minimum(j, len(self.f) - 1)])
        agreement = np.clip((sims - 0.15) / 0.70, 0, 1) * np.exp(
            -0.5 * (d / 0.079) ** 2
        )
        return agreement.max(1)


@dataclass
class Object:
    oid: int
    name: str
    mesh: np.ndarray
    box: np.ndarray
    src: np.ndarray
    colors: np.ndarray
    tp: np.ndarray
    tf: np.ndarray
    free: float
    near: float
    static: float
    original_visual: float


def visual_votes(obj, target, index, available, rng):
    if len(obj.tf) < 3 or index is None:
        return []
    matches, sq = index.knnSearch(
        np.ascontiguousarray(obj.tf, dtype="f"), 6, params=dict(checks=64)
    )
    cosine = 1 - sq * 0.5
    i, j = np.where((cosine > 0.49) & (cosine > cosine[:, 0, None] - 0.09))
    to = available[matches[i, j]]
    # Patch descriptors are sampled on a coarser grid than SIFT.
    return sift_poses(obj.tp[i], target.p[to], (1 - cosine[i, j]) * 350, rng)


def tracker(
    obj,
    landmarks,
    target,
    surface,
    proposals,
    candidate_features,
    index,
    available,
    rng,
):
    x, y, d = landmarks
    candidates = [(p, v, 0.0, None) for p, v in sift_poses(x, y, d, rng)]
    candidates.extend((p, 0.0, 0.0, None) for p in target.search.poses(obj))
    candidates.extend(
        (p, 0.0, v, None) for p, v in visual_votes(obj, target, index, available, rng)
    )
    sc = (obj.box[:3] + obj.box[3:]) / 2
    for angle in (0, -0.35, 0.35, -0.85, 0.85):
        candidates.append((fit_at(yaw(angle), sc, sc), 0.0, 0.0, None))
    if obj.free > 0.06:
        for delta in (
            (0.13, 0, 0),
            (-0.13, 0, 0),
            (0, 0.13, 0),
            (0, -0.13, 0),
            (0, 0, 0.09),
        ):
            candidates.append((fit_at(np.eye(3), sc, sc + delta), 0.0, 0.0, None))
    size = np.sort(obj.box[3:] - obj.box[:3]).clip(0.04)
    signature = normalized(obj.tf.mean(0)) if len(obj.tf) else None
    for i, (item, tf) in enumerate(zip(proposals, candidate_features)):
        ratio = np.sort(item.box[3:] - item.box[:3]).clip(0.04) / size
        shape = np.exp(-abs(np.log(ratio)).mean())
        sem = same_class(obj.name, item.labels)
        affinity = (
            np.dot(signature, tf) if tf is not None and signature is not None else 0.0
        )
        if shape < (0.48 if sem else 0.62) or not sem and affinity < 0.42:
            continue
        for p in template_poses(obj.mesh, surface.xyz[item.ids], obj.box, item.box):
            candidates.append((p, 0.0, 0.0, i))
    if not candidates:
        return []

    def evaluate(p, sift, dino, track, fast):
        sp, sc = (obj.src[::3], obj.colors[::3]) if fast else (obj.src, obj.colors)
        tp, tf = (obj.tp[::3], obj.tf[::3]) if fast else (obj.tp, obj.tf)
        changed = transform(sp, p)
        geometry = support(surface.distances(changed, sc)[0])
        visual = target.supports(transform(tp, p), tf)
        agreement = float(visual.mean()) if len(visual) else geometry
        # The appearance term examines the same physical surface, not just its class.
        evidence = 0.44 * geometry + 0.56 * agreement
        if len(tp):
            d, j = target.tree.query(transform(tp, p), distance_upper_bound=0.11)
            js = j[np.isfinite(d)]
            if len(js):
                owners, weights = target.votes
                identity = ((owners[js] == obj.oid) * weights[js]).sum(1).mean()
            else:
                identity = 0.0
        else:
            identity = 0.0
        score = (
            evidence
            + 0.17 * identity
            + 0.12 * min(1, sift / 4)
            + 0.09 * min(1, dino / 6)
        )
        if track is not None:
            score += 0.075 * same_class(obj.name, proposals[track].labels)
        return score, evidence, agreement

    ranked = sorted(
        ((evaluate(*c, True)[0], k) for k, c in enumerate(candidates)), reverse=True
    )
    tested, seeds = [], []
    center = (obj.box[:3] + obj.box[3:]) / 2
    for _, k in ranked:
        p, sift, dino, track = candidates[k]
        pos = transform(center, p)
        if sum(np.linalg.norm(pos - other) < 0.15 for other in seeds) >= 2:
            continue
        seeds.append(pos)
        if len(seeds) > 8:
            break
        refined = refine(obj.src, obj.colors, surface, p)
        # Keep the feature pose when colour ICP drifts onto a neighbouring surface.
        visual_pose = refine_visual(obj, target, p)
        alternatives = [
            (evaluate(q, sift, dino, track, False), q)
            for q in (p, refined, visual_pose)
        ]
        (score, evidence, visual), pose = max(alternatives, key=lambda a: a[0][0])
        old = 0.44 * obj.static + 0.56 * obj.original_visual
        delta = evidence - old
        motion = np.quantile(
            np.linalg.norm(transform(obj.mesh, pose) - obj.mesh, axis=1), 0.7
        )
        if motion < 0.035 or (motion < 0.080 and delta < 0.045 and sift < 2.0):
            continue
        landmark = sift >= 2.8 or dino >= 5
        positioned = transform(obj.tp if len(obj.tp) > 5 else obj.src, pose)
        distances, target_index = target.tree.query(
            positioned, distance_upper_bound=0.11
        )
        valid = np.isfinite(distances)
        changed = target.changed[target_index[valid]].mean() if valid.any() else 0.0
        strong = True
        js = target_index[valid]
        if len(js):
            vote_ids, vote_weights = target.votes
            exact = ((vote_ids[js] == obj.oid) * vote_weights[js]).sum(1).mean()
            classes = target.class_codes[vote_ids[js]]
            related = (
                ((classes == target.class_codes[obj.oid]) * vote_weights[js])
                .sum(1)
                .mean()
            )
        else:
            exact = related = 0.0
        semantics = track is not None and same_class(obj.name, proposals[track].labels)
        if exact < 0.025 and related < 0.13 and not semantics and sift < 3.0:
            continue
        if obj.free < 0.055 and obj.near < 0.16 and (sift < 4.0 or changed < 0.40):
            strong = False
        if (
            obj.free < 0.08
            and (sift < 3.0 or delta < 0.075)
            and (dino < 8.0 or changed < 0.45)
        ):
            strong = False
        if changed < 0.20 and (sift < 3.0 or delta < 0.065):
            strong = False
        if obj.near > 0.80 and obj.free < 0.15 and delta < 0.09:
            strong = False
        if delta < (0.018 if landmark else 0.07) or not landmark and obj.free < 0.09:
            strong = False
        if evidence < (0.27 if landmark else 0.41) or visual < (
            0.15 if sift >= 3 else 0.25
        ):
            strong = False
        if not strong and (evidence < 0.18 or (delta < 0.0 and obj.free < 0.16)):
            continue
        box = bbox(transform(obj.mesh, pose), pad=0.006)
        if track is not None:
            item = proposals[track]
            if iou(box, item.box) > 0.28:
                box = 0.58 * box + 0.42 * item.box
        confidence = score + 0.16 * delta + 0.13 * obj.free
        tested.append((confidence + 0.10 * strong, box, strong))
    # When opposite sides are visible in the two scans, the segment extent
    # and instance-level appearance can survive a poor surface-to-surface fit.
    for j, (item, tf) in enumerate(zip(proposals, candidate_features)):
        if tf is None or signature is None or item.views < 2:
            continue
        affinity = float(np.dot(signature, tf))
        sem = same_class(obj.name, item.labels)
        shape = np.exp(
            -abs(np.log(np.sort(item.box[3:] - item.box[:3]).clip(0.04) / size)).mean()
        )
        if (
            shape < 0.56
            or affinity < (0.32 if sem else 0.62)
            or iou(item.box, obj.box) > 0.70
        ):
            continue
        if obj.free < 0.07 and obj.near < 0.16:
            continue
        score = 0.25 + 0.16 * shape + 0.27 * affinity + 0.08 * sem
        tested.append((score, item.box, False))
    return tested
