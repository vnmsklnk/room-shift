"""Refine claimed destinations against surface extents with compatible source shape."""

import numpy as np

from scene_changes.features.observed_scene import overlaps

SAM_CONFIDENCE_TARGET = 0.48
MIN_REFINEMENT_EXTENT_M = 0.02
MIN_REFINEMENT_IOU = 0.17
REFINEMENT_IOU_TARGET = 0.55
ORIGINAL_BOX_SIZE_WEIGHT = 0.65
OBSERVED_BOX_SIZE_WEIGHT = 0.35


def finalize(source, arrivals, scene, space, blend, scale, exclusion):
    masks = space["candidates"]
    sb = np.array([p["box"] for p in masks]).reshape(-1, 6)
    quality = np.array(
        [
            0.50 * p["score"]
            + 0.22 * p["quality"]
            + 0.18 * p["plausible"]
            + 0.10 * min(1, p["sam"] / SAM_CONFIDENCE_TARGET)
            for p in masks
        ]
    )
    info = {p["obj"]["oid"]: p["obj"] for p in scene["objects"]}
    moves = []
    occupied = []
    gone = [e for e in source if e["type"] == "removed"]
    for e in source:
        if e["type"] != "moved":
            continue
        k = e["reference_id"]
        p = info[k]
        b = np.array(e["bbox"])
        old = np.asarray(p["original"])
        original_size = np.sort(np.maximum(old[3:] - old[:3], MIN_REFINEMENT_EXTENT_M))
        ov = overlaps(b, sb)
        ss = np.sort(np.maximum(sb[:, 3:] - sb[:, :3], MIN_REFINEMENT_EXTENT_M))
        shape = np.exp(-np.abs(np.log(ss / original_size)).mean(1))
        match = ov * (0.38 + 0.32 * quality + 0.30 * shape)
        if len(ov) and ov.max() > MIN_REFINEMENT_IOU:
            j = match.argmax()
            target = sb[j]
            w = (
                blend
                * min(1.0, ov[j] / REFINEMENT_IOU_TARGET)
                * (0.48 + 0.52 * quality[j])
            )
            d = np.maximum(target[3:] - target[:3], MIN_REFINEMENT_EXTENT_M)
            size = b[3:] - b[:3]
            size = ORIGINAL_BOX_SIZE_WEIGHT * size + OBSERVED_BOX_SIZE_WEIGHT * d
            c = (target[3:] + target[:3]) * 0.5
            target = np.r_[c - size / 2, c + size / 2]
            b = b + w * (target - b)
        pad = (scale - 1) * (b[3:] - b[:3]) * 0.5
        b = b + np.r_[-pad, pad]
        occupied.append(b)
        moves.append(
            dict(
                type="moved",
                reference_id=k,
                revisit_id=len(moves) + 1,
                bbox=b.round(5).tolist(),
            )
        )
    used = np.array(occupied).reshape(-1, 6)
    extra = []
    for e in arrivals:
        if e["type"] != "added":
            continue
        b = np.array(e["bbox"])
        if overlaps(b, used).max(initial=0.0) > exclusion:
            continue
        extra.append(
            dict(
                type="added",
                name=e["name"],
                revisit_id=len(moves) + len(extra) + 1,
                bbox=b.round(5).tolist(),
            )
        )
    return moves + gone + extra
