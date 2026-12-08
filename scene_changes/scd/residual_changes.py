"""Recover unassigned source objects, respecting the observability of their former location."""

import numpy as np

from scene_changes.data import STATIC
from scene_changes.features.observed_scene import overlaps

# Alternative move hypotheses
RECOVERY_SIZE_TARGET_M = 0.57
STATIONARY_SOURCE_IOU = 0.70
STATIONARY_SOURCE_PENALTY = 0.10
BASE_TRACK_RECOVERY_BONUS = 0.012

# Conflict penalties and score adjustments
CLAIMED_MOVE_PENALTY = 0.12
CLAIMED_MOVE_IOU_BASELINE = 0.22
CLAIMED_MOVE_IOU_RANGE = 0.78
RESERVED_ADDITION_PENALTY = 0.10
RESERVED_ADDITION_IOU_BASELINE = 0.25
RESERVED_ADDITION_IOU_RANGE = 0.75
RECOVERY_SIZE_BASELINE = 0.42
RECOVERY_RIGID_FIT_WEIGHT = 0.11
RECOVERY_OCCUPANCY_PENALTY = 0.05


def alternatives(entries):
    rows = {}
    for p in entries:
        state = p["raw"]["track"]
        rank = []
        for h in p["candidates"]:
            confidence = (
                0.19 * h["base"]
                + 0.14 * h["room"]
                + 0.14 * h["shared"]
                + 0.11 * h["track"]
                + 0.11 * h["identity"]
                + 0.08 * h["fit"]
                + 0.08 * h["appearance"]
                + 0.05 * h["support"]
            )
            confidence += (
                0.11 * p["mobility"]
                + 0.07 * min(1, p["size"] / RECOVERY_SIZE_TARGET_M)
                + 0.08 * (state.get("flow") == "moved")
                + 0.045 * (state.get("advice") in ("target", "rotated"))
            )
            if h["local"] > STATIONARY_SOURCE_IOU and state.get("flow") == "same":
                confidence -= STATIONARY_SOURCE_PENALTY
            if h["kind"] == "base":
                confidence += BASE_TRACK_RECOVERY_BONUS
            rank.append((confidence, h["box"], h))
        rows[p["id"]] = sorted(rank, key=lambda x: -x[0])
    return rows


def recover(initial, entries, opts, threshold, unseen, visible, size_bias):
    out = []
    base = {e["reference_id"]: e for e in initial if e["type"] == "moved"}
    targets = np.array([e["bbox"] for e in base.values()]).reshape(-1, 6)
    additions = [e for e in initial if e["type"] == "added"]
    ab = np.array([e["bbox"] for e in additions]).reshape(-1, 6)
    for p in entries:
        oid = p["id"]
        if oid in base:
            out.append(dict(base[oid], revisit_id=len(out) + 1))
            continue
        if p["label"] in STATIC:
            continue
        ranking = opts[oid]
        alts = []
        for s, b, h in ranking:
            occupied = overlaps(b, targets).max(initial=0.0)
            new = overlaps(b, ab).max(initial=0.0)
            penalty = CLAIMED_MOVE_PENALTY * max(
                0.0, (occupied - CLAIMED_MOVE_IOU_BASELINE) / CLAIMED_MOVE_IOU_RANGE
            ) + RESERVED_ADDITION_PENALTY * max(
                0.0,
                (new - RESERVED_ADDITION_IOU_BASELINE) / RESERVED_ADDITION_IOU_RANGE,
            )
            score = (
                s
                - penalty
                + size_bias
                * (min(1, p["size"] / RECOVERY_SIZE_TARGET_M) - RECOVERY_SIZE_BASELINE)
            )
            score += (
                RECOVERY_RIGID_FIT_WEIGHT * h["fit"]
                - RECOVERY_OCCUPANCY_PENALTY * h["old"]
            )
            alts.append((score, b))
        score, b = max(alts, key=lambda a: a[0])
        if (
            score
            >= threshold
            - (unseen if not p["eligible"] else 0)
            + visible * p["gone"] * p["eligible"]
        ):
            out.append(
                dict(
                    type="moved",
                    reference_id=oid,
                    revisit_id=len(out) + 1,
                    bbox=b.round(5).tolist(),
                )
            )
    return out
