"""Decide changes using pair-local nearest exemplars and alternative destination hypotheses."""

import numpy as np

from scene_changes.data import STATIC
from scene_changes.features.proposals import iou
from scene_changes.scd.mobility import mobility_class
from scene_changes.settings import DEFAULT_MINIMUM_SOURCE_VISIBILITY

PORTABILITY_SIZE_TARGET_M = 0.62
DISPUTED_TRACK_FREE_SPACE_THRESHOLD = 0.12
HYPOTHESIS_AGREEMENT_IOU = 0.48
TRAVEL_SCORE_TARGET_M = 0.20
CHANGE_SCORE_OFFSET = 0.10
CHANGE_SCORE_RANGE = 0.42
ROTATION_AT_SOURCE_IOU = 0.82
SHORT_TRAVEL_LIMIT_M = 0.065
SHORT_TRAVEL_SOURCE_IOU = 0.65
SHORT_TRAVEL_PENALTY = 0.075
SEARCH_HYPOTHESIS_PENALTY = 0.04
LOW_VISIBILITY_MOTION_BONUS = 0.055
STATIC_OBJECT_MOTION_PENALTY = 0.35
REMOVAL_NOMINATION_BONUS = 0.045
DISPUTED_TRACK_THRESHOLD_INCREASE = 0.025


def reference_scores(
    rows, prior, *, minimum_source_visibility=DEFAULT_MINIMUM_SOURCE_VISIBILITY
):
    prepared = []
    for row in rows:
        p = row["obj"]
        base, room = p["nominations"]
        tr = p["track"]
        e = p["evidence"]
        seen = p["seen"]
        old = np.array(p["original"])
        size = np.sort(old[3:] - old[:3])
        portable = 1 - min(1.0, size[1] / PORTABILITY_SIZE_TARGET_M)
        mov = 0.65 * mobility_class(p["semantic"]) + 0.35 * (1 - portable)
        hs = row["hypotheses"]
        peak = max((h["sim"] for h in hs), default=0.0)
        loc = hs[-1]["sim"]
        room_gone = room.get("type") == "removed"
        base_gone = base.get("type") == "removed"
        disputed = seen >= minimum_source_visibility and (
            room_gone
            or tr.get("advice") == "removed"
            and e["free"] > DISPUTED_TRACK_FREE_SPACE_THRESHOLD
        )
        trusted = base.get("type") == "moved" and not disputed
        rank = []
        for h in hs:
            kind = h["kind"]
            both = any(
                u["kind"] != kind
                and u["kind"] in ("base", "room", "assigned", "rigid")
                and iou(np.array(h["box"]), np.asarray(u["box"]))
                > HYPOTHESIS_AGREEMENT_IOU
                for u in hs
            )
            credit = (
                (kind == "base") * 0.10
                + (kind == "room") * 0.035
                + (kind == "assigned") * 0.035
            )
            identity = (
                0.59 * h["sim"]
                + 0.12 * h["relative"]
                + 0.13 * h["shape"]
                + 0.06 * h["semantic"]
                + 0.06 * h["quality"]
                + 0.04 * h["object"]
            )
            physical = (
                0.44 * h["fit"]
                + 0.29 * h["sift"]
                + 0.14 * min(1.0, h["travel"] / TRAVEL_SCORE_TARGET_M)
                + 0.13 * both
            )
            difference = np.clip(
                (h["change"] + CHANGE_SCORE_OFFSET) / CHANGE_SCORE_RANGE, 0, 1.0
            )
            v = (
                0.58 * identity
                + 0.22 * physical
                + 0.12 * difference
                + 0.08 * both
                + credit
                + prior * mov
            )
            if kind in ("old", "search") and h["over"] > ROTATION_AT_SOURCE_IOU:
                turn = (
                    0.10 * (tr.get("flow") == "moved")
                    + 0.12 * (tr.get("advice") == "rotated")
                    + 0.06 * (1 - e["photo"])
                )
                v += turn - 0.12
            if (
                kind in ("rigid", "search", "assigned")
                and h["travel"] < SHORT_TRAVEL_LIMIT_M
                and h["over"] > SHORT_TRAVEL_SOURCE_IOU
                and tr.get("flow") != "moved"
            ):
                v -= SHORT_TRAVEL_PENALTY
            if kind == "search":
                v -= SEARCH_HYPOTHESIS_PENALTY
            if seen < minimum_source_visibility:
                v += LOW_VISIBILITY_MOTION_BONUS
            if p["semantic"] in STATIC:
                v -= STATIC_OBJECT_MOTION_PENALTY
            rank.append((float(v), h))
        rank.sort(key=lambda t: -t[0])
        base_h = next((x for x in rank if x[1]["kind"] == "base"), None)
        miss = (
            0.42 * p["score"]
            + 0.18 * (1 - peak)
            + 0.15 * (1 - loc)
            + 0.09 * (1 - e["photo"])
            + 0.07 * portable
            + 0.09 * p["free"]
        )
        if room_gone or base_gone:
            miss += REMOVAL_NOMINATION_BONUS
        prepared.append(
            dict(
                obj=p,
                rank=rank,
                base=base_h,
                trusted=trusted,
                disputed=disputed,
                missing=miss,
            )
        )
    return prepared


def confident_tracks(records, gate, extra):
    moved = []
    for row in records:
        p = row["obj"]
        rank = row["rank"]
        base = row["base"]
        candidate = None
        if base and (row["trusted"] or base[0] >= gate):
            candidate = base
        if rank and rank[0][0] >= extra + (
            DISPUTED_TRACK_THRESHOLD_INCREASE if row["disputed"] else 0.0
        ):
            if candidate is None:
                candidate = rank[0]
        if candidate:
            moved.append(
                dict(
                    type="moved",
                    reference_id=p["oid"],
                    revisit_id=len(moved) + 1,
                    bbox=candidate[1]["box"],
                )
            )
    return moved
