"""Decide changes using pair-local nearest exemplars and alternative destination hypotheses."""

import numpy as np

from scene_changes.data import STATIC
from scene_changes.features.proposals import iou
from scene_changes.scd.mobility import mobility_class


def reference_scores(rows, prior):
    prepared = []
    for row in rows:
        p = row["obj"]
        base, room = p["nominations"]
        tr = p["track"]
        e = p["evidence"]
        seen = p["seen"]
        old = np.array(p["original"])
        size = np.sort(old[3:] - old[:3])
        portable = 1 - min(1.0, size[1] / 0.62)
        mov = 0.65 * mobility_class(p["semantic"]) + 0.35 * (1 - portable)
        hs = row["hypotheses"]
        peak = max((h["sim"] for h in hs), default=0.0)
        loc = hs[-1]["sim"]
        room_gone = room.get("type") == "removed"
        base_gone = base.get("type") == "removed"
        disputed = seen >= 0.5 and (
            room_gone or tr.get("advice") == "removed" and e["free"] > 0.12
        )
        trusted = base.get("type") == "moved" and not disputed
        rank = []
        for h in hs:
            kind = h["kind"]
            both = any(
                u["kind"] != kind
                and u["kind"] in ("base", "room", "assigned", "rigid")
                and iou(np.array(h["box"]), np.asarray(u["box"])) > 0.48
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
                + 0.14 * min(1.0, h["travel"] / 0.20)
                + 0.13 * both
            )
            difference = np.clip((h["change"] + 0.10) / 0.42, 0, 1.0)
            v = (
                0.58 * identity
                + 0.22 * physical
                + 0.12 * difference
                + 0.08 * both
                + credit
                + prior * mov
            )
            if kind in ("old", "search") and h["over"] > 0.82:
                turn = (
                    0.10 * (tr.get("flow") == "moved")
                    + 0.12 * (tr.get("advice") == "rotated")
                    + 0.06 * (1 - e["photo"])
                )
                v += turn - 0.12
            if (
                kind in ("rigid", "search", "assigned")
                and h["travel"] < 0.065
                and h["over"] > 0.65
                and tr.get("flow") != "moved"
            ):
                v -= 0.075
            if kind == "search":
                v -= 0.04
            if seen < 0.5:
                v += 0.055
            if p["semantic"] in STATIC:
                v -= 0.35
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
            miss += 0.045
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
        if rank and rank[0][0] >= extra + (0.025 if row["disputed"] else 0.0):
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
