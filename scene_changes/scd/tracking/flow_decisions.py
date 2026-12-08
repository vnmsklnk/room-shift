"""Combine independent 3-D optical-flow evidence with the reference object inventory."""

import numpy as np

from scene_changes.data import STATIC
from scene_changes.features.appearance import same_class
from scene_changes.features.proposals import GENERIC, iou
from scene_changes.scd.tracking.flow_pose import estimate


def motion_evidence(obj, tracks, old_tokens, tokens):
    if obj.oid not in tracks:
        return None
    x, y, f = tracks[obj.oid]
    if len(x) < 20:
        return None
    da, ia = old_tokens.tree.query(x)
    db, ib = tokens.tree.query(y)
    affinity = np.einsum("ni,ni->n", old_tokens.f[ia], tokens.f[ib])
    keep = (da < 0.095) & (db < 0.095) & (affinity > 0.30)
    e = estimate(x[keep], y[keep], f[keep], obj.mesh)
    if e is None or e["views"] < 2 or e["confidence"] < 0.105:
        return None
    if (
        e["motion"] > 0.038
        and e["delta"] > 0.020
        and e["coverage"] > 0.15
        and e["fraction"] > e["still"] * 0.80
    ):
        return "moved", e["box"], e["confidence"]
    if (
        e["motion"] < 0.038
        and e["fraction"] > 0.55
        and e["still"] > 0.54
        and e["confidence"] > 0.35
    ):
        return "same", obj.box, e["confidence"]
    return None


def reconcile(records, assigned):
    for obj, choices in records:
        flow = getattr(obj, "measured", None)
        state, b, confidence = assigned.get(obj.oid, ("unsure", None, 0.0))
        if flow is not None:
            decision, box, certainty = flow
            if decision == "moved" and (
                state != "moved" or certainty > 0.24 or iou(box, b) > 0.25
            ):
                assigned[obj.oid] = ("moved", box, 0.82 + certainty * 0.25)
                continue
            if (
                decision == "same"
                and obj.free < 0.19
                and (state != "moved" or iou(obj.box, b) > 0.52)
            ):
                assigned[obj.oid] = ("same", box, certainty)
                continue
        advice, _ = obj.advice
        if (
            advice == "removed"
            and state != "moved"
            and obj.surround > 0.48
            and obj.original_visual < 0.40
        ):
            assigned[obj.oid] = ("removed", None, 0.75)
        # When only part of the old location was observed, use contradictory
        # appearance and a measured background behind it as independent evidence.
        if (
            state in ("unsure", "same")
            and obj.free > 0.27
            and obj.near < 0.54
            and obj.original_visual < 0.27
            and (obj.present < 0.22 and advice not in ("target", "same", "rotated"))
        ):
            assigned[obj.oid] = ("removed", None, 0.62)


def inventory_additions(proposals, refboxes, names, owner, md, novel, free, occupied):
    candidates = []
    for item in proposals:
        if (
            item.name in STATIC
            or item.name in GENERIC
            or not item.name
            or item.views < 2
            or not item.labels
            or len(item.ids) < 45
        ):
            continue
        box, ids = item.box, item.ids
        size = np.sort(box[3:] - box[:3])
        if (
            size[1] < 0.075
            or size[2] > 2.8
            or size.prod() > 5.5
            or any(iou(box, b) > 0.25 for b in occupied)
        ):
            continue
        matching = [
            b for oid, b in refboxes.items() if same_class(names[oid], item.labels)
        ]
        semantic_overlap = max((iou(box, b) for b in matching), default=0.0)
        spatial_overlap = max((iou(box, b) for b in refboxes.values()), default=0.0)
        if semantic_overlap > 0.18 or spatial_overlap > 0.44:
            continue
        near = md[ids] < 0.065
        mapped = owner[ids][near]
        known = sum(
            np.sum(mapped == oid)
            for oid in np.unique(mapped)
            if oid in names and same_class(names[oid], item.labels)
        ) / len(ids)
        if known > 0.27:
            continue
        unexplained = (~near).mean()
        rank = (
            0.26 * unexplained
            + 0.21 * novel[ids].mean()
            + 0.17 * free[ids].mean()
            + 0.15 * min(1, item.views / 4)
            + 0.09 * item.confidence
            + 0.12 * (1 - spatial_overlap)
        )
        # Previously visible unlabelled items are legitimate additions to the inventory.
        unlisted = (
            item.views >= 4
            and item.confidence > 0.53
            and spatial_overlap < 0.20
            and known < 0.10
            and size[1] > 0.11
        )
        if rank > 0.43 or unlisted:
            candidates.append((rank, box, item.name, unlisted))
    return sorted(candidates, key=lambda row: -row[0])
