"""One-to-one allocation of measured revisit locations to reference instances."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from scene_changes.features.proposals import iou


def allocate(records):
    # Rows are reference IDs. Each physical location has a single column. A
    # private dummy column lets a row abstain even if all other rows matched.
    locations = []
    alternatives = [[] for _ in records]
    dummy_scores = []

    def add(row, score, b, kind):
        overlaps = [iou(b, old) for old in locations]
        j = int(np.argmax(overlaps)) if overlaps else 0
        if not overlaps or overlaps[j] < 0.37:
            j = len(locations)
            locations.append(b)
        alternatives[row].append((j, score, b, kind))

    static_first = sorted(range(len(records)), key=lambda i: -records[i][0].near)
    for row in static_first:
        obj, _ = records[row]
        if obj.near > 0.18 or obj.static > 0.25:
            score = (
                0.40 * obj.static
                + 0.36 * obj.original_visual
                + 0.26 * obj.near
                + 0.12
                - 0.23 * obj.free
            )
            add(row, score, obj.box, "same")
    for row, (obj, choices) in enumerate(records):
        advice, location = getattr(obj, "advice", ("unsure", None))
        if (
            advice == "rotated"
            and obj.near > 0.18
            and (obj.free > 0.07 or obj.local_motion)
        ):
            b = obj.local_motion[1] if obj.local_motion is not None else obj.box
            add(row, 0.89, b, "moved")
        for score, b, strong in choices:
            source = iou(obj.box, b)
            shift = np.abs((b[3:] + b[:3] - obj.box[3:] - obj.box[:3]) * 0.5)
            extent = np.abs((b[3:] - b[:3]) - (obj.box[3:] - obj.box[:3]))
            displacement = np.linalg.norm(np.maximum(0.0, shift - 0.45 * extent))
            if not strong and obj.free < 0.07 and obj.near < 0.16:
                continue
            if source > 0.72 and not strong and displacement < 0.035:
                continue
            confidence = score + 0.10 * obj.free
            if not strong:
                confidence -= 0.08
            if obj.free < 0.08 and obj.near > 0.70:
                confidence -= 0.17
            if advice == "target":
                confidence += 0.25 * min(1, iou(b, location) * 2.5)
            if advice in ("same", "removed"):
                confidence -= 0.12 if strong and source > 0.28 else 0.27
            add(row, confidence, b, "moved")
        vacancy = obj.free / max(0.035, obj.free + obj.near)
        dummy_scores.append(
            0.42
            + 0.24 * (advice == "removed")
            - 0.07 * (advice == "target")
            + 0.24 * vacancy
            + 0.075 * obj.free
            + 0.09 * (obj.free < 0.035)
        )
    n, m = len(records), len(locations)
    weights = np.full((n, m + n), -5.0)
    winner = {}
    for i, options in enumerate(alternatives):
        weights[i, m + i] = dummy_scores[i]
        for j, score, b, kind in options:
            if score > weights[i, j]:
                weights[i, j] = score
                winner[i, j] = (kind, b, score)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    allocated = {}
    for i, j in zip(rows, cols):
        obj = records[i][0]
        if j < m:
            state, b, confidence = winner[i, j]
            flow = obj.local_motion
            if (
                state == "same"
                and flow is not None
                and flow[0] > 0.46
                and iou(obj.box, flow[1]) > 0.20
            ):
                state, b = "moved", flow[1]
            allocated[obj.oid] = (state, b, confidence)
            continue
        vacancy = obj.free / max(0.035, obj.free + obj.near)
        fixed = obj.name in {
            "door",
            "blinds",
            "curtain rail",
            "kitchen counter",
            "sink",
            "bathtub",
            "toilet",
            "shower",
            "radiator",
            "doorframe",
        }
        if fixed and (obj.free < 0.65 or obj.near > 0.26):
            continue
        outside = (
            obj.surround > 0.54
            and obj.near < 0.29
            and obj.original_visual < 0.23
            and obj.present < 0.16
        )
        semantic_loss = (
            obj.surround > 0.62
            and obj.free > 0.06
            and obj.near < 0.60
            and obj.original_visual < 0.17
            and obj.present < 0.23
        )
        advice, _ = getattr(obj, "advice", ("unsure", None))
        if advice == "same" and obj.free < 0.52:
            continue
        if (
            advice == "removed"
            and (obj.free > 0.07 or obj.surround > 0.55)
            and (obj.near < 0.77 or obj.free > 0.50)
        ):
            allocated[obj.oid] = ("removed", None, max(0.50, vacancy))
        elif outside or semantic_loss:
            allocated[obj.oid] = ("removed", None, max(0.36, vacancy))
        elif (
            obj.free > 0.12 and vacancy > 0.36 or obj.free > 0.06 and vacancy > 0.64
        ) and obj.original_visual < 0.52:
            allocated[obj.oid] = ("removed", None, vacancy)
    return allocated
