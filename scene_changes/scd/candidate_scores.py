"""Track reference instances and score changed surfaces visible in both RGB-D surveys."""

import numpy as np

from scene_changes.data import STATIC, transform
from scene_changes.features.observed_scene import overlaps
from scene_changes.features.proposals import GENERIC, bbox, iou

SOURCES = ("sam", "sam-focus", "sam-hints-complete", "sam-multi")
REMOVED_THRESHOLD = 0.38
ADDED_THRESHOLD = 0.565
MAX_ADDITIONS = 8


def mapped_box(b, pose):
    corners = np.array(np.meshgrid(*zip(b[:3], b[3:]))).reshape(3, -1).T
    return bbox(transform(corners, pose))


def removal_score(o, track):
    observed, free, surface = o["vis"], o["free"], o["surface"]
    if observed < 0.21:
        return 0.0
    vacancy = free / max(0.12, free + surface)
    shape_loss = 1 - min(1.0, o["mask"] / 0.40)
    lost = (
        0.38 * vacancy
        + 0.22 * (1 - o["near"])
        + 0.22 * (1 - o["photo"])
        + 0.18 * shape_loss
    )
    if track:
        lost += (
            0.08 * (1 - track["appearance"])
            + 0.09 * (track["advice"] == "removed")
            - 0.07 * (track["advice"] == "same")
        )
        if track["flow"] == "same":
            lost -= 0.15
    if o["name"] in STATIC:
        lost -= 0.08
    return float((0.50 + 0.50 * min(1.0, observed / 0.65)) * lost)


def add_quality(p):
    visibility = p["vis"]
    if visibility < 0.18 or p["name"] in STATIC:
        return -1
    measured = p["free"] / max(0.12, p["free"] + p["surface"])
    explicit = bool(
        p["name"] and p["name"] not in GENERIC | {"object", "personal item", "region"}
    )
    objectness = (
        0.33 * explicit
        + 0.30 * min(1, p["views"] / 3)
        + 0.19 * min(1, p["n"] / 145)
        + 0.18 * p["conf"]
    )
    # Geometric novelty is strongest where reference rays reached beyond the new object.
    novelty = 0.63 * measured + 0.24 * p["new"] + 0.13 * p["no_label"]
    disowned = 1 - max(
        min(1, p["sem"] / 0.38), min(1, p["agree"] / 0.60), min(1, p["over"] / 0.65)
    )
    return (
        0.43 * novelty
        + 0.23 * objectness
        + 0.18 * disowned
        + 0.16 * min(1, visibility / 0.70)
        - 0.14 * max(0, (p["owner"] - 0.55) / 0.45)
        - 0.12 * max(0, (p["sem"] - 0.18) / 0.5)
    )


def reference_changes(objects, tracked, surveyed, cover, adjust):
    """Classify source IDs and reserve credible destinations before looking for additions."""
    status = {p["oid"]: p for p in tracked["objects"]}
    gone = {p["reference_id"] for p in surveyed if p["type"] == "removed"}
    missing = {p["reference_id"] for p in tracked["events"] if p["type"] == "removed"}
    moved = []
    claimed = []
    for event in tracked["events"]:
        if event["type"] != "moved":
            continue
        oid = event["reference_id"]
        obj, track = objects[oid], status[oid]
        old = np.asarray(obj["box"])
        new = mapped_box(np.asarray(event["bbox"]), adjust)
        displacement = np.linalg.norm((old[:3] + old[3:] - new[:3] - new[3:]) * 0.5)
        overlap = iou(old, new)
        if (
            displacement < 0.075
            and overlap > 0.73
            and track["advice"] != "rotated"
            and track["flow"] != "moved"
        ):
            continue
        if (
            removal_score(obj, track) > 0.60
            and track["advice"] == "removed"
            and track["flow"] != "moved"
        ):
            continue
        if oid in gone and cover[str(oid)][0] >= 0.5:
            continue
        moved.append(event)
        # When the original surface was poorly observed, a disputed identity
        # can retain its motion hypothesis without suppressing a later object.
        disputed = (
            oid in gone
            and obj["vis"] >= 0.21
            and track["flow"] != "moved"
            and not (track["advice"] == "target" and track["free"] > 0.15)
            and overlap <= 0.35
        )
        if not disputed:
            claimed.append(new)
    occupied = {e["reference_id"] for e in moved}
    deleted = []
    for oid, obj in objects.items():
        seen, free, surface = cover[str(oid)]
        if oid in occupied or seen < 0.5:
            continue
        score = removal_score(obj, status.get(oid))
        if oid in gone or oid in missing:
            score = max(score, 0.73 + 0.12 * free)
        else:
            score = 0.64 * score + 0.21 * free / max(0.18, seen) + 0.15 * (1 - surface)
        if score >= REMOVED_THRESHOLD:
            deleted.append((score, oid))
    return (
        moved,
        [
            dict(type="removed", reference_id=k)
            for _, k in sorted(deleted, reverse=True)
        ],
        claimed,
    )


def additions(
    state,
    tracked,
    surveyed,
    moved,
    claimed,
    threshold=ADDED_THRESHOLD,
    limit=MAX_ADDITIONS,
):
    """Rank later instances by signed depth evidence and independent visual nominations."""
    adjust = np.asarray(state["adjust"])
    inv = np.linalg.inv(adjust)
    proposals = state["proposals"]
    tags = np.asarray([p["box"] for p in proposals]).reshape(-1, 6)
    before = [p for p in tracked["events"] if p["type"] == "added"]
    room = [p for p in surveyed if p["type"] == "added"]
    a = np.asarray([mapped_box(np.asarray(p["bbox"]), adjust) for p in before]).reshape(
        -1, 6
    )
    b = np.asarray([mapped_box(np.asarray(p["bbox"]), adjust) for p in room]).reshape(
        -1, 6
    )
    visual = tracked["visual"]
    vb = np.asarray([p["box"] for p in visual]).reshape(-1, 6)
    items = [(box, p["name"]) for p, box in zip(before, a)]
    items.extend((box, p["name"]) for p, box in zip(room, b))
    items.extend(
        (box, p["name"])
        for p, box in zip(proposals, tags)
        if add_quality(p) > 0.38 and p["vis"] > 0.28
    )
    candidates = []
    for box, label in items:
        if any(iou(box, other) > 0.40 for other in claimed):
            continue
        match = overlaps(box, tags)
        if match.max(initial=0.0) > 0.16:
            p = proposals[int(match.argmax())]
            seen = p["vis"]
            clear = p["free"] / max(0.12, p["free"] + p["surface"])
            quality = add_quality(p)
            sem = p["sem"]
        else:
            p = {}
            seen = 0.36
            clear = 0.35
            quality = 0.42
            sem = 0.20
        if seen < 0.14:
            continue
        base_vote = float(overlaps(box, a).max(initial=0.0))
        room_vote = float(overlaps(box, b).max(initial=0.0))
        vm = overlaps(box, vb)
        yes = max(
            (
                float(vm[i])
                for i in np.flatnonzero(vm > 0.16)
                if visual[i]["advice"] == "new"
            ),
            default=0.0,
        )
        neg = max(
            (
                float(vm[i])
                for i in np.flatnonzero(vm > 0.16)
                if visual[i]["advice"] in ("same", "part")
            ),
            default=0.0,
        )
        rank = (
            0.25 * min(1, seen / 0.70)
            + 0.14 * clear
            + 0.12 * min(1, max(0, quality))
            + 0.08 * (1 - min(1, sem / 0.35))
            + 0.14 * min(1, room_vote / 0.6)
            + 0.17 * min(1, base_vote / 0.6)
            + 0.08 * min(1, yes / 0.65)
            - 0.07 * min(1, neg / 0.60) * (1 - min(1, base_vote / 0.4))
        )
        if max(base_vote, room_vote) < 0.22:
            rank -= 0.065
        if seen < 0.40:
            rank -= 0.12 * (1 - seen / 0.4)
        if rank > 0.3:
            candidates.append((rank, box, label or p.get("name") or "object"))
    kept = []
    for rank, box, name in sorted(candidates, key=lambda row: -row[0]):
        if not any(iou(box, other) > 0.33 for _, other, _ in kept):
            kept.append((rank, box, name))

    # Compare extents in the output coordinate system, where final IoU is defined.
    mask_boxes = np.asarray([mapped_box(box, inv) for box in tags]).reshape(-1, 6)
    base_boxes = np.asarray([p["bbox"] for p in before]).reshape(-1, 6)
    room_boxes = np.asarray([p["bbox"] for p in room]).reshape(-1, 6)
    destinations = np.asarray([p["bbox"] for p in moved]).reshape(-1, 6)
    result = []
    for rank, box, name in kept:
        box = mapped_box(box, inv).round(5)
        ov = overlaps(box, mask_boxes)
        ix = np.flatnonzero(ov > 0.28)
        close = ix[np.argsort(-ov[ix])[:10]]
        obs = proposals[int(close[0])] if len(close) else {}
        tight = close[ov[close] > 0.38]
        if len(tight):
            refined = 0.65 * box + 0.35 * np.average(
                mask_boxes[tight], axis=0, weights=ov[tight] ** 2
            )
        else:
            refined = box
        free = obs.get("free", 0.28)
        visible = min(1.0, obs.get("vis", 0.38) / 0.65)
        vacant = free / max(0.12, free + obs.get("surface", 0.3))
        known = min(1.0, obs.get("sem", 0.2) / 0.38)
        untracked = 1 - min(
            1.0, float(overlaps(box, destinations).max(initial=0.0)) / 0.33
        )
        physical = (
            0.40 * visible + 0.30 * vacant + 0.18 * (1 - known) + 0.12 * untracked
        )
        left = min(1.0, float(overlaps(box, base_boxes).max(initial=0.0)) / 0.55)
        right = min(1.0, float(overlaps(box, room_boxes).max(initial=0.0)) / 0.55)
        score = (
            0.25 * physical
            + 0.044
            + 0.30 * max(left * 0.98, right * 0.86)
            + 0.13 * min(left, right)
            + 0.10 * rank
        )
        if score >= threshold:
            result.append((score, refined.round(5).tolist(), name))
    return sorted(result, key=lambda p: -p[0])[:limit]
