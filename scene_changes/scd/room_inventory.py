"""Reconcile tracking with unassigned 3-D segments; let novel objects contest weak tracks."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from scene_changes.data import STATIC
from scene_changes.features.observed_scene import overlaps
from scene_changes.features.proposals import iou
from scene_changes.scd.assignment import allocate, cluster, room_problem
from scene_changes.scd.gallery_decisions import confident_tracks, reference_scores
from scene_changes.scd.mobility import mobility_class
from scene_changes.settings import DEFAULT_MINIMUM_SOURCE_VISIBILITY

# Initial motion hypotheses
INVENTORY_MOBILITY_PRIOR_WEIGHT = 0.13
DESTINATION_CLUSTER_IOU = 0.41
JOINT_MOVE_SCORE_THRESHOLD = 0.67
JOINT_REMOVAL_SCORE_THRESHOLD = 0.35
JOINT_STAY_WEIGHT = 0.30
JOINT_MOBILITY_WEIGHT = 0.18
JOINT_REMOVAL_MARGIN_WEIGHT = 0.46
CONFIDENT_BASE_TRACK_THRESHOLD = 0.79
CONFIDENT_ALTERNATIVE_TRACK_THRESHOLD = 0.78
PROTECTED_SOURCE_NEAR_FRACTION = 0.69
PROTECTED_SOURCE_MAX_FREE_FRACTION = 0.16
TRACK_DESTINATION_PRIOR_SCORE = 0.72
MAX_INVENTORY_DESTINATIONS = 3
MIN_SUPPORT_DISPLACEMENT_M = 0.11
SUPPORT_DESTINATION_PRIOR_SCORE = 0.64
DESTINATION_VOTE_IOU = 0.38
IDENTITY_ALIGNMENT_IOU_TARGET = 0.49
REFERENCE_HYPOTHESIS_IOU = 0.28
MOTION_SIZE_TARGET_M = 0.50
MASK_ANCHOR_IOU = 0.27

# Motion selection
MOTION_IDENTITY_BASELINE = 0.40
MOTION_TRACK_BONUS = 0.10
MOTION_JOINT_ASSIGNMENT_BONUS = 0.08
MOTION_OCCUPANCY_PENALTY = 0.085
MOTION_SOURCE_IOU = 0.70
MOTION_STATIONARY_EVIDENCE_PENALTY = 0.075

# Matching the inventory to reference objects
INVENTORY_DUPLICATE_IOU = 0.46
INVENTORY_UNMATCHED_SCORE = 0.55
INVENTORY_VISIBILITY_TARGET = 0.72
OLD_BOX_OVERLAP_TARGET = 0.57
OLD_OWNER_FRACTION_TARGET = 0.62
OLD_SEMANTIC_MATCH_TARGET = 0.40
SAM_CONFIDENCE_TARGET = 0.48

# Ranking additions against the inventory
ARRIVAL_VISIBILITY_TARGET = 0.52
MIN_SAM_CONFIDENCE_FOR_BOX_BLEND = 0.30
SAM_BOX_BLEND_WEIGHT = 0.22
FULL_BOX_BLEND_WEIGHT = 0.15
MIN_ARRIVAL_PROPOSAL_SCORE = 0.55
MAX_ARRIVAL_PROPOSALS = 45
ARRIVAL_PROPOSAL_DUPLICATE_IOU = 0.42
ARRIVAL_INVENTORY_MATCH_IOU = 0.20
ARRIVAL_INVENTORY_IOU_TARGET = 0.55
ARRIVAL_INVENTORY_SCORE_BASELINE = 0.63
ARRIVAL_INVENTORY_MATCH_BONUS = 0.025
ARRIVAL_INVENTORY_BOX_BLEND_WEIGHT = 0.24
UNMATCHED_ARRIVAL_PENALTY = 0.15
ARRIVAL_UNLISTED_WEIGHT = 0.10
ARRIVAL_UNLISTED_BASELINE = 0.30

# Resolving move and addition conflicts
COMPETING_ARRIVAL_IOU = 0.42
CONFLICT_IDENTITY_WEIGHT = 0.27
CONFLICT_TRACK_WEIGHT = 0.07
ARRIVAL_MOVE_DUPLICATE_IOU = 0.52
FINAL_ARRIVAL_DUPLICATE_IOU = 0.33


def prepare(
    scene, space, graph, *, minimum_source_visibility=DEFAULT_MINIMUM_SOURCE_VISIBILITY
):
    source = reference_scores(
        scene["objects"],
        INVENTORY_MOBILITY_PRIOR_WEIGHT,
        minimum_source_visibility=minimum_source_visibility,
    )
    masks = space["candidates"]
    bb = np.array([p["box"] for p in masks]).reshape(-1, 6)
    room = room_problem(scene, minimum_source_visibility=minimum_source_visibility)
    initial = allocate(
        room,
        cluster(room, DESTINATION_CLUSTER_IOU),
        JOINT_MOVE_SCORE_THRESHOLD,
        JOINT_REMOVAL_SCORE_THRESHOLD,
        JOINT_STAY_WEIGHT,
        JOINT_MOBILITY_WEIGHT,
        JOINT_REMOVAL_MARGIN_WEIGHT,
    )
    joint = {r["reference_id"]: r["bbox"] for r in initial}
    strict = confident_tracks(
        source, CONFIDENT_BASE_TRACK_THRESHOLD, CONFIDENT_ALTERNATIVE_TRACK_THRESHOLD
    )
    kept = {r["reference_id"]: r["bbox"] for r in strict}
    index = {p["obj"]["oid"]: i for i, p in enumerate(source)}
    observed = [p["obj"]["evidence"] for p in source]
    original = np.asarray([p["obj"]["original"] for p in source])
    entries = []
    protected = np.zeros(len(bb))
    affinity = np.zeros((len(source), len(masks)))
    for i, row in enumerate(source):
        obj = row["obj"]
        k = obj["oid"]
        s = space["source"].get(str(k), {})
        old = obj["original"]
        refsize = np.sort(np.array(old[3:]) - old[:3])
        loc = overlaps(np.asarray(old), bb)
        for h in s.get("choices", []):
            affinity[i, h["index"]] = h["score"]
        if (
            obj["semantic"] in STATIC
            or obj["track"].get("flow") == "same"
            or observed[i]["near"] > PROTECTED_SOURCE_NEAR_FRACTION
            and observed[i]["free"] < PROTECTED_SOURCE_MAX_FREE_FRACTION
        ):
            protected = np.maximum(protected, loc * (0.45 + 0.55 * affinity[i]))
        offers = [(h["box"], h["kind"], v, h) for v, h in row["rank"]]
        for prefix, nom in [("track", kept), ("shared", joint)]:
            if k in nom:
                offers.append((nom[k], prefix, TRACK_DESTINATION_PRIOR_SCORE, {}))
        for h in s.get("choices", [])[:MAX_INVENTORY_DESTINATIONS]:
            j = h["index"]
            offers.append((bb[j].tolist(), "network", h["score"], {}))
        entries.append(
            dict(
                row=row,
                id=k,
                label=obj["semantic"],
                seen=obj["seen"],
                gone=row["missing"],
                eligible=obj["seen"] >= minimum_source_visibility,
                offers=offers,
                original=np.asarray(old),
                size=refsize[1],
                mobility=mobility_class(obj["semantic"]),
                rep=s.get("represent", 0),
                local=s.get("local", 0),
                raw=obj,
                old=loc,
            )
        )
    associations = np.array(graph.get("relationships", []), dtype=object)
    # Rigidly attached or supported items can follow the same displacement as their support.
    for rel in associations:
        a, b, _, pred = rel
        if (
            pred
            not in (
                "standing on",
                "lying on",
                "supported by",
                "attached to",
                "connected to",
                "lying in",
                "hanging on",
                "build in",
            )
            or int(a) not in index
            or int(b) not in kept
            or int(b) not in index
        ):
            continue
        i, j = index[int(a)], index[int(b)]
        old = original[j]
        new = np.asarray(kept[int(b)])
        delta = (new[:3] + new[3:] - old[:3] - old[3:]) / 2
        if np.linalg.norm(delta) < MIN_SUPPORT_DISPLACEMENT_M:
            continue
        child = original[i]
        bound = child + np.tile(delta, 2)
        entries[i]["offers"].append(
            (bound.tolist(), "support", SUPPORT_DESTINATION_PRIOR_SCORE, {})
        )
    for i, p in enumerate(entries):
        candidates = []
        bxs = np.array([o[0] for o in p["offers"]]).reshape(-1, 6)
        kinds = np.array([o[1] for o in p["offers"]])
        for b, kind, old_conf, h in p["offers"]:
            b = np.array(b)
            ov = overlaps(b, bb)
            votes = overlaps(b, bxs)
            near = votes > DESTINATION_VOTE_IOU
            loc = iou(b, p["original"])
            kindvotes = set(kinds[near])
            track = int("track" in kindvotes)
            shared = int("shared" in kindvotes)
            base = int("base" in kindvotes)
            room = int("room" in kindvotes)
            j = int(ov.argmax()) if len(ov) else None
            s = masks[j] if j is not None else {}
            align = float(ov[j]) if j is not None else 0
            identity = (
                min(1.0, align / IDENTITY_ALIGNMENT_IOU_TARGET) * affinity[i, j]
                if j is not None
                else 0.0
            )
            ref = scene["objects"][i]
            hs = [
                h
                for h in ref["hypotheses"]
                if iou(b, np.array(h["box"])) > REFERENCE_HYPOTHESIS_IOU
            ]
            appearance = max((h["sim"] for h in hs), default=0)
            fit = max((h["fit"] for h in hs), default=0)
            trusted = float(track or p["row"]["trusted"] and base)
            support = float("support" in kindvotes)
            q = (
                0.22 * base
                + 0.095 * room
                + 0.12 * track
                + 0.115 * shared
                + 0.09 * appearance
                + 0.09 * identity
                + 0.065 * fit
                + 0.045 * support
                + 0.06 * (not p["eligible"])
            )
            q += 0.07 * max(0.0, p["mobility"]) + 0.04 * min(
                1, p["size"] / MOTION_SIZE_TARGET_M
            )
            if kind == "track":
                q += 0.016
            if kind == "shared":
                q += 0.013
            if p["row"]["disputed"]:
                q -= 0.055
            if p["label"] in STATIC:
                q -= 0.5
            new = (
                0.35 * s.get("free", 0.3)
                + 0.26 * s.get("new", 0.3)
                + 0.21 * s.get("unlisted", 0.2)
                + 0.18 * (1 - s.get("known", 0.3))
            )
            protect = protected[j] * align if j is not None else 0.0
            candidates.append(
                dict(
                    box=b,
                    kind=kind,
                    q=q,
                    local=loc,
                    track=trusted,
                    shared=shared,
                    base=base,
                    room=room,
                    identity=identity,
                    fit=fit,
                    appearance=appearance,
                    support=support,
                    old=protect,
                    change=new,
                    align=align,
                    quality=s.get("score", 0.0),
                    mask=s,
                    anchor=(j if j is not None and align > MASK_ANCHOR_IOU else -1),
                    source_score=old_conf,
                )
            )
        p["candidates"] = candidates
    return entries, bb, affinity


def choose_motion(entries, threshold, contrast):
    picked = []
    for p in entries:
        e = p["raw"]["evidence"]
        choices = []
        for h in p["candidates"]:
            score = (
                h["q"]
                + contrast * (h["identity"] - MOTION_IDENTITY_BASELINE) * p["rep"]
            )
            score += (
                MOTION_TRACK_BONUS * h["track"]
                + MOTION_JOINT_ASSIGNMENT_BONUS * h["shared"]
                - MOTION_OCCUPANCY_PENALTY * h["old"] * (1 - h["local"])
            )
            if (
                h["local"] > MOTION_SOURCE_IOU
                and p["raw"]["track"].get("flow") != "moved"
                and p["raw"]["track"].get("advice") != "rotated"
            ):
                score -= MOTION_STATIONARY_EVIDENCE_PENALTY * e["near"]
            choices.append((score, h))
        score, h = max(choices, key=lambda a: a[0])
        if score >= threshold:
            picked.append((p, h, score))
    return picked


def catalogue(entries, bb, aff, space):
    masks = space["candidates"]
    if not len(masks):
        return []
    quality = np.array(
        [0.56 * p["score"] + 0.22 * p["quality"] + 0.22 * p["plausible"] for p in masks]
    )
    order = np.argsort(-quality)
    keep = []
    for j in order:
        if not keep or overlaps(bb[j], bb[keep]).max() < INVENTORY_DUPLICATE_IOU:
            keep.append(j)
    rank = aff.copy()
    for i, p in enumerate(entries):
        rank[i] += 0.15 * p["old"] + 0.035 * quality
    rr, cc = linear_sum_assignment(
        np.column_stack(
            (
                rank[:, keep],
                np.full((len(entries), len(entries)), INVENTORY_UNMATCHED_SCORE),
            )
        ),
        maximize=True,
    )
    occupied = np.zeros(len(masks))
    for i, c in zip(rr, cc):
        if c >= len(keep):
            continue
        j = keep[c]
        over = overlaps(bb[j], bb)
        conf = aff[i, j] * (0.58 + 0.42 * entries[i]["rep"])
        occupied = np.maximum(occupied, over * conf)
    rows = []
    for j, s in enumerate(masks):
        physical = (
            0.31 * s["free"]
            + 0.23 * s["new"]
            + 0.22 * (1 - s["same"])
            + 0.14 * min(1.0, s["seen"] / INVENTORY_VISIBILITY_TARGET)
            + 0.10 * (1 - s["structure"])
        )
        inv = (
            0.31 * (1 - min(1, s["over"] / OLD_BOX_OVERLAP_TARGET))
            + 0.25 * (1 - min(1, s["owner"] / OLD_OWNER_FRACTION_TARGET))
            + 0.19 * (1 - min(1, s["sem"] / OLD_SEMANTIC_MATCH_TARGET))
            + 0.25 * (1 - occupied[j])
        )
        obj = (
            0.47 * s["score"]
            + 0.17 * s["quality"]
            + 0.18 * s["plausible"]
            + 0.18 * min(1, s["sam"] / SAM_CONFIDENCE_TARGET)
        )
        persist = (
            0.28 * s["unlisted"] + 0.24 * (1 - s["known"]) + 0.23 * inv + 0.25 * obj
        )
        q = 0.45 * obj + 0.29 * inv + 0.26 * physical
        rows.append(
            dict(
                s,
                physical=physical,
                inv=inv,
                obj=obj,
                persist=persist,
                q=q,
                occupied=float(occupied[j]),
            )
        )
    return rows


def ranked_arrivals(proposals, bb, inventory, mode, gain, scale):
    result = []
    kept = []

    def rank(s):
        if mode == "unlisted":
            v = 0.39 * s["persist"] + 0.39 * s["obj"] + 0.22 * s["inv"]
        elif mode == "strong":
            v = (
                0.45 * s["obj"]
                + 0.30 * s["inv"]
                + 0.25 * max(s["physical"], s["persist"])
            )
        else:
            raise ValueError(f"Unknown arrival ranking: {mode}")
        return (
            v
            - 0.22 * max(0, ARRIVAL_VISIBILITY_TARGET - s["seen"])
            - 0.15 * s["structure"]
        )

    for s, b in zip(inventory, bb):
        value = rank(s)
        full = np.array(s["full"])
        mask = np.array(s["samfull"])
        src = b.copy()
        if s["sam"] > MIN_SAM_CONFIDENCE_FOR_BOX_BLEND:
            src += SAM_BOX_BLEND_WEIGHT * (mask - b)
        src += FULL_BOX_BLEND_WEIGHT * (full - b)
        side = 0.5 * (scale - 1) * (src[3:] - src[:3])
        result.append((value, src + np.r_[-side, side], s["name"], False))
    for v, b, n in proposals:
        if v < MIN_ARRIVAL_PROPOSAL_SCORE or len(kept) >= MAX_ARRIVAL_PROPOSALS:
            break
        if (
            kept
            and overlaps(b, np.asarray(kept)).max() > ARRIVAL_PROPOSAL_DUPLICATE_IOU
        ):
            continue
        kept.append(b)
        ov = overlaps(b, bb)
        j = int(ov.argmax()) if len(ov) else None
        if j is not None and ov[j] > ARRIVAL_INVENTORY_MATCH_IOU:
            s = inventory[j]
            v += (
                gain
                * (
                    min(1.0, ov[j] / ARRIVAL_INVENTORY_IOU_TARGET)
                    * (rank(s) - ARRIVAL_INVENTORY_SCORE_BASELINE)
                )
                + ARRIVAL_INVENTORY_MATCH_BONUS * gain
            )
            b = b + ARRIVAL_INVENTORY_BOX_BLEND_WEIGHT * min(
                1.0, ov[j] / ARRIVAL_INVENTORY_IOU_TARGET
            ) * (bb[j] - b)
        else:
            v -= UNMATCHED_ARRIVAL_PENALTY * gain
        d = 0.5 * (scale - 1) * (b[3:] - b[:3])
        result.append((v, b + np.r_[-d, d], n, True))
    if mode == "strong" and len(bb):
        # Match the final extent from either proposal source to the same 3-D
        # inventory. A reference mask without a labelled owner supports an
        # addition to the inventory even if a surface already occupied the site.
        for i, (score, box, name, anchor) in enumerate(result):
            overlap = overlaps(box, bb)
            j = int(overlap.argmax())
            if overlap[j] > ARRIVAL_INVENTORY_MATCH_IOU:
                score += ARRIVAL_UNLISTED_WEIGHT * (
                    inventory[j]["unlisted"] - ARRIVAL_UNLISTED_BASELINE
                )
                result[i] = score, box, name, anchor
    return sorted(result, key=lambda p: -p[0])


def events(picked, rows, ath, extra, priority, quota=None):
    # Reserve confident new, unassigned objects before accepting a disputed source claim.
    candidates = [
        (v, b, n, anchor) for v, b, n, anchor in rows if v >= (ath if anchor else extra)
    ]
    boxes = np.asarray([b for _, b, _, _ in candidates]).reshape(-1, 6)
    scores = np.array([v for v, *_ in candidates])
    moves = []
    used = []
    for p, h, v in sorted(picked, key=lambda r: -r[2]):
        ov = overlaps(h["box"], boxes)
        m = ov > COMPETING_ARRIVAL_IOU
        if (
            m.any()
            and priority > 0
            and scores[m].max() + priority
            > v
            + CONFLICT_IDENTITY_WEIGHT * h["identity"]
            + CONFLICT_TRACK_WEIGHT * h["track"]
        ):
            continue
        used.append(h["box"])
        moves.append(
            dict(
                type="moved",
                reference_id=p["id"],
                revisit_id=len(moves) + 1,
                bbox=h["box"].round(5).tolist(),
            )
        )
    occupied = np.array(used).reshape(-1, 6)
    extras = []
    boxes = []
    for v, b, n, a in candidates:
        if (
            overlaps(b, occupied).max(initial=0.0) > ARRIVAL_MOVE_DUPLICATE_IOU
            or boxes
            and overlaps(b, np.array(boxes)).max() > FINAL_ARRIVAL_DUPLICATE_IOU
        ):
            continue
        boxes.append(b)
        extras.append(
            dict(
                type="added",
                name=n or "object",
                revisit_id=len(moves) + len(extras) + 1,
                bbox=b.round(5).tolist(),
            )
        )
        if quota is not None and len(extras) >= quota:
            break
    return moves + extras
