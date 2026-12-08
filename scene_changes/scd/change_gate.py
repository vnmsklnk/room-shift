"""Select one source state and one destination box per object."""

import numpy as np

# Evidence levels at which score components saturate
ADDITION_VISIBILITY_TARGET = 0.75
MIN_RAY_EVIDENCE = 0.12
COMPATIBLE_OWNER_IOU_TARGET = 0.55
OWNER_AGREEMENT_TARGET = 0.66
NEARBY_OWNER_MAX_SCORE = 0.65
NEARBY_OWNER_IOU_TARGET = 0.70
VIEW_COUNT_LOG_NORMALIZER = 6
SUPPORT_COUNT_TARGET = 3
POINT_COUNT_TARGET = 180
PROPOSAL_VOTE_TARGET = 0.62
TYPICAL_MIDDLE_EXTENT_M = 0.14
TYPICAL_SHORTEST_EXTENT_M = 0.055
TYPICAL_LONGEST_EXTENT_M = 2.8

# Final ranking
PHYSICAL_EVIDENCE_WEIGHT = 0.54
OBJECT_QUALITY_WEIGHT = 0.23
PROPOSAL_VOTE_WEIGHT = 0.14
PRIOR_SCORE_WEIGHT = 0.09
LOW_VISIBILITY_PENALTY = 0.07
LOW_VISIBILITY_THRESHOLD = 0.45


def addition_ranks(rows, refine):
    choices = []
    for p in rows:
        observed = min(1.0, p["seen"] / ADDITION_VISIBILITY_TARGET)
        free = p["free"] / max(MIN_RAY_EVIDENCE, p["free"] + p["surface"])
        owner = max(
            min(1.0, p["compat"] / COMPATIBLE_OWNER_IOU_TARGET),
            min(1.0, p["agree"] / OWNER_AGREEMENT_TARGET),
            NEARBY_OWNER_MAX_SCORE * min(1.0, p["near_old"] / NEARBY_OWNER_IOU_TARGET),
        )
        new = 0.55 * free + 0.30 * p["new"] + 0.15 * p["nolabel"]
        label = float(p["explicit"])
        views = min(1.0, np.log1p(p["views"]) / np.log(VIEW_COUNT_LOG_NORMALIZER))
        support = min(1.0, p["support"] / SUPPORT_COUNT_TARGET)
        obj = (
            0.30 * label
            + 0.25 * views
            + 0.15 * p["conf"]
            + 0.16 * min(1.0, p["n"] / POINT_COUNT_TARGET)
            + 0.14 * support
        )
        a = min(1.0, p["base"] / PROPOSAL_VOTE_TARGET)
        b = min(1.0, p["room"] / PROPOSAL_VOTE_TARGET)
        v = min(1.0, p["yes"] / PROPOSAL_VOTE_TARGET)
        vote = 0.48 * max(a, b) + 0.24 * min(a, b) + 0.28 * v
        shape = (
            min(1.0, p["middle"] / TYPICAL_MIDDLE_EXTENT_M)
            * min(1.0, p["short"] / TYPICAL_SHORTEST_EXTENT_M)
            * min(1.0, TYPICAL_LONGEST_EXTENT_M / p["long"])
        )
        physical = (
            0.23 * new
            + 0.24 * (1 - owner)
            + 0.22 * observed
            + 0.19 * obj
            + 0.12 * shape
        )
        baseline = p["prior"]
        quality = (
            PHYSICAL_EVIDENCE_WEIGHT * physical
            + OBJECT_QUALITY_WEIGHT * obj
            + PROPOSAL_VOTE_WEIGHT * vote
            + PRIOR_SCORE_WEIGHT * baseline
        )
        quality -= LOW_VISIBILITY_PENALTY * max(
            0, (LOW_VISIBILITY_THRESHOLD - p["seen"]) / LOW_VISIBILITY_THRESHOLD
        )
        box = np.array(p["box"])
        box = (1 - refine) * box + refine * np.array(p["fused"])
        choices.append((float(quality), box, p["name"]))
    return sorted(choices, key=lambda p: -p[0])
