"""Estimate disappearance for visible, unclaimed source instances."""

import numpy as np

from scene_changes.settings import DEFAULT_MINIMUM_SOURCE_VISIBILITY

SMALL_OBJECT_SIZE_TARGET_M = 0.53
LOCAL_IDENTITY_WEIGHT = 0.10
LOCAL_IDENTITY_BASELINE = 0.40
SMALL_OBJECT_WEIGHT = 0.06
SMALL_OBJECT_BASELINE = 0.50


def missing_scores(
    sources, space, *, minimum_source_visibility=DEFAULT_MINIMUM_SOURCE_VISIBILITY
):
    result = []
    for source in sources:
        p = source["raw"]
        k = p["oid"]
        if p["seen"] < minimum_source_visibility:
            continue
        s = space["source"].get(str(k), {})
        v = source["gone"]
        old = np.asarray(p["original"])
        size = np.sort(old[3:] - old[:3])
        # Exact observation coverage is required. Clear depth behind a previously occupied
        # surface, disappearance from the 3-D inventory, and portability are independent cues.
        small = 1 - min(1, size[1] / SMALL_OBJECT_SIZE_TARGET_M)
        identity = s.get("local", 0) * s.get("represent", 0)
        v += LOCAL_IDENTITY_WEIGHT * (
            LOCAL_IDENTITY_BASELINE - identity
        ) + SMALL_OBJECT_WEIGHT * (small - SMALL_OBJECT_BASELINE)
        result.append((k, float(v)))
    return result
