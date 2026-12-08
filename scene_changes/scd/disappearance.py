"""Estimate disappearance for visible, unclaimed source instances."""

import numpy as np


def missing_scores(sources, space):
    result = []
    for source in sources:
        p = source["raw"]
        k = p["oid"]
        if p["seen"] < 0.5:
            continue
        s = space["source"].get(str(k), {})
        v = source["gone"]
        old = np.asarray(p["original"])
        size = np.sort(old[3:] - old[:3])
        # Exact observation coverage is required. Clear depth behind a previously occupied
        # surface, disappearance from the 3-D inventory, and portability are independent cues.
        small = 1 - min(1, size[1] / 0.53)
        identity = s.get("local", 0) * s.get("represent", 0)
        v += 0.10 * (0.40 - identity) + 0.06 * (small - 0.50)
        result.append((k, float(v)))
    return result
