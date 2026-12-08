"""Fuse whole-object nominations with open-vocabulary evidence from registered camera views."""

import numpy as np

from scene_changes.features.observed_scene import overlaps


def describe_ground(rows, base):
    native = np.array([p["box"] for p in rows]).reshape(-1, 6)
    measure = list(rows)
    for p in base["candidates"]:
        if p["kind"] != 3:
            continue
        b = np.array(p["box"])
        o = overlaps(b, native)
        near = rows[o.argmax()] if len(o) else None
        if near:
            measure.append(
                dict(
                    near,
                    box=p["box"],
                    name=p["name"],
                    prior=p["prior"],
                    origin="anchor",
                )
            )
    return measure
