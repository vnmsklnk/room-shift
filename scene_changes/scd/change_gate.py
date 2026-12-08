"""Select one source state and one destination box per object."""

import numpy as np


def addition_ranks(rows, refine):
    choices = []
    for p in rows:
        observed = min(1.0, p["seen"] / 0.75)
        free = p["free"] / max(0.12, p["free"] + p["surface"])
        owner = max(
            min(1.0, p["compat"] / 0.55),
            min(1.0, p["agree"] / 0.66),
            0.65 * min(1.0, p["near_old"] / 0.70),
        )
        new = 0.55 * free + 0.30 * p["new"] + 0.15 * p["nolabel"]
        label = float(p["explicit"])
        views = min(1.0, np.log1p(p["views"]) / np.log(6))
        support = min(1.0, p["support"] / 3)
        obj = (
            0.30 * label
            + 0.25 * views
            + 0.15 * p["conf"]
            + 0.16 * min(1.0, p["n"] / 180)
            + 0.14 * support
        )
        a = min(1.0, p["base"] / 0.62)
        b = min(1.0, p["room"] / 0.62)
        v = min(1.0, p["yes"] / 0.62)
        vote = 0.48 * max(a, b) + 0.24 * min(a, b) + 0.28 * v
        shape = (
            min(1.0, p["middle"] / 0.14)
            * min(1.0, p["short"] / 0.055)
            * min(1.0, 2.8 / p["long"])
        )
        physical = (
            0.23 * new
            + 0.24 * (1 - owner)
            + 0.22 * observed
            + 0.19 * obj
            + 0.12 * shape
        )
        baseline = p["prior"]
        quality = 0.54 * physical + 0.23 * obj + 0.14 * vote + 0.09 * baseline
        quality -= 0.07 * max(0, (0.45 - p["seen"]) / 0.45)
        box = np.array(p["box"])
        box = (1 - refine) * box + refine * np.array(p["fused"])
        choices.append((float(quality), box, p["name"]))
    return sorted(choices, key=lambda p: -p[0])
