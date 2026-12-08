"""Allocate physical destinations jointly to source instances, including the option to stay."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from scene_changes.data import STATIC
from scene_changes.features.observed_scene import overlaps
from scene_changes.scd.gallery_decisions import reference_scores
from scene_changes.scd.mobility import mobility_class


def room_problem(scene):
    rows = reference_scores(scene["objects"], 0.17)
    labels = [r["obj"]["semantic"] for r in rows]
    original = np.asarray([r["obj"]["original"] for r in rows]).reshape(-1, 6)
    sizes = np.maximum(0.015, original[:, 3:] - original[:, :3])
    proposals = []
    for i, row in enumerate(rows):
        p = row["obj"]
        choices = []
        for v, h in row["rank"]:
            b = h["box"]
            k = h["kind"]
            at_old = overlaps(np.array(b), original[i : i + 1])[0]
            agreed = max(
                (
                    u["fit"]
                    for _, u in row["rank"]
                    if u["kind"] == "rigid"
                    and overlaps(np.asarray(b), np.array([u["box"]]))[0] > 0.4
                ),
                default=0.0,
            )
            passive = (
                p["track"].get("advice") == "same" and p["track"].get("flow") != "moved"
            )
            legal = labels[i] not in STATIC
            bonus = (
                0.11 * (k == "base" and row["trusted"])
                + 0.04 * (k == "base")
                + 0.035 * agreed
            )
            bonus -= 0.075 * (k == "search") + 0.05 * (at_old > 0.64 and passive)
            choices.append(
                dict(
                    box=b,
                    kind=k,
                    value=v + bonus,
                    local=at_old,
                    valid=legal,
                    identity=h["sim"],
                    support=h["relative"],
                )
            )
        e = p["evidence"]
        steady = (
            0.29 * e["photo"]
            + 0.20 * e["near"]
            + 0.20 * e["surface"]
            + 0.16 * row["rank"][-1][1]["local"]
            + 0.15 * (p["track"].get("flow") == "same")
        )
        middle = np.sort(sizes[i])[1]
        missing = (
            row["missing"] + 0.045 * (1 - min(1, middle / 0.45)) + 0.03 * (1 - steady)
        )
        proposals.append(
            dict(
                options=choices,
                steady=steady,
                missing=missing,
                eligible=p["seen"] >= 0.5,
                oid=p["oid"],
                disputed=row["disputed"],
                trusted=row["trusted"],
                label=labels[i],
                size=middle,
                port=mobility_class(labels[i]),
                old=original[i],
            )
        )
    return proposals


def cluster(rows, overlap):
    # A proposal can have several sources. Give duplicate boxes one assignment column.
    choices = [
        (x["value"], i, j, x["box"])
        for i, p in enumerate(rows)
        for j, x in enumerate(p["options"])
    ]
    choices.extend((0.95, i, -1, p["old"]) for i, p in enumerate(rows))
    clusters = []
    codes = {}
    for _, i, j, b in sorted(choices, key=lambda a: -a[0]):
        ov = overlaps(np.asarray(b), np.asarray(clusters).reshape(-1, 6))
        if ov.max(initial=0.0) > overlap:
            k = int(ov.argmax())
        else:
            k = len(clusters)
            clusters.append(b)
        codes[i, j] = k
    return codes, len(clusters)


def allocate(rows, groups, gate, removal, steady, portable, bias):
    codes, m = groups
    n = len(rows)
    matrix = np.full((n, m + n), -100.0)
    decisions = {}
    for i, p in enumerate(rows):
        # A visible unaccounted source can choose a private disappearance column.
        missing = p["missing"]
        is_gone = p["eligible"] and missing >= removal
        null = max(0.0, (missing - removal) * bias) if is_gone else 0.0
        matrix[i, m + i] = null
        decisions[i, m + i] = ("removed" if is_gone else "none", None)
        k = codes[i, -1]
        matrix[i, k] = steady * (p["steady"] - 0.30) + 0.012
        decisions[i, k] = ("same", None)
        for j, h in enumerate(p["options"]):
            if not h["valid"]:
                continue
            k = codes[i, j]
            v = h["value"] - gate
            v += portable * (p["port"] + 0.35 * min(1, p["size"] / 0.6) - 0.40)
            if v > matrix[i, k]:
                matrix[i, k] = v
                decisions[i, k] = ("moved", h["box"])
    rr, cc = linear_sum_assignment(matrix, maximize=True)
    moved = []
    for i, c in zip(rr, cc):
        p = rows[i]
        kind, b = decisions[i, c]
        if kind == "moved":
            moved.append(
                dict(
                    type=kind, reference_id=p["oid"], revisit_id=len(moved) + 1, bbox=b
                )
            )
    return moved
