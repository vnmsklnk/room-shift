"""Re-name Added events conservatively using independent readings of their boxed RGB views."""

import numpy as np

from scene_changes.data import alignment
from scene_changes.features.appearance import same_class
from scene_changes.features.cache import path_for, read
from scene_changes.features.observed_scene import overlaps
from scene_changes.features.proposals import canonical
from scene_changes.naming.labels import label_pair
from scene_changes.naming.normalize import shorten


def proposal_groups(ref, rev):
    path = path_for("measured", ref, rev)
    if not path.is_file():
        return []
    data = read(path)
    if (data["reference"], data["revisit"]) != (ref, rev):
        raise ValueError("Measurement pair identity mismatch")
    # The fused group (kind 3) reuses the other proposals.
    groups = [
        [r for r in data["raw"]["candidates"] if r["kind"] == kind]
        for kind in (0, 1, 2, 4)
    ]
    groups.append([r for r in data["space"]["candidates"] if r["specific"]])
    return [
        ([r["name"] for r in group], np.array([r["box"] for r in group]))
        for group in groups
        if group
    ]


def confirmed_name(box, initial, guided, independent, groups):
    visual = guided if guided == independent else initial
    scores = dict.fromkeys((initial, guided, independent), 0.0)
    for labels, boxes in groups:
        overlap = overlaps(np.asarray(box), boxes)
        near = np.flatnonzero(overlap > 0.25)
        for name in scores:
            category = {canonical(name)}
            scores[name] += max(
                (overlap[i] for i in near if same_class(labels[i], category)),
                default=0.0,
            )
    best = max(scores, key=scores.get)
    # At most one IoU vote per source. Reversing the visual decision requires
    # corroboration from at least three proposal families.
    return best if scores[best] > scores[visual] + 2.0 else visual


def confirm_pair(pair):
    alignment(pair["reference"], pair["revisit"])
    suggested = label_pair(pair, ["guided"])["guided"]
    names = {}
    corrections = {}
    disputed = []
    for event, proposal in zip(pair["events"], suggested["events"], strict=True):
        if event["type"] != "added":
            continue
        local = event["revisit_id"]
        names[local] = shorten(event["name"])
        proposed = shorten(proposal["name"])
        if proposed != names[local]:
            corrections[local] = proposed
            disputed.append(event)
    if disputed:
        groups = proposal_groups(pair["reference"], pair["revisit"])
        independent = label_pair(dict(pair, events=disputed), ["full"])["full"]
        for event in independent["events"]:
            local = event["revisit_id"]
            names[local] = confirmed_name(
                event["bbox"],
                names[local],
                corrections[local],
                shorten(event["name"]),
                groups,
            )
    return dict(
        pair,
        events=[
            dict(e, name=names[e["revisit_id"]]) if e["type"] == "added" else e
            for e in pair["events"]
        ],
    )
