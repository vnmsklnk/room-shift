"""Summarize reference identities and revisit object proposals before making change decisions."""

import numpy as np

from scene_changes.data import STATIC
from scene_changes.features.appearance import same_class
from scene_changes.features.observed_scene import evidence, overlaps
from scene_changes.features.proposals import GENERIC
from scene_changes.features.source_visibility import coverage
from scene_changes.scd.candidate_scores import (
    SOURCES,
    additions,
    mapped_box,
    reference_changes,
    removal_score,
)
from scene_changes.scd.tracking.room_search import survey
from scene_changes.scd.tracking.tracking_cache import tracking


def box_array(rows):
    return np.asarray(rows, dtype=float).reshape(-1, 6)


def extract_pair(ref, rev):
    state = evidence(ref, rev, SOURCES)
    tracked = tracking(ref, rev)
    surveyed = survey(ref, rev)
    visibility = coverage(ref, rev)
    adjustment = np.asarray(state["adjust"])
    inverse = np.linalg.inv(adjustment)
    source = {int(k): p for k, p in state["objects"].items()}
    tracks = {p["oid"]: p for p in tracked["objects"]}
    nominations = [
        {e["reference_id"]: e for e in events if e["type"] != "added"}
        for events in (tracked["events"], surveyed)
    ]
    objects = []
    for key, obj in source.items():
        seen, free, surface = visibility[str(key)]
        track = tracks.get(key, {})
        proposals = [g.get(key, {}) for g in nominations]
        empty = removal_score(obj, track)
        disappearance = (
            0.64 * empty + 0.21 * free / max(0.18, seen) + 0.15 * (1 - surface)
        )
        if any(e.get("type") == "removed" for e in proposals):
            disappearance = max(disappearance, 0.73 + 0.12 * free)
        objects.append(
            dict(
                oid=key,
                original=mapped_box(np.asarray(obj["box"]), inverse).tolist(),
                semantic=obj["name"],
                seen=seen,
                free=free,
                surface=surface,
                score=disappearance,
                evidence=obj,
                track=track,
                nominations=proposals,
            )
        )

    props = state["proposals"]
    tag_boxes = box_array([p["box"] for p in props])
    old_boxes = box_array([p["box"] for p in source.values()])
    names = [p["name"] for p in source.values()]
    placed = [
        [e for e in events if e["type"] == "added"]
        for events in (tracked["events"], surveyed)
    ]
    tag_native = box_array([mapped_box(b, inverse) for b in tag_boxes])
    # The published detector supplies an additional vote at its original threshold scale.
    tracked_moves, _, claimed = reference_changes(
        source, tracked, surveyed, visibility, adjustment
    )
    prior = additions(
        state, tracked, surveyed, tracked_moves, claimed, threshold=0.0, limit=10000
    )
    options = [
        (p["bbox"], p["name"], kind)
        for kind, events in enumerate(placed)
        for p in events
    ]
    options.extend((b, p["name"], 2) for b, p in zip(tag_native, props))
    options.extend((b, n, 3) for _, b, n in prior)
    visual = tracked["visual"]
    vb = box_array([mapped_box(np.asarray(e["box"]), inverse) for e in visual])
    options.extend((b, e["name"], 4) for b, e in zip(vb, visual))
    groups = [box_array([p["bbox"] for p in events]) for events in placed]
    pb = box_array([b for _, b, _ in prior])
    ps = np.array([s for s, _, _ in prior])
    rows = []
    for box, label, kind in options:
        box = np.asarray(box)
        match = overlaps(box, tag_native)
        index = int(np.argmax(match)) if len(match) else None
        obs = props[index] if index is not None and match[index] > 0.17 else {}
        label = label or obs.get("name") or "object"
        size = np.maximum(box[3:] - box[:3], 0.005)
        ordered = np.sort(size)
        explicit = bool(
            label not in STATIC | GENERIC | {"region", "personal item", "object", ""}
        )
        if label in STATIC:
            continue
        similar = [j for j, n in enumerate(names) if same_class(n, {label})]
        old_match = overlaps(mapped_box(box, adjustment), old_boxes)
        compat = old_match[similar].max(initial=0.0)
        dims = np.sort(np.maximum(old_boxes[:, 3:] - old_boxes[:, :3], 0.008), axis=1)
        affinity = np.exp(-np.abs(np.log(dims / ordered)).mean(axis=1))
        agreement = overlaps(box, vb)
        yes = 0.0
        no = 0.0
        for j in np.flatnonzero(agreement > 0.15):
            if visual[j]["advice"] == "new":
                yes = max(yes, agreement[j])
            if visual[j]["advice"] in ("same", "part"):
                no = max(no, agreement[j])
        pm = overlaps(box, pb)
        ix = int(pm.argmax()) if len(pm) else None
        prior_score = float(ps[ix]) if ix is not None and pm[ix] > 0.65 else 0.0
        if kind == 3:
            prior_score = ps[ix]
        votes = [float(overlaps(box, g).max(initial=0.0)) for g in groups]
        good = match > 0.40
        fused = (
            np.average(tag_native[good], axis=0, weights=match[good] ** 2)
            if np.any(good)
            else box
        )
        rows.append(
            dict(
                box=box.tolist(),
                fused=fused.tolist(),
                name=label,
                kind=kind,
                prior=prior_score,
                near_old=float(old_match.max(initial=0.0)),
                compat=float(compat),
                typical=float(affinity[similar].max(initial=0.0)),
                yes=float(yes),
                no=float(no),
                explicit=explicit,
                base=votes[0],
                room=votes[1],
                seen=obs.get("vis", 0.38),
                free=obs.get("free", 0.30),
                surface=obs.get("surface", 0.3),
                new=obs.get("new", 0.4),
                nolabel=obs.get("no_label", 0.4),
                owner=obs.get("owner", 0.3),
                agree=obs.get("agree", 0.15),
                sem=obs.get("sem", 0.15),
                views=obs.get("views", 0),
                n=obs.get("n", 0),
                conf=obs.get("conf", 0.0),
                support=int(good.sum()),
                short=float(ordered[0]),
                middle=float(ordered[1]),
                long=float(ordered[2]),
            )
        )
    return dict(objects=objects, candidates=rows)
