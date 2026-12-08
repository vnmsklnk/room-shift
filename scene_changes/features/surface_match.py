"""Compare sampled geometry and appearance of complete instances in the two surveys."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from scene_changes.data import STATIC, alignment, reference, transform
from scene_changes.features.appearance import (
    TokenCloud,
    bounded,
    load_pair,
    normalized,
    same_class,
)
from scene_changes.features.observed_scene import evidence, overlaps, ray_evidence
from scene_changes.features.proposals import GENERIC, bbox, single_source_masks
from scene_changes.features.surface_instances import groups
from scene_changes.paths import WORK
from scene_changes.scd.candidate_scores import SOURCES, mapped_box
from scene_changes.scd.change_candidates import box_array


def distribution(colors):
    bins = np.clip((colors / 32).astype(int), 0, 7)
    return np.sqrt(
        np.concatenate([np.bincount(b, minlength=8) for b in bins.T])
        / (3 * max(1, len(colors)))
    )


def enclosed(tree, points, bound):
    half = (bound[3:] - bound[:3]) * 0.5
    center = bound[:3] + half
    idx = np.array(
        tree.query_ball_point(center, np.linalg.norm(half) + 0.015), dtype=int
    )
    return idx[np.all(np.abs(points[idx] - center) <= half + 0.008, axis=1)]


def descriptor(tokens, nearest, colors, idx):
    ids = np.unique(nearest[idx])
    return normalized(tokens[ids].mean(0)), distribution(colors[idx])


def surfaces(ref, rev, base):
    state = evidence(ref, rev, SOURCES)
    adjust = np.asarray(state["adjust"])
    world = adjust @ alignment(ref, rev)
    inv = np.linalg.inv(adjust)
    names, mesh, oids = reference(ref)
    mt = cKDTree(mesh)
    with (
        np.load(WORK / "dense-clouds" / (ref + ".npz")) as a,
        np.load(WORK / "dense-clouds" / (rev + ".npz")) as b,
    ):
        rp, rc = a["p"], a["c"].astype("f")
        vp, vc = transform(b["p"], world), b["c"].astype("f")
    rt, rf, vt, vf = load_pair(ref, rev, world)
    before, after = cKDTree(rp), cKDTree(vp)
    rtree, vtree = cKDTree(rt), cKDTree(vt)
    _, ri = rtree.query(rp)
    _, vi = vtree.query(vp)
    old_distance, old_nn = before.query(vp)
    md, mi = mt.query(vp)
    owner = np.where(md < 0.07, oids[mi], 0)
    consistent = old_distance < 0.035
    bias = (
        np.median(vc[consistent] - rc[old_nn[consistent]], axis=0)
        if consistent.any()
        else 0.0
    )
    vc = np.clip(vc - bias, 0, 255)
    color_diff = np.linalg.norm(vc - rc[old_nn], axis=1)
    app = (TokenCloud(rt, rf).supports(vt, vf))[vi]
    rays = ray_evidence(ref, vp, np.eye(4))
    seen, free, surface = rays.T
    change = (
        0.40 * np.minimum(1, old_distance / 0.10)
        + 0.27 * free
        + 0.18 * np.minimum(1, color_diff / 85)
        + 0.15 * (1 - app)
    )
    structure = (
        np.isin(owner, [k for k, n in names.items() if n in STATIC])
        & (old_distance < 0.055)
        & (color_diff < 58)
    )
    d, ii = mt.query(rp)
    original = np.where(d < 0.085, oids[ii], 0)
    objects = base["objects"]
    keys = [p["oid"] for p in objects]
    source_boxes = box_array([state["objects"][str(k)]["box"] for k in keys])
    source_names = [names[k] for k in keys]
    sig = []
    col = []
    for k in keys:
        j = np.flatnonzero(original == k)
        if not len(j):
            _, j = before.query(bounded(mesh[oids == k], 160))
        a, b = descriptor(rf, ri, rc, j)
        sig.append(a)
        col.append(b)
    sig, col = np.asarray(sig), np.asarray(col)
    masks = []
    for directory in SOURCES:
        masks.extend(single_source_masks(rev, world, vp, directory))
    regions = groups(vp, vc, vf[vi], change, structure, owner, old_distance, seen)
    options = [(m.ids, m.box, m.name, m.views, m.confidence, "mask") for m in masks]
    options.extend((j, b, "", 0, 0.0, "surface") for j, b in regions)
    # Include visually proposed destinations even if several small masks split the object.
    for o in objects:
        for e in o["nominations"]:
            if e.get("type") == "moved":
                b = mapped_box(np.asarray(e["bbox"]), adjust)
                j = enclosed(after, vp, b)
                if len(j) > 10:
                    options.append((j, b, o["semantic"], 0, 0.0, "track"))
    for p in base["candidates"]:
        if p["kind"] not in (0, 1, 3):
            continue
        b = mapped_box(np.asarray(p["box"]), adjust)
        j = enclosed(after, vp, b)
        if len(j) > 10:
            options.append((j, b, p["name"], 0, 0.0, "visual"))
    raw = base["candidates"]
    raw_boxes = box_array([p["box"] for p in raw])
    bbox_native = transform(vp, inv)
    descriptors = []
    colors = []
    rows = []
    sizes = np.maximum(source_boxes[:, 3:] - source_boxes[:, :3], 0.015)
    dim = np.sort(sizes, axis=1)
    for j, b, label, nviews, conf, origin in options:
        j = np.array(j)
        dims = np.sort(b[3:] - b[:3])
        if len(j) < 15 or dims[-1] > 4.0 or dims[1] < 0.045:
            continue
        native = (
            bbox(bbox_native[j], 0.009, 0.022)
            if origin in ("mask", "surface")
            else mapped_box(b, inv)
        )
        np.maximum(native[3:] - native[:3], 0.01)
        feature, hist = descriptor(vf, vi, vc, j)
        descriptors.append(feature)
        colors.append(hist)
        match = overlaps(native, raw_boxes)
        best = raw[int(match.argmax())] if match.max(initial=0.0) > 0.17 else {}
        label = label or best.get("name") or "object"
        sem = np.array([same_class(n, {label}) for n in source_names])
        over = overlaps(b, source_boxes)
        relsize = np.exp(-np.abs(np.log(dim / np.maximum(dims, 0.02))).mean(axis=1))
        count = np.array([(owner[j] == k).mean() for k in keys])
        local = float(np.max(count * relsize))
        match_old = float(np.max(over * relsize))
        votes = {
            k: max(
                (
                    float(raw[i][k]) * min(1, match[i] / 0.7)
                    for i in np.flatnonzero(match > 0.25)
                ),
                default=0.0,
            )
            for k in ("prior", "base", "room", "yes", "no")
        }
        p = dict(
            box=native.tolist(),
            name=label,
            origin=origin,
            views=nviews,
            conf=conf,
            n=len(j),
            short=float(dims[0]),
            middle=float(dims[1]),
            long=float(dims[2]),
            seen=float(seen[j].mean()),
            free=float(free[j].mean()),
            surface=float(surface[j].mean()),
            photo=float(((color_diff[j] < 39) & (old_distance[j] < 0.058)).mean()),
            app=float(app[j].mean()),
            new=float((old_distance[j] > 0.065).mean()),
            bare=float((owner[j] == 0).mean()),
            owner=local,
            known=match_old,
            shared=float(np.max(over[sem], initial=0.0)),
            sem_owner=float(np.max(count[sem], initial=0.0)),
            explicit=label
            not in STATIC | GENERIC | {"personal item", "object", "region", ""},
            structure=float(structure[j].mean()),
            **votes,
        )
        rows.append(p)
    if not rows:
        return dict(objects=objects, candidates=[])
    boxes = box_array([p["box"] for p in rows])
    dsize = np.maximum(boxes[:, 3:] - boxes[:, :3], 0.025)
    centers = (boxes[:, 3:] + boxes[:, :3]) / 2
    old_native = box_array([p["original"] for p in objects])
    center_old = (old_native[:, 3:] + old_native[:, :3]) / 2
    distance = np.linalg.norm(center_old[:, None] - centers, axis=-1)
    semantics = np.array(
        [
            [same_class(n, {p["name"]}) and p["explicit"] for p in rows]
            for n in source_names
        ]
    )
    ov = np.array([overlaps(box, boxes) for box in old_native])
    sh = np.exp(-np.abs(np.log(dim[:, None, :] / np.sort(dsize, axis=1))).mean(-1))
    visual = np.clip((sig @ np.asarray(descriptors).T + 0.03) / 0.96, 0, 1)
    color = np.clip((col @ np.asarray(colors).T - 0.43) / 0.57, 0, 1)
    affinity = (
        0.34 * visual
        + 0.22 * sh
        + 0.16 * color
        + 0.14 * semantics
        + 0.14 * np.maximum(ov, np.exp(-distance / 0.24))
    )
    objqual = np.array(
        [
            min(1, np.log1p(p["views"]) / np.log(6)) * 0.45
            + 0.32 * p["explicit"]
            + 0.23 * min(1, p["n"] / 180)
            for p in rows
        ]
    )
    merit = affinity + 0.028 * objqual[None, :]
    # Perform the assignment on spatially distinct instances only. Near-duplicate component
    # hypotheses are retained as measurements of extent for the later box decisions.
    order = sorted(
        range(len(rows)),
        key=lambda j: (
            -(
                objqual[j]
                + 0.40 * rows[j]["conf"]
                + 0.16 * rows[j]["base"]
                + 0.14 * rows[j]["room"]
            )
        ),
    )
    keep = []
    for j in order:
        if not keep or overlaps(boxes[j], boxes[keep]).max() < 0.34:
            keep.append(j)
    kk = np.array(keep, dtype=int)
    score = np.column_stack((merit[:, kk], np.full((len(keys), len(keys)), 0.58)))
    aa, bb = linear_sum_assignment(score, maximize=True)
    assigned = {i: kk[v] for i, v in zip(aa, bb) if v < len(kk)}
    for i, p in enumerate(objects):
        picked = assigned.get(i)
        nearby = np.array(
            [b for b in kk if distance[i, b] > 0.08 and ov[i, b] < 0.86], dtype=int
        )
        if len(nearby):
            j = int(nearby[np.argmax(merit[i, nearby])])
        else:
            j = int(kk[merit[i, kk].argmax()])
        p["alternative"] = []
        for v in (picked, j):
            if v is None:
                p["alternative"].append(None)
                continue
            p["alternative"].append(
                dict(
                    box=boxes[v].tolist(),
                    score=float(affinity[i, v]),
                    sem=bool(semantics[i, v]),
                    appearance=float(visual[i, v]),
                    shape=float(sh[i, v]),
                    color=float(color[i, v]),
                    dist=float(distance[i, v]),
                    over=float(ov[i, v]),
                    origin=rows[v]["origin"],
                )
            )
        for e in p["nominations"]:
            if e.get("type") != "moved":
                continue
            cross = overlaps(np.asarray(e["bbox"]), boxes)
            v = int(np.argmax(cross))
            e["affinity"] = float(affinity[i, v])
            e["measurement"] = rows[v]["origin"]
            e["color"] = float(color[i, v])
            e["appearance"] = float(visual[i, v])
            e["overlap"] = float(ov[i, v])
    for j, p in enumerate(rows):
        other = distance[:, j] > 0.18
        old = ~other
        p["identity"] = float(affinity[:, j].max())
        p["at_old"] = float((affinity[:, j] * old).max())
        p["other"] = float((affinity[:, j] * other).max())
        placed = [
            float(
                overlaps(boxes[j], boxes[[k]])[0]
                * max(0.0, (affinity[i, k] - 0.52) / 0.48)
            )
            for i, k in assigned.items()
        ]
        p["assigned"] = max(placed, default=0.0)
    return dict(objects=objects, candidates=rows)
