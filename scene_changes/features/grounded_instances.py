"""Lift image-grounded changes into 3-D and check them against other views and old surfaces."""

import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import (
    STATIC,
    Sequence,
    alignment,
    project,
    reference,
    transform,
)
from scene_changes.features.appearance import same_class
from scene_changes.features.change_views import observations
from scene_changes.features.observed_scene import overlaps, ray_evidence
from scene_changes.features.proposals import (
    GENERIC,
    bbox,
    mask_observations,
    single_source_masks,
)
from scene_changes.geometry import correspondences, scene_adjust
from scene_changes.paths import WORK
from scene_changes.scd.change_candidates import box_array


def box_support(boxes, seq, frame, rects, names, world):
    """Return the best image evidence per later box, accounting for projection and occlusion."""
    camera = np.linalg.inv(world @ seq.pose(frame) @ seq.ec)
    depth_cam = np.linalg.inv(world @ seq.pose(frame) @ seq.ed)
    depth = seq.depth(frame)
    bounds = seq.rgb_shape[::-1]
    unit = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T
    cloud = boxes[:, None, :3] + unit[None, :, :] * (
        boxes[:, None, 3:] - boxes[:, None, :3]
    )
    local = transform(cloud, camera)
    uv = project(local.reshape(-1, 3), seq.kc).reshape(-1, 8, 2) / bounds
    low, high = uv.min(1), uv.max(1)
    lo = np.clip(low, 0, 1)
    hi = np.clip(high, 0, 1)
    size = np.maximum(0, hi - lo)
    area = np.prod(size, axis=1)
    fraction = area / np.maximum(np.prod(high - low, axis=1), 1e-8)
    center = transform((boxes[:, :3] + boxes[:, 3:]) * 0.5, depth_cam)
    pix = np.rint(project(center, seq.kd)).astype(int)
    valid = (
        (local[:, :, 2].min(1) > 0.14)
        & (fraction > 0.33)
        & (area > 0.0008)
        & np.all((pix >= 0) & (pix < depth.shape[::-1]), axis=1)
    )
    z = depth[
        pix[:, 1].clip(0, depth.shape[0] - 1), pix[:, 0].clip(0, depth.shape[1] - 1)
    ]
    dmin = transform(cloud, depth_cam)[:, :, 2].min(1)
    valid &= z + 0.09 >= dmin
    best = np.zeros(len(boxes))
    semantic = np.zeros(len(boxes))
    best_names = [""] * len(boxes)
    for r in rects:
        rect = np.asarray(r["rect"])
        inter = np.maximum(0, np.minimum(hi, rect[2:]) - np.maximum(lo, rect[:2])).prod(
            1
        )
        r_area = np.prod(rect[2:] - rect[:2])
        ov = inter / np.maximum(1e-8, area + r_area - inter)
        mask = valid & (ov > best)
        for k in np.flatnonzero(mask):
            best_names[k] = r["name"]
            semantic[k] = same_class(r["name"], {names[k]})
        best[mask] = ov[mask]
    return best, valid, semantic, best_names


def build(ref, rev, scene):
    g = alignment(ref, rev)
    names, mesh, ids = reference(ref)
    mt = cKDTree(mesh)
    with (
        np.load(WORK / "dense-clouds" / (ref + ".npz")) as a,
        np.load(WORK / "dense-clouds" / (rev + ".npz")) as b,
    ):
        ai, bi, _ = correspondences(a["d"], b["d"])
        adjust = scene_adjust(a["k"][ai], transform(b["k"][bi], g))
        world = adjust @ g
        np.linalg.inv(adjust)
        rp, rc = a["p"], a["c"].astype("f")
        native = transform(b["p"], g)
        vp = transform(b["p"], world)
        vc = b["c"].astype("f")
    td, ti = cKDTree(rp).query(vp)
    md, mi = mt.query(vp)
    owner = np.where(md < 0.07, ids[mi], 0)
    seen, free, surface = ray_evidence(ref, vp, np.eye(4)).T
    ok = td < 0.035
    bias = np.median(vc[ok] - rc[ti[ok]], axis=0) if ok.any() else 0
    photo = np.linalg.norm(vc - bias - rc[ti], axis=1) < 50
    objects = scene["objects"]
    old = box_array([p["original"] for p in objects])
    keys = [o["oid"] for o in objects]
    source = scene["candidates"]
    sb = box_array([p["box"] for p in source])
    candidates = []
    masks = single_source_masks(rev, world, vp, "sam-ground")
    parts = mask_observations(rev, world, vp, "sam-ground")
    areas = [(m.ids, m.name, m.views, m.confidence, "ground") for m in masks]
    areas.extend((j, n, 1, cf, "frame") for _, j, n, cf in parts)
    for j, label, views, conf, origin in areas:
        b = bbox(native[j], 0.004, 0.022)
        size = np.sort(b[3:] - b[:3])
        if size[1] < 0.045 or size[-1] > 4.0 or len(j) < 15:
            continue
        match = overlaps(b, sb)
        nearest = source[match.argmax()] if match.max(initial=0.0) > 0.17 else {}
        ov = overlaps(b, old)
        measured = np.array([np.mean(owner[j] == k) for k in keys])
        sem = np.array([same_class(o["semantic"], {label}) for o in objects])
        dims = np.sort(np.maximum(old[:, 3:] - old[:, :3], 0.008), axis=1)
        shape = np.exp(-np.abs(np.log(dims / size)).mean(axis=1))
        add = dict(nearest)
        add.update(
            box=b.tolist(),
            name=label,
            origin=origin,
            views=views,
            conf=float(conf),
            n=len(j),
            short=float(size[0]),
            middle=float(size[1]),
            long=float(size[2]),
            seen=float(seen[j].mean()),
            free=float(free[j].mean()),
            surface=float(surface[j].mean()),
            new=float((td[j] > 0.065).mean()),
            bare=float((owner[j] == 0).mean()),
            photo=float(((td[j] < 0.058) & photo[j]).mean()),
            owner=float((measured * shape).max()),
            known=float((ov * shape).max()),
            shared=float(ov[sem].max(initial=0)),
            sem_owner=float(measured[sem].max(initial=0)),
            explicit=bool(label not in STATIC | GENERIC | {"object", "personal item"}),
            structure=float(
                np.isin(owner[j], [k for k in names if names[k] in STATIC]).mean()
            ),
        )
        for key in ("prior", "base", "room", "yes", "no"):
            add[key] = max(
                (
                    source[i][key] * min(1, match[i] / 0.7)
                    for i in np.flatnonzero(match > 0.25)
                ),
                default=0.0,
            )
        for k, d in [
            ("assigned", 0.0),
            ("app", 0.35),
            ("at_old", 0.4),
            ("other", 0.45),
            ("identity", 0.52),
        ]:
            add.setdefault(k, d)
        candidates.append(add)
    candidates.extend(dict(p) for p in source)
    if not candidates:
        return []
    # The projection uses boxes in nominal reference coordinates, with the nominal global pose.
    boxes = box_array([p["box"] for p in candidates])
    labels = [p["name"] for p in candidates]
    detections = observations(ref, rev)
    frames = {}
    for r in detections:
        frames.setdefault(r["frame"], []).append(r)
    seq = Sequence(rev)
    votes = []
    valid = []
    semantic = []
    winner = np.zeros(len(boxes))
    suggested = [""] * len(boxes)
    try:
        for frame, rs in frames.items():
            v, ok, s, n = box_support(boxes, seq, frame, rs, labels, g)
            votes.append(v)
            valid.append(ok)
            semantic.append(s)
            for i in np.flatnonzero(v > winner):
                suggested[i] = n[i]
            winner = np.maximum(winner, v)
    finally:
        seq.zip.close()
    mat = np.array(votes).reshape(-1, len(boxes))
    val = np.array(valid).reshape(-1, len(boxes))
    sem = np.array(semantic).reshape(-1, len(boxes))
    groundboxes = box_array([p["box"] for p in candidates if p["origin"] == "ground"])
    for i, p in enumerate(candidates):
        o = overlaps(boxes[i], groundboxes)
        best = groundboxes[o.argmax()] if o.max(initial=0.0) > 0.2 else boxes[i]
        p["ground_iou"] = float(o.max(initial=0.0))
        p["ground_box"] = best.tolist()
        s = mat[:, i]
        p["ray_best"] = float(s.max(initial=0))
        p["rays"] = int((s > 0.28).sum())
        p["ray_weight"] = float(s[s > 0.20].sum())
        p["offered"] = int(val[:, i].sum())
        p["ray_sem"] = float((s * sem[:, i]).max(initial=0))
        p["ray_name"] = suggested[i]
    return candidates
