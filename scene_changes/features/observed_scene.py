"""Measure multi-view visibility, cleared volume and instance support from allowed RGB-D inputs."""

import hashlib
import json
import tempfile
from pathlib import Path

import cv2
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
from scene_changes.features.appearance import bounded, same_class
from scene_changes.features.proposals import (
    GENERIC,
    Proposal,
    bbox,
    components,
    single_source_masks,
)
from scene_changes.geometry import correspondences, scene_adjust
from scene_changes.paths import ROOT, WORK
from scene_changes.storage import file_hash


def ray_evidence(scan, points, to_scene):
    """Three per-point votes: observed in any frame, clear, supported by a surface."""
    seq = Sequence(scan)
    free = np.zeros(len(points), np.int32)
    same = np.zeros_like(free)
    observed = np.zeros(len(points), bool)
    try:
        for index in seq.frames(1, 140):
            pose = to_scene @ seq.pose(index) @ seq.ed
            if not np.isfinite(pose).all():
                continue
            local = transform(points, np.linalg.inv(pose))
            front = np.flatnonzero((local[:, 2] > 0.14) & (local[:, 2] < 7.0))
            uv = np.rint(project(local[front], seq.kd)).astype(int)
            h, w = seq.depth_shape
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            j = front[ok]
            depth = seq.depth(index)[uv[ok, 1], uv[ok, 0]]
            good = depth > 0.10
            j = j[good]
            delta = depth[good] - local[j, 2]
            observed[j[delta >= -0.055]] = True
            same[j[abs(delta) <= 0.055]] += 1
            free[j[delta > 0.065]] += 1
    finally:
        seq.zip.close()
    # A rare ray grazing a boundary should not outweigh consistent surface observations.
    total = np.maximum(1, free + same)
    return np.column_stack((observed, free / total, same / total)).astype("f")


def overlaps(box, boxes):
    overlap = np.prod(
        np.maximum(
            0, np.minimum(box[3:], boxes[:, 3:]) - np.maximum(box[:3], boxes[:, :3])
        ),
        axis=1,
    )
    sizes = np.prod(box[3:] - box[:3]) + np.prod(boxes[:, 3:] - boxes[:, :3], axis=1)
    return overlap / np.maximum(sizes - overlap, 1e-10)


def cluster_proposals(points, ray, nearest):
    # Newly occupied surfaces are in front of reference depth; previously occluded
    # background tends to be behind it. Cluster connected points in metric space.
    changed = (ray[:, 1] > 0.52) & (nearest > 0.042)
    found = []
    for step in (0.053, 0.087, 0.13):
        idx = np.flatnonzero(changed)
        for group in components(points[idx], step):
            if len(group) < 20:
                break
            j = idx[group]
            b = bbox(points[j], 0.009, 0.022)
            size = np.sort(b[3:] - b[:3])
            if size[1] < 0.058 or size[-1] > 3.5 or size[0] < 0.055 and size[1] > 0.65:
                continue
            found.append(Proposal(j, b, "", 0.0, 0, set()))
    return found


def prepare_evidence(ref, rev, mask_sources):
    cv2.setNumThreads(1)
    g = alignment(ref, rev)
    names, mesh, ids = reference(ref)
    with (
        np.load(WORK / "dense-clouds" / (ref + ".npz")) as a,
        np.load(WORK / "dense-clouds" / (rev + ".npz")) as b,
    ):
        rp, rc = a["p"], a["c"].astype(float)
        vk = transform(b["k"], g)
        ri, vi, _ = correspondences(a["d"], b["d"])
        adjustment = scene_adjust(a["k"][ri], vk[vi])
        world = adjustment @ g
        vp, vc = transform(b["p"], world), b["c"].astype(float)
    ref_boxes = {
        k: bbox(mesh[ids == k], pad=0.005) for k in names if np.sum(ids == k) >= 4
    }
    keys = list(ref_boxes)
    boxes = np.stack(list(ref_boxes.values()))
    mt, vt, rt = cKDTree(mesh), cKDTree(vp), cKDTree(rp)
    samples = [bounded(np.flatnonzero(ids == k), 650) for k in keys]
    edges = np.cumsum([0] + [len(s) for s in samples])
    source = mesh[np.concatenate(samples)]
    before = ray_evidence(rev, source, world)
    after = ray_evidence(ref, vp, np.eye(4))
    old_distance, old_idx = rt.query(vp)
    mesh_dist, mesh_idx = mt.query(vp)
    owner = ids[mesh_idx]
    d, earlier = rt.query(source)
    dn, later = vt.query(source)
    color_distance = np.max(abs(vc[later] - rc[earlier]), axis=1)
    masks = []
    for directory in mask_sources:
        masks.extend(single_source_masks(rev, world, vp, directory))
    named = [
        p for p in masks if p.name and p.name not in GENERIC and p.name not in STATIC
    ]
    tags = np.stack([p.box for p in named]) if named else np.empty((0, 6))
    objects = {}
    for ix, k in enumerate(keys):
        sl = slice(edges[ix], edges[ix + 1])
        seen, free, surface = before[sl].mean(axis=0)
        overlap = overlaps(boxes[ix], tags)
        agreeing = [
            i
            for i in np.flatnonzero(overlap > 0.05)
            if same_class(names[k], named[i].labels)
        ]
        objects[k] = dict(
            name=names[k],
            box=boxes[ix].tolist(),
            vis=float(seen),
            free=float(free),
            surface=float(surface),
            near=float(np.mean(dn[sl] < 0.063)),
            photo=float(
                np.mean((dn[sl] < 0.065) & (d[sl] < 0.075) & (color_distance[sl] < 50))
            ),
            mask=max((float(overlap[i]) for i in agreeing), default=0.0),
        )
    masks.extend(cluster_proposals(vp, after, old_distance))
    rows = []
    for p in masks:
        b = p.box
        j = p.ids
        size = np.sort(b[3:] - b[:3])
        if len(j) < 20 or size[-1] > 3.7 or size[1] < 0.052:
            continue
        overlap = overlaps(b, boxes)
        similar = [
            ix for ix in range(len(keys)) if same_class(names[keys[ix]], p.labels)
        ]
        labelled = mesh_dist[j] < 0.065
        owners, counts = np.unique(owner[j][labelled], return_counts=True)
        owners = {
            int(k): int(n) / len(j) for k, n in zip(owners, counts) if k in ref_boxes
        }
        agree = max((owners.get(keys[i], 0.0) for i in similar), default=0.0)
        best = int(np.argmax(overlap))
        seen, free, surface = after[j].mean(0)
        rows.append(
            dict(
                box=b.tolist(),
                name=p.name,
                views=p.views,
                conf=float(p.confidence),
                n=len(j),
                vis=float(seen),
                free=float(free),
                surface=float(surface),
                new=float(np.mean(old_distance[j] > 0.07)),
                no_label=float(np.mean((mesh_dist[j] > 0.07) | (owner[j] == 0))),
                owner=max(owners.values(), default=0.0),
                agree=agree,
                over=float(overlap[best]),
                old=keys[best],
                sem=max((float(overlap[i]) for i in similar), default=0.0),
                src=bool(p.name or p.views),
            )
        )
    return dict(objects=objects, proposals=rows, adjust=adjustment.tolist())


def evidence(ref, rev, mask_sources):
    # Only allowed sensor-derived data enter this cache. Raw input collections are immutable.
    h = hashlib.sha256()
    for name in (
        "scene_changes/features/observed_scene.py",
        "scene_changes/features/proposals.py",
        "scene_changes/data.py",
        "scene_changes/geometry.py",
        "scene_changes/features/appearance.py",
    ):
        h.update((ROOT / name).read_bytes())
    for scan in (ref, rev):
        with (WORK / "dense-clouds" / (scan + ".npz")).open("rb") as f:
            h.update(file_hash(f).digest())
    for directory in mask_sources:
        path = WORK / directory / (rev + ".zip")
        h.update(directory.encode())
        h.update(path.read_bytes())
    dest = WORK / "observed-evidence" / h.hexdigest()[:16] / (ref + "_" + rev + ".json")
    if dest.exists():
        return json.loads(dest.read_bytes())
    result = prepare_evidence(ref, rev, mask_sources)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as t:
        json.dump(result, t, allow_nan=False)
    Path(t.name).replace(dest)
    return json.loads(dest.read_bytes())
