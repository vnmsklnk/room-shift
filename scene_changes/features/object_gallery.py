"""Make camera-calibrated object crops for instance-level frozen appearance matching."""

import json
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import (
    Sequence,
    alignment,
    clockwise_turns,
    project,
    reference,
    transform,
    unproject,
)
from scene_changes.features.observed_scene import overlaps
from scene_changes.paths import WORK


def box_list(objects, candidates, poses):
    boxes = []
    names = []

    def add(b, name):
        b = np.asarray(b)
        old = np.array(boxes).reshape(-1, 6)
        if len(old) and overlaps(b, old).max() > 0.65:
            return
        boxes.append(b)
        names.append(name)

    for p in objects:
        name = p["semantic"]
        add(p["original"], name)
        for e in p["nominations"]:
            if e.get("type") == "moved":
                add(e["bbox"], name)
        for fit in poses.get(str(p["oid"]), {}).get("verified", [])[:2]:
            add(fit["box"], name)
        for e in p["alternative"][:1]:
            if e:
                add(e["box"], name)

    def priority(p):
        return (
            p["origin"] == "ground",
            p["prior"]
            + 0.2 * p["ray_best"]
            + 0.15 * p["explicit"]
            + 0.12 * min(1, p["views"] / 4)
            + 0.09 * p["seen"],
        )

    for p in sorted(candidates, key=priority, reverse=True):
        if len(boxes) >= 260:
            break
        add(p["box"], p["name"])
    return np.array(boxes), names


def view_order(seq, world, boxes):
    h, w = seq.rgb_shape
    dheight, dwidth = seq.depth_shape
    unit = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T
    cloud = boxes[:, None, :3] + unit[None, :, :] * (
        boxes[:, None, 3:] - boxes[:, None, :3]
    )
    center = (boxes[:, 3:] + boxes[:, :3]) / 2
    frames = []
    scores = []
    rects = []
    directions = []
    poses = []
    for i in seq.frames(2, 85):
        pose = world @ seq.pose(i)
        if not np.isfinite(pose).all():
            continue
        cam = pose @ seq.ec
        local = transform(cloud, np.linalg.inv(cam))
        uv = project(local.reshape(-1, 3), seq.kc).reshape(-1, 8, 2)
        low, high = uv.min(1), uv.max(1)
        lo = np.maximum(0, low)
        hi = np.minimum(high, [w - 1, h - 1])
        sz = np.maximum(0, hi - lo)
        area = sz.prod(1)
        fraction = area / np.maximum((high - low).prod(1), 0.01)
        depth = seq.depth(i)
        lc = transform(cloud, np.linalg.inv(pose @ seq.ed))
        xy = project(lc.reshape(-1, 3), seq.kd).reshape(-1, 8, 2)
        mn, mx = xy.min(1), xy.max(1)
        grid = (
            np.array(np.meshgrid([0.22, 0.50, 0.78], [0.22, 0.50, 0.78]))
            .reshape(2, -1)
            .T
        )
        pixels = np.rint(mn[:, None] + grid[None, :, :] * (mx - mn)[:, None]).astype(
            int
        )
        valid = (
            (pixels[:, :, 0] >= 0)
            & (pixels[:, :, 0] < dwidth)
            & (pixels[:, :, 1] >= 0)
            & (pixels[:, :, 1] < dheight)
        )
        z = depth[
            pixels[:, :, 1].clip(0, dheight - 1), pixels[:, :, 0].clip(0, dwidth - 1)
        ]
        present = (
            valid
            & (z >= lc[:, :, 2].min(1)[:, None] - 0.09)
            & (z <= lc[:, :, 2].max(1)[:, None] + 0.10)
        )
        score = (
            np.minimum(1, np.sqrt(area) / 170)
            * fraction
            * (0.12 + 0.88 * present.mean(1))
        )
        score[
            (local[:, :, 2].min(1) < 0.10) | (sz.min(1) < 7) | (present.sum(1) < 1)
        ] = 0
        delta = cam[:3, 3] - center
        directions.append(
            delta / np.maximum(0.001, np.linalg.norm(delta, axis=1, keepdims=True))
        )
        scores.append(score)
        rects.append(np.c_[lo, hi])
        frames.append(int(i))
        poses.append(pose)
    if not scores:
        return {}, {}
    scores = np.array(scores)
    directions = np.array(directions)
    ids = np.arange(len(boxes))
    order = scores.copy()
    byframe = defaultdict(list)
    qualities = {}
    for view in range(3):
        best = order.argmax(0)
        qual = scores[best, ids]
        sel = order[best, ids] > 0.011
        for k in ids[sel]:
            j = best[k]
            byframe[j].append((int(k), view, rects[j][k]))
            qualities[f"{k}-{view}"] = float(qual[k])
        angle = 1 - (directions * directions[best, ids][None]).sum(2)
        order *= 0.18 + 0.82 * np.minimum(1, angle / 0.32)
        order[best, ids] = 0
    return {frames[j]: (poses[j], values) for j, values in byframe.items()}, qualities


def write_gallery(scan, world, boxes, names, keys, target, known=None):
    seq = Sequence(scan)
    byframe, qualities = view_order(seq, world, boxes)
    target.parent.mkdir(exist_ok=True, parents=True)
    if known is not None:
        mesh, ids = known
        tree = cKDTree(mesh)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with zipfile.ZipFile(temporary, "w") as archive:
            for i, (pose, rows) in byframe.items():
                bgr = seq.color(i)
                depth = seq.depth(i)
                yy, xx = np.where((depth > 0.14) & (depth < 7))
                p = unproject(np.column_stack((xx, yy)), depth[yy, xx], seq.kd)
                uv = project(transform(p, np.linalg.inv(seq.ec) @ seq.ed), seq.kc)
                world_points = transform(p, pose @ seq.ed)
                turns = clockwise_turns(pose @ seq.ec)
                height, width = seq.rgb_shape
                if known is not None:
                    dist, j = tree.query(world_points)
                    owner = np.where(dist < 0.065, ids[j], -1)
                for k, idx, rect in rows:
                    b = boxes[k]
                    mid = (rect[2:] + rect[:2]) / 2
                    span = np.maximum(26, rect[2:] - rect[:2])
                    lo = np.maximum(0, np.floor(mid - span * 0.60)).astype(int)
                    hi = np.minimum([width, height], np.ceil(mid + span * 0.60)).astype(
                        int
                    )
                    crop = bgr[lo[1] : hi[1], lo[0] : hi[0]]
                    mask = np.zeros((180, 320), np.uint8)
                    include = (
                        np.all(
                            (world_points >= b[:3] - 0.016)
                            & (world_points <= b[3:] + 0.016),
                            axis=1,
                        )
                        if known is None
                        else owner == keys[k]
                    )
                    pix = np.floor((uv[include] + 0.5) / 3).astype(int)
                    ok = np.all((pix >= 0) & (pix < [320, 180]), axis=1)
                    pix = pix[ok]
                    mask[pix[:, 1], pix[:, 0]] = 1
                    mask = cv2.dilate(mask, np.ones((4, 4), np.uint8))
                    bounds = np.maximum(0, (lo // 3))
                    end = np.minimum(
                        [320, 180], np.maximum(bounds + 1, np.ceil(hi / 3).astype(int))
                    )
                    mask = mask[bounds[1] : end[1], bounds[0] : end[0]]
                    if not crop.size or not mask.size:
                        continue
                    rgb = cv2.resize(crop, (196, 196), interpolation=cv2.INTER_AREA)
                    m = cv2.resize(mask.astype("f"), (196, 196))[:, :, None]
                    alpha = 0.38 + 0.62 * m if m.mean() > 0.045 else 1.0
                    rgb = np.rot90(
                        np.clip(rgb * alpha + 112 * (1 - alpha), 0, 255).astype(
                            np.uint8
                        ),
                        -turns,
                    )
                    _, jpg = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 91])
                    archive.writestr(f"{k}-{idx}.jpg", jpg.tobytes())
            archive.writestr(
                "inventory.json",
                json.dumps(
                    dict(
                        boxes=boxes.tolist(), names=names, keys=keys, quality=qualities
                    )
                ),
            )
        temporary.replace(target)
    finally:
        seq.zip.close()


def prepare(ref, rev, scene, candidates, poses):
    cv2.setNumThreads(1)
    g = alignment(ref, rev)
    out = WORK / "gallery-input"
    rp = out / (ref + ".zip")
    vp = out / (rev + ".zip")
    if not rp.exists():
        names, mesh, ids = reference(ref)
        keys = sorted(names)
        boxes = np.array(
            [np.r_[mesh[ids == k].min(0), mesh[ids == k].max(0)] for k in keys]
        )
        write_gallery(
            ref, np.eye(4), boxes, [names[k] for k in keys], keys, rp, (mesh, ids)
        )
    if not vp.exists():
        boxes, names = box_list(scene["objects"], candidates, poses)
        write_gallery(rev, g, boxes, names, list(range(len(boxes))), vp)
