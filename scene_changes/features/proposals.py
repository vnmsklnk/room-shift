"""Fuse 2-D instance masks and extract unsupported surface components in 3-D."""

import json
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from scene_changes.data import Sequence, project, transform, unproject
from scene_changes.paths import WORK


def bbox(p, trim=0.0, pad=0.0):
    bounds = (
        np.quantile(p, [trim, 1 - trim], axis=0)
        if trim
        else np.array([p.min(0), p.max(0)])
    )
    return (bounds + np.asarray([[-pad], [pad]])).ravel()


def iou(a, b):
    volume = np.prod(np.maximum(0, np.minimum(a[3:], b[3:]) - np.maximum(a[:3], b[:3])))
    return volume / max(1e-12, np.prod(a[3:] - a[:3]) + np.prod(b[3:] - b[:3]) - volume)


def components(points, step):
    if not len(points):
        return []
    ijk = np.floor((points - points.min(0)) / step).astype(int)
    shape = ijk.max(0) + 1
    if np.prod(shape) > 30_000_000:
        return []
    cells = np.zeros(shape, bool)
    cells[tuple(ijk.T)] = True
    ids, _ = ndimage.label(cells, np.ones((3, 3, 3), bool))
    labels = ids[tuple(ijk.T)]
    order = np.argsort(labels)
    return sorted(
        np.split(order, np.where(np.diff(labels[order]))[0] + 1), key=len, reverse=True
    )


def canonical(name):
    synonyms = {
        "couch": "sofa",
        "cushion": "pillow",
        "trash can": "bin",
        "garbage bin": "bin",
        "bookshelf": "shelf",
        "shelving": "shelf",
        "tv": "television",
        "plant pot": "plant",
        "trash bin": "bin",
        "garbage can": "bin",
        "clothing": "clothes",
        "boxes": "box",
        "kitchen cabinet": "cabinet",
        "office chair": "chair",
        "dining chair": "chair",
        "coffee table": "table",
        "dining table": "table",
    }
    return synonyms.get(name, name)


GENERIC = {"household object", "appliance", "container", "furniture", "decoration"}


@dataclass
class Proposal:
    ids: np.ndarray
    box: np.ndarray
    name: str
    confidence: float
    views: int
    labels: set
    hints: int = 0


def mask_observations(rev, alignment, cloud, directory):
    seq = Sequence(rev)
    tree = cKDTree(cloud)
    observations = []
    with zipfile.ZipFile(WORK / directory / f"{rev}.zip") as sam:
        records = defaultdict(list)
        for i, (frame, label, score, shape) in enumerate(
            json.loads(sam.read("masks.json"))
        ):
            records[frame].append((i, label, score, shape))
        for frame, masks in records.items():
            depth = seq.depth(frame)
            v, u = np.where((depth > 0.18) & (depth < 6.5))
            cam = unproject(np.column_stack((u, v)), depth[v, u], seq.kd)
            uv = project(transform(cam, np.linalg.inv(seq.ec) @ seq.ed), seq.kc)
            uv = np.floor((uv + 0.5) / 3).astype(int)
            glob = transform(cam, alignment @ seq.pose(frame) @ seq.ed)
            dist, indices = tree.query(glob, distance_upper_bound=0.055)
            good = np.isfinite(dist)
            for i, label, score, shape in masks:
                mask = np.unpackbits(
                    np.frombuffer(sam.read(str(i)), np.uint8), count=np.prod(shape)
                ).reshape(shape)
                inside = (
                    good
                    & (uv[:, 0] >= 0)
                    & (uv[:, 0] < shape[1])
                    & (uv[:, 1] >= 0)
                    & (uv[:, 1] < shape[0])
                )
                valid = np.flatnonzero(inside)
                # Erosion suppresses depth samples from behind the segmented object.
                inner = cv2.erode(mask, np.ones((3, 3), np.uint8))
                if inner.sum() < 0.4 * mask.sum():
                    inner = mask
                sel = valid[inner[uv[valid, 1], uv[valid, 0]].astype(bool)]
                ids = np.unique(indices[sel])
                if len(ids) < 12:
                    continue
                groups = components(cloud[ids], 0.09)
                if not groups or len(groups[0]) < max(10, 0.33 * len(ids)):
                    continue
                ids = ids[groups[0]]
                observations.append((frame, ids, label, score))
    seq.zip.close()
    return observations


def single_source_masks(rev, a, cloud, directory):
    tracks = []
    cells = np.floor((cloud - cloud.min(0)) / 0.060).astype(np.int64)
    size = cells.max(0) + 1
    key = (cells[:, 0] * size[1] + cells[:, 1]) * size[2] + cells[:, 2]
    for frame, ids, label, score in sorted(
        mask_observations(rev, a, cloud, directory), key=lambda x: -len(x[1])
    ):
        points = cloud[ids]
        box = bbox(points, 0.01, 0.025)
        surface = set(key[ids])
        best, best_score = None, 0.0
        for tr in tracks:
            overlap = iou(box, tr["box"])
            if overlap <= 0:
                continue
            same = canonical(label) in tr["labels"]
            common = len(tr["surface"].intersection(surface))
            fraction = common / min(len(surface), len(tr["surface"]))
            # Surface overlap links partial views. Box overlap links opposed views.
            similarity = max(
                overlap / (0.30 if same else 0.54),
                fraction / (0.47 if same else 0.72) if same or overlap > 0.055 else 0.0,
            )
            if similarity > max(1.0, best_score):
                best, best_score = tr, similarity
        if best is None:
            tracks.append(
                {
                    "set": set(ids),
                    "surface": surface,
                    "box": box,
                    "labels": {canonical(label)},
                    "votes": Counter({label: score}),
                    "frames": {frame},
                    "conf": score,
                }
            )
        else:
            best["surface"].update(surface)
            best["set"].update(ids)
            best["box"] = np.r_[
                np.minimum(best["box"][:3], box[:3]),
                np.maximum(best["box"][3:], box[3:]),
            ]
            best["votes"][label] += score
            best["labels"].add(canonical(label))
            best["frames"].add(frame)
            best["conf"] = max(score, best["conf"])
    proposals = []
    for tr in tracks:
        ids = np.array(sorted(tr["set"]), int)
        label = max(tr["votes"], key=lambda k: (k not in GENERIC, tr["votes"][k]))
        proposals.append(
            Proposal(
                ids,
                bbox(cloud[ids], 0.009, 0.022),
                label,
                tr["conf"],
                len(tr["frames"]),
                tr["labels"],
            )
        )
    return proposals


def residual_proposals(p, novel, free):
    found = []
    # Free-space cores can split an object away from adjacent newly seen walls.
    for keep, step in ((novel & free, 0.058), (novel, 0.075)):
        ids = np.flatnonzero(keep)
        for group in components(p[ids], step):
            if len(group) < 32:
                break
            idx = ids[group]
            b = bbox(p[idx], 0.012, 0.03)
            size = np.sort(b[3:] - b[:3])
            if size[1] < 0.075 or size[2] > 2.5 or size.prod() > 4.5:
                continue
            if np.mean(free[idx]) < 0.18 or (size[0] < 0.09 and size[2] > 1.0):
                continue
            if not any(iou(b, item.box) > 0.56 for item in found):
                found.append(Proposal(idx, b, "", 0.0, 0, set()))
    return found


def fuse_masks(rev, a, cloud):
    named = single_source_masks(rev, a, cloud, "sam")
    regions = single_source_masks(rev, a, cloud, "sam-focus")
    extra = []
    for item in regions:
        if item.views < 2 or len(item.ids) < 40:
            continue
        if any(iou(item.box, other.box) > 0.38 for other in named):
            continue
        item.name = "household object"
        item.labels = set()
        extra.append(item)
    items = named + extra
    for hint in single_source_masks(rev, a, cloud, "sam-hints-complete"):
        overlap, other = max(
            ((iou(hint.box, t.box), t) for t in items),
            key=lambda row: row[0],
            default=(0.0, None),
        )
        if overlap > 0.26:
            other.hints += hint.views
            if other.name in GENERIC or not other.name:
                other.name = hint.name
                other.labels.add(canonical(hint.name))
        else:
            hint.hints = hint.views
            items.append(hint)
    return items
