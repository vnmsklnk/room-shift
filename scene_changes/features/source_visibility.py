"""Measure observability of original annotated vertices directly in the later depth sequence."""

import hashlib
import json
from pathlib import Path

import numpy as np

from scene_changes.data import Sequence, alignment, project, transform
from scene_changes.paths import DATA, WORK
from scene_changes.storage import write_json


def coverage(ref, rev):
    g = alignment(ref, rev)  # validates the role before reading reference labels
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out = WORK / "source-observations" / version / (ref + "_" + rev + ".json")
    if out.exists():
        return json.loads(out.read_bytes())
    with (DATA / ref / "labels.instances.annotated.v2.ply").open("rb") as f:
        fields = []
        vertex = False
        for line in f:
            atoms = line.split()
            if atoms[:1] == [b"element"]:
                vertex = atoms[1] == b"vertex"
                if vertex:
                    count = int(atoms[2])
            if vertex and atoms[:1] == [b"property"]:
                fields.append(atoms[-1])
            if atoms == [b"end_header"]:
                break
        xyzid = np.loadtxt(
            f,
            max_rows=count,
            usecols=[fields.index(k) for k in (b"x", b"y", b"z", b"objectId")],
            ndmin=2,
        )
    xyzid = xyzid[xyzid[:, 3] > 0]
    points = transform(xyzid[:, :3], np.linalg.inv(g))
    ids = xyzid[:, 3].astype(int)
    seq = Sequence(rev)
    h, w = seq.depth_shape
    visible = np.zeros(len(ids), bool)
    free, same = np.zeros((2, len(ids)), np.int32)
    try:
        for i in range(seq.count):
            pose = seq.pose(i) @ seq.ed
            if not np.isfinite(pose).all() or abs(np.linalg.det(pose[:3, :3])) <= 1e-8:
                continue
            local = transform(points, np.linalg.inv(pose))
            front = np.flatnonzero(local[:, 2] > 0.001)
            uv = np.rint(project(local[front], seq.kd)).astype(int)
            mask = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            j = front[mask]
            depth = seq.depth(i)[uv[mask, 1], uv[mask, 0]]
            good = (depth > 0) & np.isfinite(depth)
            j = j[good]
            delta = depth[good].astype(float) - local[j, 2]
            visible[j[delta >= -0.05]] = True
            free[j[delta > 0.065]] += 1
            same[j[abs(delta) <= 0.055]] += 1
    finally:
        seq.zip.close()
    fraction = free / np.maximum(1, free + same)
    result = {
        str(k): [
            float(np.mean(visible[ids == k])),
            float(np.mean(fraction[ids == k])),
            float(np.mean((same[ids == k] >= 2) & (fraction[ids == k] < 0.35))),
        ]
        for k in np.unique(ids)
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result, exclusive=True)
    return result
