"""Pack permitted RGB for DINOv2 and lift its patch descriptors using measured depth."""

import argparse
import json
import os
import zipfile

import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import (
    Sequence,
    clockwise_turns,
    project,
    sam_frames,
    transform,
    unproject,
)
from scene_changes.features.clouds import split_pairs, voxelize
from scene_changes.paths import WORK


def pack(scan, directory):
    seq = Sequence(scan)
    turns = {}
    with zipfile.ZipFile(directory / f"{scan}.zip", "w") as out:
        for i in sam_frames(seq):
            pose = seq.pose(i) @ seq.ec
            if np.isfinite(pose).all():
                turns[int(i)] = clockwise_turns(pose)
                out.writestr(f"{i}.jpg", seq.raw(i, "color.jpg"))
        out.writestr("input.json", json.dumps({"frames": turns}))
    seq.zip.close()


def lift(scan):
    cache = WORK / "tokens3d" / f"{scan}.npz"
    if cache.exists():
        return
    seq = Sequence(scan)
    xyz, desc = [], []
    with np.load(WORK / "tokens2d" / f"{scan}.npz") as data:
        for frame in data.files:
            q = data[frame]
            h, w = q.shape[:2]
            H, W = seq.rgb_shape
            v, u = np.where(np.ones((h, w), bool))
            center = np.column_stack(((u + 0.5) * W / w - 0.5, (v + 0.5) * H / h - 0.5))
            depth = seq.depth(int(frame))
            y, x = np.where((depth > 0.18) & (depth < 6.5))
            if not len(x):
                continue
            dxyz = unproject(np.column_stack((x, y)), depth[y, x], seq.kd)
            uv = project(transform(dxyz, np.linalg.inv(seq.ec) @ seq.ed), seq.kc)
            delta, idx = cKDTree(uv).query(center, distance_upper_bound=W / w * 0.55)
            good = np.isfinite(delta)
            glob = transform(dxyz[idx[good]], seq.pose(int(frame)) @ seq.ed)
            xyz.append(glob)
            desc.append(q[v[good], u[good]])
    seq.zip.close()
    p, values, _ = voxelize(np.concatenate(xyz), np.concatenate(desc), 0.045)
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(f".{os.getpid()}.npz")
    np.savez(temp, p=p, features=np.rint(values * 300).clip(-127, 127).astype(np.int8))
    os.replace(temp, cache)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pack", "lift"])
    parser.add_argument(
        "--split", choices=["train", "validation"], default="validation"
    )
    parser.add_argument("--pair", nargs=2)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    chosen = [args.pair] if args.pair else split_pairs(args.split)
    scans = sorted({s for pair in chosen for s in pair})
    directory = WORK / ("feature-train" if args.split == "train" else "feature-input")
    directory.mkdir(parents=True, exist_ok=True)
    if args.mode == "pack":
        for scan in scans:
            pack(scan, directory)
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.jobs) as pool:
            list(
                pool.map(
                    lift,
                    [s for s in scans if (WORK / "tokens2d" / f"{s}.npz").exists()],
                )
            )


if __name__ == "__main__":
    main()
