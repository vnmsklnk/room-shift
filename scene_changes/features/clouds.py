"""Generate independent per-scan RGB-D features and optional SAM3 input archives."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import (
    Sequence,
    pairs,
    project,
    transform,
    unproject,
    write_sam_input,
)
from scene_changes.paths import WORK

VOXEL = 0.025


def grid(points, step):
    return np.floor(points / step).astype(np.int32)


def voxelize(points, values, step):
    ijk = grid(points, step)
    low = ijk.min(axis=0)
    size = ijk.max(axis=0) - low + 1
    key = (
        ((ijk[:, 0].astype(np.int64) - low[0]) * size[1] + ijk[:, 1] - low[1]) * size[2]
        + ijk[:, 2]
        - low[2]
    )
    _, first, groups, counts = np.unique(
        key, return_index=True, return_inverse=True, return_counts=True
    )
    data = np.column_stack((points, values))
    means = np.column_stack([np.bincount(groups, weights=v) / counts for v in data.T])
    return means[:, :3].astype(np.float32), means[:, 3:].astype(np.float32), counts


def extract(scan):
    cache = WORK / "dense-clouds" / f"{scan}.npz"
    if cache.exists():
        return
    cv2.setNumThreads(1)
    sift = cv2.SIFT_create(nfeatures=650, contrastThreshold=0.018)
    seq = Sequence(scan)
    xyz, bgr, features, positions = [], [], [], []
    feature_frames = set(seq.frames(4, 110))
    frames = np.union1d(seq.frames(2, 270), list(feature_frames))
    for frame in frames:
        depth = seq.depth(frame)
        pose = seq.pose(frame) @ seq.ed
        if not np.isfinite(pose).all():
            continue
        rgb = seq.color(frame)
        # Discard mixed depths along silhouette edges before point fusion.
        clean = (depth > 0.18) & (depth < 6.5)
        near = cv2.erode(
            np.where(clean, depth, 100.0).astype("f"), np.ones((3, 3), np.uint8)
        )
        clean &= depth - near < 0.035 + 0.015 * depth
        v, u = np.where(clean)
        local = unproject(np.column_stack((u, v)), depth[v, u], seq.kd)
        color_xyz = transform(local, np.linalg.inv(seq.ec) @ seq.ed)
        uv = project(color_xyz, seq.kc)
        pix = np.rint(uv).astype(int)
        h, w = rgb.shape[:2]
        ok = (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
        glob = transform(local[ok], pose)
        pix = pix[ok]
        xyz.append(glob[::3].astype("f"))
        bgr.append(rgb[pix[::3, 1], pix[::3, 0]])
        # Retain depth-supported local descriptors at the original RGB resolution.
        if frame not in feature_frames:
            continue
        kp, des = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), None)
        if kp and len(glob):
            dist, idx = cKDTree(uv[ok]).query(
                [k.pt for k in kp], distance_upper_bound=5
            )
            good = np.isfinite(dist)
            features.append(des[good].astype(np.uint8))
            positions.append(glob[idx[good]].astype("f"))
    seq.zip.close()
    p, c, counts = voxelize(np.concatenate(xyz), np.concatenate(bgr), VOXEL)
    supported = counts >= 2
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.npz")
    np.savez(
        tmp,
        p=p[supported],
        c=c[supported].round().astype("B"),
        k=np.concatenate(positions),
        d=np.concatenate(features),
    )
    os.replace(tmp, cache)
    print(scan, flush=True)


def split_pairs(split):
    result = pairs(split)
    if split == "train":
        seen = set()
        result = [(r, v) for r, v in result if r not in seen and not seen.add(r)][:8]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["clouds", "sam-input"])
    parser.add_argument(
        "--split", choices=["train", "validation"], default="validation"
    )
    parser.add_argument("--pair", nargs=2)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    chosen = [args.pair] if args.pair else split_pairs(args.split)
    if args.mode == "clouds":
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(extract, sorted({s for pair in chosen for s in pair})))
    else:
        directory = WORK / ("sam-input" if args.split == "validation" else "sam-train")
        directory.mkdir(parents=True, exist_ok=True)
        for ref, rev in chosen:
            write_sam_input(ref, rev, directory / f"{rev}.zip")


if __name__ == "__main__":
    main()
