"""Pack overlapping camera pairs for dense optical flow and lift correspondences to 3D."""

import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import Sequence, alignment, project, transform, unproject
from scene_changes.features.clouds import split_pairs
from scene_changes.paths import WORK

WIDTH, HEIGHT = 448, 256


def intrinsics(seq):
    height, width = seq.rgb_shape
    scale = np.diag([WIDTH / width, HEIGHT / height, 1.0])
    return scale @ seq.kc


def camera_pairs(before, after, world):
    def cameras(seq, base):
        frames = seq.frames(2, 170)
        poses = np.array([base @ seq.pose(i) @ seq.ec for i in frames])
        keep = np.isfinite(poses).all(axis=(1, 2))
        return frames[keep], poses[keep]

    left, a = cameras(before, np.eye(4))
    right, b = cameras(after, world)
    if not len(left) or not len(right):
        return []
    delta = np.linalg.norm(a[:, None, :3, 3] - b[None, :, :3, 3], axis=2)
    look = np.maximum(0.0, 1 - a[:, :3, 2] @ b[:, :3, 2].T)
    cost = delta + 1.8 * np.sqrt(look)
    best = cost.argmin(0)
    quality = np.exp(-cost[best, np.arange(len(b))])
    remain = np.ones(len(b), bool)
    distance = np.ones(len(b))
    result = []
    for _ in range(min(48, len(b))):
        j = int(np.argmax(np.where(remain, (0.12 + distance) * quality, -1.0)))
        if not remain[j]:
            break
        i = best[j]
        if cost[i, j] < 1.9 and look[i, j] < 0.45:
            result.append((int(left[i]), int(right[j])))
        remain[j] = False
        separation = np.linalg.norm(b[:, :3, 3] - b[j, :3, 3], axis=1) + np.linalg.norm(
            b[:, :3, 2] - b[j, :3, 2], axis=1
        )
        distance = np.minimum(distance, separation)
    return result


def homography(before, after, world, i, j):
    a = before.pose(i) @ before.ec
    b = world @ after.pose(j) @ after.ec
    return (
        intrinsics(after) @ b[:3, :3].T @ a[:3, :3] @ np.linalg.inv(intrinsics(before))
    )


def pack_pair(pair):
    ref, rev, directory = pair
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / f"{rev}.zip"
    if file.exists():
        return
    cv2.setNumThreads(1)
    a, b = Sequence(ref), Sequence(rev)
    world = alignment(ref, rev)
    frames = camera_pairs(a, b, world)
    tmp = file.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w") as archive:
        for i, j in frames:
            first = cv2.resize(
                a.color(i), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
            )
            warped = cv2.warpPerspective(
                first,
                homography(a, b, world, i, j),
                (WIDTH, HEIGHT),
                borderValue=(80, 80, 80),
            )
            second = cv2.resize(
                b.color(j), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
            )
            for key, im in (("a", warped), ("b", second)):
                _, jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 93])
                archive.writestr(f"{j}-{key}.jpg", jpg.tobytes())
        archive.writestr("frames.json", json.dumps(frames))
    a.zip.close()
    b.zip.close()
    tmp.replace(file)
    print(rev, flush=True)


def depth_points(seq, frame):
    depth = seq.depth(frame)
    y, x = np.where((depth > 0.18) & (depth < 6.5))
    p = unproject(np.column_stack((x, y)), depth[y, x], seq.kd)
    color = transform(p, np.linalg.inv(seq.ec) @ seq.ed)
    return transform(p, seq.pose(frame) @ seq.ed), project(color, intrinsics(seq))


def lift(ref, rev, world, adjust, mesh, oids):
    a, b = Sequence(ref), Sequence(rev)
    mt = cKDTree(mesh)
    samples = []
    with np.load(WORK / "raft" / f"{rev}.npz") as flow:
        for pair in flow.files:
            i, j = map(int, pair.split("_"))
            values = flow[pair]
            y, x = np.where(values[:, :, 2] < 2.7 * 8)
            start = np.column_stack((4 * x + 2, 4 * y + 2)).astype(float)
            end = start + values[y, x, :2] / 8.0
            before_uv = (
                cv2.perspectiveTransform(
                    start[None], np.linalg.inv(homography(a, b, world, i, j))
                )[0]
                if len(start)
                else start
            )
            p, pu = depth_points(a, i)
            q, qu = depth_points(b, j)
            if not len(p) or not len(q) or not len(start):
                continue
            d1, pi = cKDTree(pu).query(before_uv, distance_upper_bound=1.6)
            d2, qi = cKDTree(qu).query(end, distance_upper_bound=1.6)
            ok = np.isfinite(d1) & np.isfinite(d2)
            p, q = p[pi[ok]], transform(q[qi[ok]], adjust @ world)
            if not len(p):
                continue
            dist, idx = mt.query(p)
            owner = np.where(dist < 0.058, oids[idx], -1)
            # Compensate residual pose drift using the near-stationary majority of the view.
            delta = q - p
            close = np.linalg.norm(delta, axis=1) < 0.10
            if close.sum() >= 45:
                drift = np.median(delta[close], axis=0)
                q = q - drift
            samples.append((owner, p, q, np.full(len(p), j)))
    a.zip.close()
    b.zip.close()
    if not samples:
        return {}
    ids, p, q, frames = (np.concatenate(values) for values in zip(*samples))
    return {
        oid: (p[ids == oid], q[ids == oid], frames[ids == oid])
        for oid in np.unique(ids)
        if oid >= 0
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["train", "validation"], default="validation"
    )
    parser.add_argument("--pair", nargs=2)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    pairs = [args.pair] if args.pair else split_pairs(args.split)
    directory = WORK / ("flow-train" if args.split == "train" else "flow-input")
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(pack_pair, [(r, v, directory) for r, v in pairs]))
