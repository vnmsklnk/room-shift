"""Select sharp, complementary RGB-D views and point prompts on unexplained surfaces."""

import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor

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
from scene_changes.features.clouds import split_pairs
from scene_changes.paths import WORK


def pack_pair(pair):
    ref, rev, directory = pair
    cv2.setNumThreads(1)
    directory.mkdir(exist_ok=True, parents=True)
    file = directory / f"{rev}.zip"
    if file.exists():
        return
    _, mesh, _ = reference(ref)
    mt = cKDTree(mesh)
    seq = Sequence(rev)
    a = alignment(ref, rev)
    ids, centers, axes, sharpness = [], [], [], []
    for i in seq.frames(2, 170):
        pose = a @ seq.pose(i) @ seq.ec
        if not np.isfinite(pose).all():
            continue
        rgb = seq.color(i)
        gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), (256, 144))
        sharpness.append(cv2.Laplacian(gray, cv2.CV_32F).var())
        ids.append(i)
        centers.append(pose[:3, 3])
        axes.append(pose[:3, 2])
    centers, axes = np.array(centers), np.array(axes)
    sharpness = np.clip(
        np.sqrt(np.array(sharpness) / max(1, np.median(sharpness))), 0.48, 1.35
    )
    near = np.full(len(ids), np.inf)
    selected = []
    k = int(sharpness.argmax())
    while len(selected) < min(len(ids), 76):
        selected.append(k)
        metric = np.linalg.norm(centers - centers[k], axis=1) + 0.72 * np.linalg.norm(
            axes - axes[k], axis=1
        )
        near = np.minimum(near, metric)
        k = int(np.argmax(near * sharpness))
        if near[k] < 0.105:
            break
    frames = {}
    with zipfile.ZipFile(file, "w") as archive:
        for index in sorted(selected):
            i = int(ids[index])
            pose = a @ seq.pose(i)
            turns = clockwise_turns(pose @ seq.ec)
            depth = seq.depth(i)[::2, ::2]
            y, x = np.where((depth > 0.18) & (depth < 6.5))
            cam = unproject(np.column_stack((2 * x, 2 * y)), depth[y, x], seq.kd)
            uv = project(transform(cam, np.linalg.inv(seq.ec) @ seq.ed), seq.kc)
            d, _ = mt.query(transform(cam, pose @ seq.ed), distance_upper_bound=0.11)
            uv = (uv + 0.5) / np.array(seq.rgb_shape[::-1])
            uv = uv[(d > 0.065) & np.all((uv > 0.01) & (uv < 0.99), axis=1)]
            seeds = []
            bins = np.floor(uv * [12, 7]).astype(int)
            for cell in np.unique(bins, axis=0):
                subset = uv[(bins == cell).all(1)]
                if len(subset) >= 6:
                    mid = np.median(subset, axis=0)
                    seeds.append(
                        subset[np.linalg.norm(subset - mid, axis=1).argmin()].tolist()
                    )
            rgb = cv2.resize(seq.color(i), (640, 360), interpolation=cv2.INTER_AREA)
            _, jpg = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 82])
            archive.writestr(f"{i}.jpg", jpg.tobytes())
            frames[str(i)] = {"turns": turns, "seeds": seeds}
        archive.writestr(
            "input.json", json.dumps({"frames": frames}, separators=(",", ":"))
        )
    seq.zip.close()
    print(rev, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["validation", "train"], default="validation"
    )
    parser.add_argument("--pair", nargs=2)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    pairs = [args.pair] if args.pair else split_pairs(args.split)
    directory = WORK / ("focus-train" if args.split == "train" else "focus-input")
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(pack_pair, [(r, v, directory) for r, v in pairs]))


if __name__ == "__main__":
    main()
