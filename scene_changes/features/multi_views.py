"""Pack a denser RGB sequence using the annotated inventory and observed semantic categories."""

import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scene_changes.data import STATIC, Sequence, alignment, clockwise_turns, reference
from scene_changes.features.clouds import split_pairs
from scene_changes.paths import WORK


def pack(pair):
    ref, rev, directory = pair
    directory.mkdir(exist_ok=True, parents=True)
    dest = directory / (rev + ".zip")
    if dest.exists():
        return
    names = set(reference(ref, False).values()) - STATIC - {""}
    with zipfile.ZipFile(WORK / "sam" / (rev + ".zip")) as z:
        names.update(
            row[1] for row in json.loads(z.read("masks.json")) if row[2] > 0.37
        )
    names.update(("personal item", "household object", "decoration", "container"))
    seq = Sequence(rev)
    world = alignment(ref, rev)
    tmp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w") as archive:
        frames = {}
        for i in seq.frames(2, 80):
            pose = world @ seq.pose(i) @ seq.ec
            if np.isfinite(pose).all():
                frames[int(i)] = clockwise_turns(pose)
                archive.writestr(f"{i}.jpg", seq.raw(i, "color.jpg"))
        archive.writestr(
            "input.json", json.dumps({"frames": frames, "prompts": sorted(names)})
        )
    tmp.replace(dest)
    seq.zip.close()
    print(rev, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["train", "validation"], default="validation"
    )
    parser.add_argument("--pair", nargs=2)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    pairs = [args.pair] if args.pair else split_pairs(args.split)
    directory = WORK / ("multi-train" if args.split == "train" else "multi-input")
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(pack, [(r, v, directory) for r, v in pairs]))
