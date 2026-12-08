"""Build the RGB-D measurements locally for a directed pair or the validation split."""

import argparse
import fcntl
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

from scene_changes.data import alignment, pairs
from scene_changes.features.cache import path_for
from scene_changes.features.export_reference import export
from scene_changes.paths import ROOT, WORK
from scene_changes.storage import sha

MODELS = {
    "sam3.pt": (
        "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e",
        None,
    ),
    "dino-base.safetensors": (
        "c24ecfb4a1d8ca79193f6b9efcffc461872a09ddac43a0931357e4802931a006",
        "https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m/resolve/3b06466a5548c52b8b98822e1390987695fcbf82/model.safetensors",
    ),
    "raft-large.pth": (
        "ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322",
        "https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth",
    ),
    "spaceformer/spaceformer.ckpt": (
        "ac20817f6bab055483d2374c146c31050ae147c452f74123e43ef29f5ff9eed5",
        "https://huggingface.co/chrischoy/SpaCeFormer/resolve/a8e81555ca9c668a5e2134da520eb76176d4d4d9/spaceformer_512_siglip2_ssccc.ckpt",
    ),
}


def verify(file, expected):
    if sha(file) != expected:
        raise ValueError(f"Unexpected checkpoint checksum: {file}")


def checkpoints():
    for name, (digest, url) in MODELS.items():
        dest = WORK / "models" / name
        if dest.exists():
            verify(dest, digest)
            continue
        if not url:
            raise FileNotFoundError(f"Install the SAM 3 checkpoint at {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent) as temp:
            with urlopen(url, timeout=120) as stream:
                copyfileobj(stream, temp)
            temp.flush()
            verify(Path(temp.name), digest)
            os.link(temp.name, dest)


def module(name, *args):
    print(name, *args, flush=True)
    subprocess.run(
        [sys.executable, "-B", "-m", "scene_changes.features." + name, *args],
        cwd=ROOT,
        check=True,
    )


def worker(name, inputs, outputs, scans, suffix=".zip", *options):
    # Workers enumerate their input directory. Expose only this job's scans.
    with tempfile.TemporaryDirectory(dir=WORK / "tmp") as tmp:
        for scan in sorted(scans):
            path = WORK / inputs / (scan + suffix)
            (Path(tmp) / path.name).symlink_to(path.resolve(strict=True))
        module("workers." + name + "_worker", tmp, str(WORK / outputs), *options)


def prepare(pair=None):
    # Image archives and per-scan measurements are shared by pairs with the same reference.
    (WORK / "tmp").mkdir(parents=True, exist_ok=True)
    with (WORK / "tmp" / "preparation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build_measurements(pair)


def build_measurements(pair):
    if pair:
        alignment(*pair)
    selected = [pair] if pair else pairs("validation")
    refs = {ref for ref, _ in selected}
    revisits = {rev for _, rev in selected}
    scans = refs | revisits
    if any(not (WORK / "reference-graphs" / f"{ref}.json").exists() for ref in refs):
        export(refs)
    if all(path_for("measured", ref, rev).is_file() for ref, rev in selected) and all(
        (WORK / folder / f"{scan}.npz").is_file()
        for folder in ("dense-clouds", "space-masks")
        for scan in scans
    ):
        return
    checkpoints()
    args = ("--pair", *pair) if pair else ()
    module("frame_flow", *args)
    module("clouds", "clouds", *args)
    module("clouds", "sam-input", *args)
    module("dense_features", "pack", *args)
    module("focus_masks", *args)
    worker("sam", "sam-input", "sam", revisits)
    worker("dino", "feature-input", "tokens2d", scans)
    worker("focus", "focus-input", "sam-focus", revisits)
    worker("flow", "flow-input", "raft", revisits)
    module("dense_features", "lift", *args)
    module("view_hints", *args)
    module("multi_views", *args)
    worker("sam", "multi-input", "sam-multi", revisits)
    module("instances", "ground", *args)
    worker(
        "space",
        "space-clouds",
        "space-masks",
        scans,
        ".npz",
        "--weights",
        "work/models/spaceformer/spaceformer.ckpt",
    )
    worker("ground", "ground-input", "sam-ground", revisits)
    module("instances", "gallery", *args)
    worker("gallery", "gallery-input", "gallery-features", scans)
    module("instances", "scene", *args)
    module("instances", "measure", *args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2)
    prepare(parser.parse_args().pair)
