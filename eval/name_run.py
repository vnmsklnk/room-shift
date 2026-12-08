"""Confirm added-object names for a sealed batch of detections."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scene_changes.local_model import MODEL, VLLM_VERSION
from scene_changes.naming.confirm import confirm_pair
from scene_changes.paths import ROOT, WORK
from scene_changes.storage import sha, write_json


def sealed(run):
    cfg = json.loads((run / "config.json").read_bytes())
    seal = json.loads((run / "seal.json").read_bytes())
    data = json.loads((run / "predictions.json").read_bytes())
    if not (
        sha(run / "config.json") == seal["config_sha256"] == data["config_sha256"]
        and sha(run / "predictions.json") == seal["predictions_sha256"]
    ):
        raise ValueError("Source run differs from its seal")
    if [[r["reference"], r["revisit"]] for r in data["pairs"]] != cfg["pairs"]:
        raise ValueError("Incomplete source predictions")
    return cfg, seal, data["pairs"]


def predict_one(task):
    pair, file = task
    if not file.exists():
        write_json(file, confirm_pair(pair), exclusive=True)


def run(source, output, jobs):
    config, seal, pairs = sealed(source)
    parts = output / "pairs"
    parts.mkdir(parents=True, exist_ok=True)
    modules = (
        "eval/name_run.py",
        "scene_changes/naming/confirm.py",
        "scene_changes/naming/labels.py",
        "scene_changes/naming/normalize.py",
        "scene_changes/naming/views.py",
        "scene_changes/vision.py",
        "scene_changes/storage.py",
        "scene_changes/data.py",
    )
    cfg = dict(
        config,
        naming=dict(
            method="confirmed",
            source_seal=seal,
            vlm_version=VLLM_VERSION,
            model=MODEL,
            algorithm={p: sha(ROOT / p) for p in modules},
        ),
    )
    write_json(output / "config.json", cfg, exclusive=True)
    tasks = [(p, parts / (p["revisit"] + ".json")) for p in pairs]
    with ProcessPoolExecutor(jobs) as pool:
        for _ in pool.map(predict_one, tasks):
            pass
    rows = [json.loads(path.read_bytes()) for _, path in tasks]
    for base, new in zip(pairs, rows, strict=True):
        expected = dict(
            base,
            events=[
                dict(a, name=b["name"]) if a["type"] == "added" else a
                for a, b in zip(base["events"], new["events"], strict=True)
            ],
        )
        if expected != new:
            raise ValueError("Non-naming output changed")
    cs = sha(output / "config.json")
    write_json(
        output / "predictions.json", dict(config_sha256=cs, pairs=rows), exclusive=True
    )
    write_json(
        output / "seal.json",
        dict(config_sha256=cs, predictions_sha256=sha(output / "predictions.json")),
        exclusive=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(WORK):
        parser.error("output must be inside work/")
    run(args.source, output, args.jobs)


if __name__ == "__main__":
    main()
