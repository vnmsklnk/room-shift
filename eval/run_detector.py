"""Freeze the protocol inputs, predict selected pairs, then seal the complete output."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scene_changes.data import alignment, pairs
from scene_changes.local_model import MODEL, VLLM_VERSION
from scene_changes.paths import ROOT, WORK
from scene_changes.prepare import MODELS
from scene_changes.settings import load_settings
from scene_changes.storage import sha, write_json


def source_files():
    files = sorted((ROOT / "scene_changes").rglob("*.py"))
    files.extend([Path(__file__), ROOT / "scene_changes/environment.sh"])
    return [str(file.relative_to(ROOT)) for file in files]


def freeze(directory, chosen):
    if chosen is None:
        chosen = sorted(pairs("validation"))
        if len(chosen) != 110 or len({ref for ref, _ in chosen}) != 47:
            raise ValueError("Expected 110 validation pairs across 47 rooms")
    else:
        alignment(*chosen)
        chosen = [chosen]
    config = dict(
        pairs=chosen,
        protocol_sha256=sha(ROOT / "eval/protocol.md"),
        sam3_sha256=MODELS["sam3.pt"][0],
        vlm_model=MODEL,
        vlm_version=VLLM_VERSION,
        raft_sha256=MODELS["raft-large.pth"][0],
        dino_sha256=MODELS["dino-base.safetensors"][0],
        algorithm={n: sha(ROOT / n) for n in source_files()},
    )
    from scene_changes.features.cache import fingerprint

    config["settings"] = load_settings()
    config["measurement_fingerprint"] = fingerprint()
    config["spaceformer_sha256"] = MODELS["spaceformer/spaceformer.ckpt"][0]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "pairs").mkdir(exist_ok=True)
    write_json(directory / "config.json", config, exclusive=True)


def predict_one(task):
    from scene_changes.scd.detector import detect_events

    ref, rev, directory = task
    out = directory / "pairs" / f"{rev}.json"
    try:
        events = detect_events(ref, rev)
        result = dict(reference=ref, revisit=rev, events=events)
    except Exception as exc:
        # A failed pair remains in the denominator with an empty prediction.
        result = dict(
            reference=ref,
            revisit=rev,
            events=[],
            failure=f"{type(exc).__name__}: {exc}",
        )
    write_json(out, result, exclusive=True)
    print(rev, result.get("failure", "OK"), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "predict", "seal"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pair", nargs=2)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument(
        "--ready-only",
        action="store_true",
        help="Process only pairs with completed RGB-D measurements",
    )
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not directory.is_relative_to(WORK):
        parser.error("output must be inside work/")
    if args.action == "freeze":
        freeze(directory, args.pair)
        return
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    if any(sha(ROOT / n) != v for n, v in config["algorithm"].items()):
        raise ValueError("Algorithm source changed after configuration freeze")
    if config["settings"] != load_settings():
        raise ValueError("Algorithm settings changed after configuration freeze")
    if args.action == "predict":
        from scene_changes.features.cache import path_for as measured_path

        tasks = [
            (r, v, directory)
            for r, v in config["pairs"]
            if not (directory / "pairs" / f"{v}.json").exists()
            and (not args.ready_only or measured_path("measured", r, v).is_file())
        ]
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(predict_one, tasks, chunksize=1))
        return
    results = [
        json.loads((directory / "pairs" / f"{v}.json").read_text())
        for r, v in config["pairs"]
    ]
    if [[r["reference"], r["revisit"]] for r in results] != config["pairs"]:
        raise ValueError("Pair identity mismatch")
    output = directory / "predictions.json"
    write_json(
        output, dict(config_sha256=sha(config_path), pairs=results), exclusive=True
    )
    write_json(
        directory / "seal.json",
        dict(predictions_sha256=sha(output), config_sha256=sha(config_path)),
        exclusive=True,
    )
    print(f"Saved detections for {len(results)} scan pairs.")


if __name__ == "__main__":
    main()
