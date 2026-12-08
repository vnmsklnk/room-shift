"""Run validation in separate prediction, ground-truth, and scoring processes."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def stage(module, *args):
    print(f"Running {module}", flush=True)
    subprocess.run([sys.executable, "-B", "-m", module, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, metavar="DIR")
    parser.add_argument("--prepared", action="store_true", help="reuse RGB-D measurements")
    args = parser.parse_args()
    launch_dir = Path(os.environ.pop("ROOMSHIFT_LAUNCH_DIR", Path.cwd()))
    if args.datasets_dir is not None:
        datasets = launch_dir / args.datasets_dir.expanduser()
        os.environ["SCD_DATASETS_DIR"] = str(datasets.resolve())

    from scene_changes.paths import DATA, GRAPHS, WORK
    from scene_changes.settings import load_settings

    try:
        settings = load_settings()
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot load algorithm settings: {exc}")

    inputs = (DATA / "3RScan.json", GRAPHS / "objects.json", GRAPHS / "relationships.json")
    for source in inputs:
        if not source.is_file():
            parser.error(f"{source} not found. Pass --datasets-dir DIR with both datasets.")

    runs = WORK / "eval"
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="validation-", dir=runs))
    snapshot = run / "settings.yaml"
    snapshot.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    os.environ["ROOMSHIFT_RUN_CONFIG"] = str(snapshot)
    print(f"Validation output: {run}", flush=True)
    detector, named = run / "detector", run / "named"
    changes, tp, oracle = run / "changes", run / "detector-graphs", run / "oracle-graphs"

    if not args.prepared:
        stage("scene_changes.prepare")
    for action in ("freeze", "predict", "seal"):
        stage("eval.run_detector", action, detector)
    stage("eval.name_run", "--source", detector, "--output", named)
    stage("eval.predict_graphs", "--full", named, run / "full-graphs.json")

    with tempfile.TemporaryDirectory(prefix="ground-truth-", dir=runs) as directory:
        truth = Path(directory)
        stage("eval.generate_gt", truth, "--part", "changes")
        stage("eval.score_scd", named, changes, truth / "changes")
        stage("eval.predict_graphs", changes / "tp-events.json", tp / "relations.json")

        with tempfile.TemporaryDirectory(prefix="oracle-input-", dir=runs) as inputs:
            selection = Path(inputs) / "events.json"
            stage("eval.oracle_changes", truth / "changes", selection)
            stage("eval.predict_graphs", selection, oracle / "relations.json")

        stage("eval.generate_gt", truth, "--part", "graphs")
        stage(
            "eval.score_relations", tp, truth / "changes", truth / "graphs", "--named", named
        )
        stage("eval.score_relations", oracle, truth / "changes", truth / "graphs")

    stage(
        "eval.report",
        changes / "report.json",
        tp / "metrics.json",
        oracle / "metrics.json",
        run / "results.md",
    )


if __name__ == "__main__":
    main()
