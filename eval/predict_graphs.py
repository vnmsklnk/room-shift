"""Predict complete graphs from a named SCD run or incident edges from selected events."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scene_changes.data import pairs
from scene_changes.graph.reference import reference_graphs
from scene_changes.paths import WORK
from scene_changes.storage import sha, write_json


def complete_pair(row):
    from scene_changes.graph.update import update_graph

    return dict(
        row, graph=update_graph(row["reference"], row["revisit"], row["events"])
    )


def full_graphs(run, output):
    from eval.name_run import sealed

    _, source_seal, rows = sealed(run)
    if sorted((r["reference"], r["revisit"]) for r in rows) != sorted(
        pairs("validation")
    ):
        raise ValueError("Incomplete validation detector run")
    signature = output.with_suffix(".seal.json")
    if signature.exists():
        existing = json.loads(signature.read_bytes())
        if existing != {
            "sha256": sha(output),
            "detector_sha256": source_seal["predictions_sha256"],
        }:
            raise ValueError("Full graph output differs from its seal or detector")
        return
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(complete_pair, rows))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"pairs": results}, exclusive=True)
    write_json(
        signature,
        {"sha256": sha(output), "detector_sha256": source_seal["predictions_sha256"]},
        exclusive=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Build complete graphs from the sealed detector directory",
    )
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(WORK):
        parser.error("output must be inside work/")
    if args.full:
        full_graphs(args.selection, args.output)
        return
    selected = json.loads(args.selection.read_bytes())
    rows = selected["pairs"]
    if sorted((p["reference"], p["revisit"]) for p in rows) != sorted(
        pairs("validation")
    ):
        raise ValueError("Unexpected validation pairs")
    graphs = reference_graphs({p["reference"] for p in rows}, from_exports=True)
    from scene_changes.graph.rules import predict_incident

    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                predict_incident,
                rows,
                (graphs[p["reference"]] for p in rows),
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "method": "reference-geometry",
            **(
                {"mode": "oracle_changes"}
                if selected.get("mode") == "oracle_changes"
                else {"detector_sha256": selected["predictions_sha256"]}
            ),
            "selection_sha256": sha(args.selection),
            "pairs": results,
        },
        exclusive=True,
    )
    write_json(
        args.output.with_suffix(".seal.json"),
        {"sha256": sha(args.output)},
        exclusive=True,
    )


if __name__ == "__main__":
    main()
