"""Score sealed predictions and record the judge's per-object naming decisions."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from eval.io import digest, store
from eval.judge import judge
from eval.matching import KINDS, count_pair
from scene_changes.paths import ROOT


def evaluator_digest():
    files = ("io.py", "matching.py", "judge.py", "score_scd.py")
    h = hashlib.sha256()
    for name in files:
        h.update(bytes.fromhex(digest(ROOT / "eval" / name)))
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("truth", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.run / "config.json").read_text())
    seal = json.loads((args.run / "seal.json").read_text())
    pred_path = args.run / "predictions.json"
    pred = json.loads(pred_path.read_text())
    protocol_sha = digest(ROOT / "eval/protocol.md")
    if not (
        digest(pred_path) == seal["predictions_sha256"]
        and digest(args.run / "config.json")
        == seal["config_sha256"]
        == pred["config_sha256"]
        and config["protocol_sha256"] == protocol_sha
    ):
        raise ValueError("Predictions or protocol differ from the sealed run")
    manifest_path = args.truth / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("format_version") != 2
        or manifest.get("split") != "validation"
        or manifest["evaluation_protocol_sha256"] != protocol_sha
    ):
        raise ValueError(
            "The official evaluation requires the current visibility-filtered validation GT"
        )
    expected = [(p["reference"], p["revisit"]) for p in manifest["pairs"]]
    if sorted((p["reference"], p["revisit"]) for p in pred["pairs"]) != sorted(
        expected
    ):
        raise ValueError("Prediction list differs from official split")
    lookup = {p["revisit"]: p for p in pred["pairs"]}
    metrics = {k: {"pairs": 0, "G": 0, "D": 0, "T": 0} for k in KINDS}
    pair_counts = []
    names = []
    objects = []
    selected_pairs = []
    excluded = Counter()
    gt_hash = hashlib.sha256()
    for pair_number, pair in enumerate(manifest["pairs"], 1):
        raw = (manifest_path.parent / pair["file"]).read_bytes()
        gt_hash.update(hashlib.sha256(raw).digest())
        gt = json.loads(raw)
        if (gt["reference"], gt["revisit"]) != (pair["reference"], pair["revisit"]):
            raise ValueError("GT direction mismatch")
        for k in KINDS:
            if not gt["evaluable"][k]:
                excluded[k] += 1
        hits = []
        counts = {k: dict(pairs=0, G=0, D=0, T=0) for k in KINDS}
        matches = count_pair(
            lookup[pair["revisit"]]["events"], gt, counts, true_positives=hits
        )
        for kind, values in counts.items():
            for field, value in values.items():
                metrics[kind][field] += value
        pair_counts.append(
            {
                "reference": pair["reference"],
                "revisit": pair["revisit"],
                "events": {
                    kind: {"tp": m["T"], "fp": m["D"] - m["T"], "fn": m["G"] - m["T"]}
                    for kind, m in counts.items()
                },
            }
        )
        targets = []
        removed = []
        for hit in hits:
            kind = hit["type"]
            if kind == "removed":
                removed.append(hit["reference_id"])
                continue
            target = {
                "type": kind,
                "revisit_id": hit["revisit_id"],
                "bbox": hit["bbox"],
            }
            if kind == "added":
                target["name"] = hit.get("name") or ""
            else:
                target["reference_id"] = hit["reference_id"]
            targets.append(target)
        selected_pairs.append(
            {
                "reference": pair["reference"],
                "revisit": pair["revisit"],
                "targets": targets,
                "removed": removed,
            }
        )
        names.extend(matches)
        objects.extend(
            {
                "pair": pair_number,
                "reference": pair["reference"],
                "revisit": pair["revisit"],
                "predicted": a,
                "gt": b,
            }
            for a, b in matches
            if b and b.strip()
        )
    if gt_hash.hexdigest() != manifest["gt_content_sha256"]:
        raise ValueError("GT files differ from their registered manifest")
    for k, m in metrics.items():
        if (
            m["pairs"] != manifest["evaluable_pairs"][k]
            or m["G"] != manifest["event_counts"][k]
        ):
            raise ValueError("GT counters differ from the manifest")
        m["recall"] = m["T"] / m["G"] if m["G"] else None
        m["precision"] = m["T"] / m["D"] if m["D"] else None
    store(args.output / "tp-events.json", dict(**seal, pairs=selected_pairs))
    store(args.output / "pairs.json", dict(**seal, pairs=pair_counts))
    spec = ROOT / "eval/judge.json"
    report = dict(
        seal,
        protocol_sha256=protocol_sha,
        manifest_sha256=digest(manifest_path),
        gt_content_sha256=gt_hash.hexdigest(),
        evaluator_sha256=evaluator_digest(),
        judge_sha256=digest(spec),
        naming_rule="single_judge",
        detection=metrics,
        excluded_unavailable=dict(excluded),
        inference_failures=sum("failure" in r for r in lookup.values()),
        naming={"status": "pending"},
    )
    store(args.output / "report.json", report)
    report["naming"], verdicts = judge(
        names,
        spec,
        args.output.parent / f"judge-{digest(spec)[:16]}.json",
    )
    for obj, verdict in zip(objects, verdicts, strict=True):
        obj["verdict"] = verdict
    store(
        args.output / "naming.json",
        {
            "geometry": seal,
            "naming_rule": "single_judge",
            "judge_sha256": digest(spec),
            "naming": report["naming"],
            "objects": objects,
        },
    )
    store(args.output / "report.json", report)
    print(f"Scored {len(expected)} scan pairs.")


if __name__ == "__main__":
    main()
