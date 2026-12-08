"""Score sealed incident edges on detector TPs or on all official change events."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from eval.graph_gt import load_edges
from eval.io import digest, store
from eval.matching import KINDS, count_pair
from scene_changes.graph.vocabulary import LABELS


def metrics(counts):
    tp, fp, fn = counts

    def ratio(a, b):
        return a / b if b else None

    return {
        "gt": tp + fn,
        "predicted": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def accumulate(counts, key, pred, gt):
    counts[key].update(tp=len(gt & pred), fp=len(pred - gt), fn=len(gt - pred))


def align_nodes(row, gt, matches):
    moved = {e["reference_id"]: e["revisit_id"] for e in gt["events"]["moved"]}
    occupied = set(moved.values()) | {e["revisit_id"] for e in gt["events"]["added"]}
    existing = {n["revisit_id"] for n in gt["revisit_instances"]}
    mapping, kinds = {}, {}
    for node in row["nodes"]:
        i = node["id"]
        if "type" in node:
            kind, target = matches.pop(node["revisit_id"])
            if kind != node["type"] or (
                kind == "moved" and moved[node["reference_id"]] != target
            ):
                raise ValueError("Selected target differs from official TP")
            mapping[i] = target
            kinds[target] = kind
        else:
            ref = node["reference_id"]
            if ref in moved:
                mapping[i] = moved[ref]
            elif ref in existing and ref not in occupied:
                mapping[i] = ref
            else:
                # Preserve this edge in the precision denominator even if the
                # reference object has no corresponding node in the revisit.
                mapping[i] = f"absent:{ref}"
    if (
        matches
        or len(mapping) != len(row["nodes"])
        or len(set(mapping.values())) != len(mapping)
    ):
        raise ValueError("Incomplete or non-unique node assignment")
    return mapping, kinds


def detection_events(named, graph, order):
    detector = named / "predictions.json"
    detector_hash = digest(detector)
    seal = json.loads((named / "seal.json").read_bytes())
    if (
        detector_hash != seal["predictions_sha256"]
        or detector_hash != graph["detector_sha256"]
    ):
        raise ValueError("Mismatched detection run")
    detections = json.loads(detector.read_bytes())["pairs"]
    by_pair = {(p["reference"], p["revisit"]): p["events"] for p in detections}
    if len(by_pair) != len(detections) or sorted(order) != sorted(by_pair):
        raise ValueError("Detection pairs differ from validation")
    return by_pair


def oracle_matches(row, gt):
    events = gt["events"]
    removed = {e["reference_id"] for e in events["removed"]}
    remaining = set(gt["reference_ids"]) - removed
    if {n["reference_id"] for n in row["nodes"] if "reference_id" in n} != remaining:
        raise ValueError("Reference inventory differs after GT removals")
    boxes = {n["revisit_id"]: n["bbox"] for n in gt["revisit_instances"]}
    names = {e["revisit_id"]: e["gt_name"] for e in events["added"]}
    matches = {
        e["revisit_id"]: (kind, e["revisit_id"])
        for kind in ("added", "moved")
        for e in events[kind]
    }
    for node in row["nodes"]:
        if "type" in node:
            i = node["revisit_id"]
            if node["bbox"] != boxes[i] or (i in names and node["name"] != names[i]):
                raise ValueError("Oracle box or name differs from the official event")
    return matches


def score(run, gt_dir, edge_dir, named=None):
    path = run / "relations.json"
    signature = digest(path)
    if signature != json.loads((run / "relations.seal.json").read_bytes())["sha256"]:
        raise ValueError("Relation predictions differ from their seal")
    graph = json.loads(path.read_bytes())
    manifest = json.loads((gt_dir / "manifest.json").read_bytes())
    order = [(p["reference"], p["revisit"]) for p in manifest["pairs"]]
    if order != [(p["reference"], p["revisit"]) for p in graph["pairs"]]:
        raise ValueError("Validation pairs differ")
    oracle = graph.get("mode") == "oracle_changes"
    if not oracle and named is None:
        raise ValueError("Provide the sealed named detector output for TP scoring")
    by_pair = None if oracle else detection_events(named, graph, order)
    counts = {k: Counter() for k in KINDS}
    assignments = {}
    gt_hash = hashlib.sha256()
    for (ref, rev), pair, row in zip(
        order, manifest["pairs"], graph["pairs"], strict=True
    ):
        raw = (gt_dir / pair["file"]).read_bytes()
        gt_hash.update(hashlib.sha256(raw).digest())
        gt = json.loads(raw)
        if (gt["reference"], gt["revisit"]) != (ref, rev):
            raise ValueError("GT direction mismatch")
        if oracle:
            matches = oracle_matches(row, gt)
            for kind, events in gt["events"].items():
                counts[kind]["T"] += len(events)
        else:
            # Repeat the joint assignment with the complete original detector output.
            matches = {}
            count_pair(by_pair[ref, rev], gt, counts, matched_targets=matches)
        assignments[rev] = align_nodes(row, gt, matches)
    if gt_hash.hexdigest() != manifest["gt_content_sha256"]:
        raise ValueError("GT content hash mismatch")

    truth = load_edges(edge_dir, gt_dir / "manifest.json", order)
    totals = defaultdict(Counter)
    for row in graph["pairs"]:
        rev = row["revisit"]
        mapping, kinds = assignments[rev]
        gt = {
            e for e in truth[rev] if e[2] in LABELS and (e[0] in kinds or e[1] in kinds)
        }
        pred = {(mapping[a], mapping[b], r) for a, b, r in row["relations"]}
        if len(pred) != len(row["relations"]) or any(
            r not in LABELS or a == b or (a not in kinds and b not in kinds)
            for a, b, r in pred
        ):
            raise ValueError("Invalid predicted incident edges")
        for group in ("all", "added", "moved"):
            ids = {i for i, kind in kinds.items() if group == "all" or group == kind}
            actual, expected = (
                {e for e in edges if ids.intersection(e[:2])} for edges in (pred, gt)
            )
            accumulate(totals, group, actual, expected)
            for label in LABELS:
                accumulate(
                    totals,
                    f"{group}/{label}",
                    {e for e in actual if e[2] == label},
                    {e for e in expected if e[2] == label},
                )
    return {
        "relation_predictions_sha256": signature,
        **({"method": graph["method"]} if "method" in graph else {}),
        **(
            {"mode": "oracle_changes", "removed": counts["removed"]["T"]}
            if oracle
            else {"detector_sha256": graph["detector_sha256"]}
        ),
        "gt_content_sha256": gt_hash.hexdigest(),
        "scope": (
            "directed edges incident to all official added/moved objects"
            if oracle
            else "directed edges incident to matched added/moved objects"
        ),
        "pairs": len(order),
        "targets": {kind: counts[kind]["T"] for kind in ("added", "moved")},
        "metrics": {k: metrics((c["tp"], c["fp"], c["fn"])) for k, c in totals.items()},
    }


def print_f1_table(metrics_by_group):
    groups = ("all", "added", "moved")
    print(f"{'Relation':<16}" + "".join(f"{group:>10}" for group in groups))
    for label in (None, *LABELS):
        cells = []
        for group in groups:
            key = group if label is None else f"{group}/{label}"
            f1 = metrics_by_group[key]["f1"]
            cells.append("N/A" if f1 is None else f"{f1:.2%}")
        title = "micro-F1" if label is None else label
        print(f"{title:<16}" + "".join(f"{cell:>10}" for cell in cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("changes", type=Path)
    parser.add_argument("edges", type=Path)
    parser.add_argument("--named", type=Path)
    args = parser.parse_args()
    report = score(args.run, args.changes, args.edges, args.named)
    store(args.run / "metrics.json", report)
    print_f1_table(report["metrics"])
