"""Official joint assignment of added and moved boxes and event matching."""

import networkx as nx
import numpy as np

KINDS = ("moved", "removed", "added")


def valid_box(box):
    if (
        not isinstance(box, list)
        or len(box) != 6
        or not all(type(x) in (float, int) for x in box)
    ):
        return False
    return np.isfinite(box).all() and all(hi > lo for lo, hi in zip(box[:3], box[3:]))


def box_assignment(predicted, truth):
    edges = []
    for local, a in sorted(
        predicted.items(), key=lambda entry: (isinstance(entry[0], str), entry[0])
    ):
        for target, b in sorted(truth.items()):
            intersection = np.prod(
                np.maximum(0.0, np.minimum(a[3:], b[3:]) - np.maximum(a[:3], b[:3]))
            )
            if not intersection:
                continue
            union = np.prod(a[3:] - a[:3]) + np.prod(b[3:] - b[:3]) - intersection
            iou = float(intersection / union)
            if iou > 0.25:
                edges.append((local, target, iou.as_integer_ratio()))
    if not edges:
        return {}
    # IEEE floats have power-of-two denominators. Integer scaling preserves their
    # exact sum. A lower-order bitset then selects the earliest differing edge.
    denominator = max(den for _, _, (_, den) in edges)
    graph = nx.Graph()
    for rank, (local, target, (num, den)) in enumerate(edges):
        weight = (num * (denominator // den) << len(edges)) + (
            1 << (len(edges) - 1 - rank)
        )
        graph.add_edge((0, local), (1, target), weight=weight)
    matched = nx.max_weight_matching(graph, maxcardinality=True)
    return {a[1]: b[1] for edge in matched for a, b in [sorted(edge)]}


def count_pair(events, gt, metrics, *, true_positives=None, matched_targets=None):
    reference_ids = set(gt["reference_ids"])
    eligible = gt["evaluable"]
    ref_used, rev_used = set(), set()
    accepted, boxes = [], {}
    for kind in KINDS:
        if eligible[kind]:
            metrics[kind]["pairs"] += 1
            metrics[kind]["G"] += len(gt["events"][kind])
    for row in events:
        kind = row.get("type")
        if kind not in KINDS or not eligible[kind]:
            continue
        metrics[kind]["D"] += 1
        ref, rev = row.get("reference_id"), row.get("revisit_id")
        if kind != "added" and (
            type(ref) != int or ref not in reference_ids or ref in ref_used
        ):
            continue
        local_id_ok = type(rev) == int or (isinstance(rev, str) and bool(rev.strip()))
        if kind != "removed" and (
            not local_id_ok or rev in rev_used or not valid_box(row.get("bbox"))
        ):
            continue
        if kind != "added":
            ref_used.add(ref)
        if kind != "removed":
            rev_used.add(rev)
            boxes[rev] = np.asarray(row["bbox"], float)
        accepted.append(row)
    truth = {
        obj["revisit_id"]: np.asarray(obj["bbox"], float)
        for obj in gt["revisit_instances"]
        if valid_box(obj.get("bbox"))
    }
    matched = box_assignment(boxes, truth)
    moved = (
        {(r["reference_id"], r["revisit_id"]) for r in gt["events"]["moved"]}
        if eligible["moved"]
        else set()
    )
    removed = (
        {r["reference_id"] for r in gt["events"]["removed"]}
        if eligible["removed"]
        else set()
    )
    added = (
        {r["revisit_id"]: r.get("gt_name") for r in gt["events"]["added"]}
        if eligible["added"]
        else {}
    )
    names = []
    for r in accepted:
        kind = r["type"]
        ref = r.get("reference_id")
        rev = matched.get(r.get("revisit_id"))
        hit = (
            (kind == "moved" and (ref, rev) in moved)
            or (kind == "removed" and ref in removed)
            or (kind == "added" and rev in added)
        )
        if hit:
            metrics[kind]["T"] += 1
            if matched_targets is not None and kind != "removed":
                matched_targets[r["revisit_id"]] = (kind, rev)
            if true_positives is not None:
                # Keep the detector row. 'rev' is the evaluator's private GT ID.
                true_positives.append(r)
            if kind == "added":
                names.append((r.get("name", ""), added[rev]))
    return names
