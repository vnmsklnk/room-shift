"""Combine the official SCD and graph reports for the same validation run."""

import argparse
import json
from pathlib import Path

from scene_changes.graph.vocabulary import LABELS


def percent(value):
    return "N/A" if value is None else f"{100 * value:.2f}%"


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def summarize(scd, tp, oracle):
    if (
        tp["detector_sha256"] != scd["predictions_sha256"]
        or tp["gt_content_sha256"] != scd["gt_content_sha256"]
        or oracle["gt_content_sha256"] != scd["gt_content_sha256"]
        or oracle["mode"] != "oracle_changes"
        or tp["pairs"] != oracle["pairs"]
    ):
        raise ValueError("The reports must refer to the same validation run")

    parts = ["# Validation Results", "## Change Detection"]
    parts.append(
        table(
            [
                "Event",
                "Pairs",
                "GT",
                "Predictions",
                "TP",
                "FP",
                "FN",
                "Precision",
                "Recall",
            ],
            [
                [
                    kind,
                    m["pairs"],
                    m["G"],
                    m["D"],
                    m["T"],
                    m["D"] - m["T"],
                    m["G"] - m["T"],
                    percent(m["precision"]),
                    percent(m["recall"]),
                ]
                for kind, m in scd["detection"].items()
            ],
        )
    )
    naming = scd["naming"]
    excluded = (
        ", ".join(f"{k} — {n}" for k, n in scd["excluded_unavailable"].items()) or "0"
    )
    parts.extend(
        [
            f"Inference failures = {scd['inference_failures']}. Exclusions due to missing ground truth = {excluded}.",
            (
                f"The judge accepted {naming['S']} of {naming['N']} names for added objects ({percent(naming['accuracy'])}). "
                f"Matches without a ground-truth name = {naming['matched_without_gt_name']}."
            ),
            "## Scene Graph Relations",
        ]
    )
    graph_rows = []
    for mode, graph in (("True-positive detections", tp), ("All ground-truth changes", oracle)):
        for group in ("all", "added", "moved"):
            m = graph["metrics"][group]
            graph_rows.append(
                [
                    mode,
                    group,
                    m["tp"],
                    m["fp"],
                    m["fn"],
                    percent(m["precision"]),
                    percent(m["recall"]),
                    percent(m["f1"]),
                ]
            )
    parts.append(
        table(
            ["Input", "Targets", "TP", "FP", "FN", "Precision", "Recall", "Micro-F1"],
            graph_rows,
        )
    )
    relation_rows = []
    for label in LABELS:
        cells = [label]
        for graph in (tp, oracle):
            scores = graph["metrics"]
            cells.append(scores[f"all/{label}"]["gt"])
            cells.extend(
                percent(scores[f"{group}/{label}"]["f1"])
                for group in ("all", "added", "moved")
            )
        relation_rows.append(cells)
    parts.extend(
        [
            "### F1 by Relation",
            "Counts are ground-truth directed edges. Oracle uses all ground-truth changes.",
            table(
                [
                    "Relation",
                    "Detector edges",
                    "Detector F1",
                    "Detector F1 · added",
                    "Detector F1 · moved",
                    "Oracle edges",
                    "Oracle F1",
                    "Oracle F1 · added",
                    "Oracle F1 · moved",
                ],
                relation_rows,
            ),
        ]
    )
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scd", "tp", "oracle", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summary = summarize(
        *(json.loads(path.read_bytes()) for path in (args.scd, args.tp, args.oracle))
    )
    args.output.write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
