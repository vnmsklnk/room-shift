"""Export only the official changed objects, their requested names/boxes and removed IDs."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from scene_changes.paths import WORK
from scene_changes.storage import write_json


def oracle_pair(gt):
    events = gt["events"]
    boxes = {n["revisit_id"]: n["bbox"] for n in gt["revisit_instances"]}
    targets = []
    for kind in ("moved", "added"):
        for event in events[kind]:
            i = event["revisit_id"]
            target = {"type": kind, "revisit_id": i, "bbox": boxes[i]}
            if kind == "moved":
                target["reference_id"] = event["reference_id"]
            else:
                target["name"] = event["gt_name"]
            targets.append(target)
    return {
        "reference": gt["reference"],
        "revisit": gt["revisit"],
        "targets": targets,
        "removed": [e["reference_id"] for e in events["removed"]],
    }


def export(gt_dir, output):
    if not output.resolve().is_relative_to(WORK):
        raise ValueError("Output must be inside work/")
    manifest = json.loads((gt_dir / "manifest.json").read_bytes())
    counts = Counter()
    content = hashlib.sha256()
    rows = []
    for p in manifest["pairs"]:
        raw = (gt_dir / p["file"]).read_bytes()
        content.update(hashlib.sha256(raw).digest())
        gt = json.loads(raw)
        if (p["reference"], p["revisit"]) != (
            gt["reference"],
            gt["revisit"],
        ) or not all(gt["evaluable"].values()):
            raise ValueError("Unexpected validation pair")
        counts.update({kind: len(events) for kind, events in gt["events"].items()})
        rows.append(oracle_pair(gt))
    if (
        manifest["split"] != "validation"
        or counts != manifest["event_counts"]
        or content.hexdigest() != manifest["gt_content_sha256"]
    ):
        raise ValueError("Validation GT differs from its manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"mode": "oracle_changes", "pairs": rows}, exclusive=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.truth, args.output)
