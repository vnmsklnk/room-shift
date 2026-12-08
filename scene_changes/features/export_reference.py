"""Export only the verified reference entries of 3DSSG for use in pair inference."""

import argparse
import json
import subprocess

from scene_changes.data import rooms
from scene_changes.paths import GRAPHS, WORK
from scene_changes.storage import write_json


def export(references):
    confirmed = {row["reference"] for row in rooms()}
    if not references <= confirmed:
        raise ValueError("A requested scan is not a reference")
    select = ".scans[] | select(.scan as $s | $refs | index($s))"
    queries = {
        "objects": select
        + " | {scan,objects:[.objects[]|{id,label,attributes,affordances}]}",
        "relationships": select + " | {scan,relationships}",
    }
    refarg = json.dumps(sorted(references))
    data = {s: {} for s in references}
    for kind, query in queries.items():
        cmd = [
            "jq",
            "-c",
            "--argjson",
            "refs",
            refarg,
            query,
            GRAPHS / (kind + ".json"),
        ]
        for line in subprocess.check_output(cmd).splitlines():
            row = json.loads(line)
            data[row["scan"]][kind] = row[kind]
    folder = WORK / "reference-graphs"
    folder.mkdir(exist_ok=True)
    for scan, graph in data.items():
        if not (folder / (scan + ".json")).exists():
            write_json(folder / (scan + ".json"), graph, exclusive=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("references", nargs="*")
    args = p.parse_args()
    export(
        set(args.references)
        if args.references
        else {q["reference"] for q in rooms() if q["type"] == "validation"}
    )
