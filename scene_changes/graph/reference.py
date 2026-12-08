"""Load role-verified reference nodes and relationships for the graph rules."""

import json

from scene_changes.data import rooms
from scene_changes.graph.vocabulary import SUPPORT
from scene_changes.paths import DATA, GRAPHS, WORK
from scene_changes.storage import project_json

PARENTS = set(SUPPORT) | {
    "attached to",
    "part of",
    "belonging to",
    "connected to",
    "build in",
    "cover",
}
SURFACES = {
    "floor",
    "table",
    "desk",
    "shelf",
    "cabinet",
    "chair",
    "bed",
    "sofa",
    "counter",
    "windowsill",
    "bench",
    "stool",
    "stand",
    "nightstand",
    "armchair",
}
FLAT = {
    "pillow",
    "blanket",
    "towel",
    "book",
    "magazine",
    "paper",
    "clothes",
    "cushion",
    "sheet",
    "rug",
    "carpet",
    "mat",
}


def reference_graphs(scans, *, from_exports=False):
    allowed = {r["reference"] for r in rooms()}
    if not scans <= allowed:
        raise ValueError("Unverified reference")
    if from_exports:
        raw = [
            (
                scan,
                json.loads((WORK / "reference-graphs" / f"{scan}.json").read_bytes())[
                    "relationships"
                ],
            )
            for scan in sorted(scans)
        ]
    else:
        raw = project_json(
            GRAPHS / "relationships.json",
            "[.scans[]|select($refs[.scan])|[.scan,.relationships]]",
            refs=dict.fromkeys(scans, True),
        )
    graphs = {}
    for scan, data in raw:
        groups = json.loads((DATA / scan / "semseg.v2.json").read_bytes())["segGroups"]
        nodes = {int(group["id"]): group["label"] for group in groups}
        edges = {(int(a), int(b), r) for a, b, _, r in data}
        graphs[scan] = nodes, edges
    if set(graphs) != scans:
        raise ValueError("Missing reference graph")
    return graphs


ALIASES = {
    "ground": "floor",
    "desktop": "desk",
    "couch": "sofa",
    "bookshelf": "shelf",
    "countertop": "counter",
    "tabletop": "table",
    "shelving unit": "shelf",
}


def name_match(visible, actual):
    a = ALIASES.get(visible.lower().strip(), visible.lower().strip())
    b = ALIASES.get(actual, actual)
    return bool(a and a != "unknown" and (a == b or a in b.split() or b in a.split()))
