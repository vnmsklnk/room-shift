"""Construct the graph on each side of a directed scan pair."""

from scene_changes.graph.boxes import reference_boxes
from scene_changes.graph.reference import reference_graphs
from scene_changes.graph.rules import predict_incident


def graph_pair(ref, rev, events):
    graph = reference_graphs({ref}, from_exports=True)[ref]
    boxes = reference_boxes(ref)
    before = {
        "nodes": [
            {"id": i, "name": name, "bbox": boxes[i]} for i, name in graph[0].items()
        ],
        "relations": sorted(graph[1]),
    }
    selection = {
        "reference": ref,
        "revisit": rev,
        "removed": [e["reference_id"] for e in events if e["type"] == "removed"],
        "targets": [e for e in events if e["type"] in ("added", "moved")],
    }
    result = predict_incident(selection, graph)
    static = {n["id"] for n in result["nodes"] if "type" not in n}
    retained = {(a, b, r) for a, b, r in graph[1] if a in static and b in static}
    return before, {
        "nodes": result["nodes"],
        "relations": sorted(retained.union(result["relations"])),
    }


def update_graph(ref, rev, events):
    return graph_pair(ref, rev, events)[1]
