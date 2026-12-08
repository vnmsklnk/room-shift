"""End-to-end inference on the prepared measurements of a directed scan pair."""

from scene_changes.graph.update import graph_pair
from scene_changes.naming.confirm import confirm_pair
from scene_changes.scd.detector import detect_events


def predict_pair(reference, revisit):
    pair = confirm_pair(
        {
            "reference": reference,
            "revisit": revisit,
            "events": detect_events(reference, revisit),
        }
    )
    pair["reference_graph"], pair["graph"] = graph_pair(
        reference, revisit, pair["events"]
    )
    return pair
