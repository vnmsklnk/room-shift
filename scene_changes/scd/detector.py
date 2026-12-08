"""Associate original instances, check disappearance and extract new objects from unclaimed segments."""

from scene_changes.data import alignment
from scene_changes.scd.box_refinement import finalize
from scene_changes.scd.change_gate import addition_ranks
from scene_changes.scd.disappearance import missing_scores
from scene_changes.scd.residual_changes import alternatives, recover
from scene_changes.scd.room_inventory import (
    catalogue,
    choose_motion,
    events,
    prepare,
    ranked_arrivals,
)
from scene_changes.settings import load_settings


def classify(raw, scene, space, graph):
    cfg = load_settings()["detection"]
    sources, boxes, affinity = prepare(scene, space, graph)
    inventory = catalogue(sources, boxes, affinity, space)
    measured = addition_ranks(raw["candidates"], 0.10)
    tracks = choose_motion(sources, cfg["motion"], 0.26)
    incumbents = ranked_arrivals(measured, boxes, inventory, "unlisted", 0.75, 0.9)
    assigned = events(
        tracks,
        incumbents,
        cfg["reservation_reference"],
        cfg["reservation_revisit"],
        0.06,
        cfg["reservation_limit"],
    )
    moved = recover(
        assigned,
        sources,
        alternatives(sources),
        cfg["extra_motion"],
        cfg["hidden_discount"],
        0.08,
        0.09,
    )
    newcomers = ranked_arrivals(measured, boxes, inventory, "strong", 0.75, 1.08)
    additions = events(
        tracks,
        newcomers,
        cfg["added_reference"],
        cfg["added_revisit"],
        0.06,
    )
    claimed = {e["reference_id"] for e in moved}
    removed = [
        dict(type="removed", reference_id=k)
        for k, s in missing_scores(sources, space)
        if k not in claimed and s >= cfg["removal"]
    ]
    return finalize(
        moved + removed,
        additions,
        scene,
        space,
        cfg["extent_blend"],
        cfg["moved_scale"],
        cfg["addition_overlap"],
    )


def detect_events(ref, rev):
    from scene_changes.features.cache import path_for, read

    alignment(ref, rev)
    path = path_for("measured", ref, rev)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing RGB-D measurements for {ref} / {rev}. Run ./run_pipeline.sh {ref} {rev}"
        )
    data = read(path)
    if (data["reference"], data["revisit"]) != (ref, rev):
        raise ValueError("Measurement pair identity mismatch")
    return classify(data["raw"], data["scene"], data["space"], data["graph"])
