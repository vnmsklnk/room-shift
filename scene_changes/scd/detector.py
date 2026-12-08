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

ADDITION_BOX_FUSION_WEIGHT = 0.10
MOTION_IDENTITY_WEIGHT = 0.26
ARRIVAL_INVENTORY_WEIGHT = 0.75
RESERVED_ARRIVAL_BOX_SCALE = 0.9
ARRIVAL_PRIORITY_MARGIN = 0.06
RECOVERY_DISAPPEARANCE_WEIGHT = 0.08
RECOVERY_SIZE_WEIGHT = 0.09
FINAL_ARRIVAL_BOX_SCALE = 1.08


def classify(raw, scene, space, graph):
    cfg = load_settings()["detection"]
    minimum_source_visibility = cfg["minimum_source_visibility"]
    sources, boxes, affinity = prepare(
        scene, space, graph, minimum_source_visibility=minimum_source_visibility
    )
    inventory = catalogue(sources, boxes, affinity, space)
    measured = addition_ranks(raw["candidates"], ADDITION_BOX_FUSION_WEIGHT)
    tracks = choose_motion(sources, cfg["motion"], MOTION_IDENTITY_WEIGHT)
    incumbents = ranked_arrivals(
        measured,
        boxes,
        inventory,
        "unlisted",
        ARRIVAL_INVENTORY_WEIGHT,
        RESERVED_ARRIVAL_BOX_SCALE,
    )
    assigned = events(
        tracks,
        incumbents,
        cfg["reservation_reference"],
        cfg["reservation_revisit"],
        ARRIVAL_PRIORITY_MARGIN,
        cfg["reservation_limit"],
    )
    moved = recover(
        assigned,
        sources,
        alternatives(sources),
        cfg["extra_motion"],
        cfg["hidden_discount"],
        RECOVERY_DISAPPEARANCE_WEIGHT,
        RECOVERY_SIZE_WEIGHT,
    )
    newcomers = ranked_arrivals(
        measured,
        boxes,
        inventory,
        "strong",
        ARRIVAL_INVENTORY_WEIGHT,
        FINAL_ARRIVAL_BOX_SCALE,
    )
    additions = events(
        tracks,
        newcomers,
        cfg["added_reference"],
        cfg["added_revisit"],
        ARRIVAL_PRIORITY_MARGIN,
    )
    claimed = {e["reference_id"] for e in moved}
    removed = [
        dict(type="removed", reference_id=k)
        for k, s in missing_scores(
            sources, space, minimum_source_visibility=minimum_source_visibility
        )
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
