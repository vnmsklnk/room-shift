"""Re-use pair tracking only for the same algorithm and immutable input products."""

import hashlib
import json
from functools import lru_cache

from scene_changes.paths import ROOT, WORK
from scene_changes.scd.tracking.tracker import collect
from scene_changes.storage import file_hash, write_json


@lru_cache(maxsize=1)
def tracker_version():
    files = (
        "scene_changes/scd/tracking/tracker.py",
        "scene_changes/data.py",
        "scene_changes/features/appearance.py",
        "scene_changes/geometry.py",
        "scene_changes/features/proposals.py",
        "scene_changes/features/frame_flow.py",
        "scene_changes/scd/tracking/flow_pose.py",
        "scene_changes/scd/tracking/flow_decisions.py",
        "scene_changes/scd/tracking/inventory.py",
        "scene_changes/scd/tracking/transfer.py",
        "scene_changes/scd/tracking/local_motion.py",
        "scene_changes/scd/tracking/shape_search.py",
        "scene_changes/scd/tracking/adjudicate.py",
        "scene_changes/vision.py",
    )
    h = hashlib.sha256()
    for name in files:
        h.update((ROOT / name).read_bytes())
    return h.digest()


def tracking(ref, rev):
    h = hashlib.sha256(tracker_version())
    for directory, ext, ids in (
        ("dense-clouds", "npz", (ref, rev)),
        ("tokens3d", "npz", (ref, rev)),
        ("raft", "npz", (rev,)),
        ("sam", "zip", (rev,)),
        ("sam-focus", "zip", (rev,)),
        ("sam-hints-complete", "zip", (rev,)),
    ):
        for scan in ids:
            with (WORK / directory / (scan + "." + ext)).open("rb") as f:
                h.update(file_hash(f).digest())
    path = (
        WORK
        / "tracking-observations"
        / h.hexdigest()[:16]
        / (ref + "_" + rev + ".json")
    )
    if path.exists():
        return json.loads(path.read_bytes())
    data = collect(ref, rev)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, data, exclusive=True)
    return data
