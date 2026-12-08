"""Prepare registered, language-grounded rectangles for a frozen instance segmenter."""

import argparse
import json
import zipfile

import numpy as np

from scene_changes.data import Sequence, alignment, clockwise_turns, pairs
from scene_changes.features.change_views import observations
from scene_changes.paths import ROOT, WORK
from scene_changes.storage import sha


def pack(ref, rev, ready=False):
    g = alignment(ref, rev)
    out = WORK / "ground-input"
    out.mkdir(exist_ok=True)
    target = out / (rev + ".zip")
    if target.exists():
        return True
    if (
        ready
        and not (
            WORK
            / "change-views"
            / sha(ROOT / "scene_changes/features/change_views.py")[:16]
            / (rev + ".json")
        ).exists()
    ):
        return False
    rows = observations(ref, rev)
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame"], []).append(r)
    seq = Sequence(rev)
    tmp = target.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(tmp, "w") as archive:
            info = {}
            for i, rs in by_frame.items():
                turns = clockwise_turns(g @ seq.pose(i) @ seq.ec)
                targets = []
                for r in rs:
                    box = r["rect"]
                    corners = np.array([box[:2], box[2:]])
                    for _ in range(turns):
                        corners = np.column_stack((1 - corners[:, 1], corners[:, 0]))
                    targets.append(
                        [r["name"], np.r_[corners.min(0), corners.max(0)].tolist()]
                    )
                archive.writestr(f"{i}.jpg", seq.raw(i, "color.jpg"))
                info[i] = dict(turns=turns, targets=targets)
            archive.writestr("frames.json", json.dumps(info))
        tmp.replace(target)
    finally:
        seq.zip.close()
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", nargs=2)
    parser.add_argument("--ready", action="store_true")
    args = parser.parse_args()
    for r, v in [args.pair] if args.pair else pairs("validation"):
        pack(r, v, args.ready)
