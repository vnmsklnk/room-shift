"""Reproject final Added boxes into depth-checked, upright RGB photographs."""

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from scene_changes.data import alignment
from scene_changes.paths import ROOT, WORK
from scene_changes.vision import Views

VIEW_COUNT = 3


def selected_views(options):
    chosen = []
    remaining = list(options)
    while remaining and len(chosen) < VIEW_COUNT:

        def score(v):
            diversity = min(
                (1 - v.direction @ u.direction for u in chosen), default=1.0
            )
            return v.score * (0.25 + 0.75 * np.clip(diversity / 0.22, 0, 1))

        best = max(remaining, key=score)
        chosen.append(best)
        remaining = [v for v in remaining if abs(v.frame - best.frame) >= 5]
    return chosen


def jpeg(image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("RGB encoding failed")
    return encoded.tobytes()


def pictures(image, view):
    h, w = image.shape[:2]
    low = np.clip(np.floor(view.rect[:2]).astype(int), [0, 0], [w - 1, h - 1])
    high = np.clip(np.ceil(view.rect[2:]).astype(int), low + 1, [w, h])
    # Draw outside the projected rectangle where possible to keep small targets visible.
    marked = image.copy()
    cv2.rectangle(
        marked,
        tuple(low),
        tuple(high - 1),
        (20, 35, 245),
        max(2, round(max(w, h) / 420)),
    )
    margin = np.maximum(12, np.rint(0.35 * (high - low)).astype(int))
    a = np.maximum(0, low - margin)
    b = np.minimum([w, h], high + margin)
    detail = marked[a[1] : b[1], a[0] : b[0]]
    return jpeg(np.rot90(marked, -view.turns)), jpeg(np.rot90(detail, -view.turns))


def view_archive(ref, rev, added):
    world = alignment(ref, rev)
    digest = hashlib.sha256(
        json.dumps(
            [ref, rev, [(e["revisit_id"], e["bbox"]) for e in added]], sort_keys=True
        ).encode()
    )
    for module in (
        "scene_changes/naming/views.py",
        "scene_changes/data.py",
        "scene_changes/vision.py",
    ):
        digest.update((ROOT / module).read_bytes())
    folder = WORK / "naming-views"
    folder.mkdir(exist_ok=True)
    target = folder / (digest.hexdigest() + ".zip")
    if target.exists():
        return target
    cameras = Views(rev, world)
    cv2.setNumThreads(1)
    try:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            with zipfile.ZipFile(tmp, "w") as archive:
                frames = {}
                for event in added:
                    local = str(event["revisit_id"])
                    selected = selected_views(cameras.options(np.array(event["bbox"])))
                    frames[local] = [v.frame for v in selected]
                    for i, v in enumerate(selected):
                        full, detail = pictures(cameras.rgb(v.frame), v)
                        archive.writestr(f"{local}/{i}-full.jpg", full)
                        archive.writestr(f"{local}/{i}-crop.jpg", detail)
                archive.writestr("frames.json", json.dumps(frames))
        tmp_path.replace(target)
    finally:
        cameras.rgb.cache_clear()
        cameras.seq.zip.close()
    return target
