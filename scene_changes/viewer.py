"""Write a self-contained, offline before/after viewer from RGB-D and predicted events."""

import base64
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from scene_changes.data import Sequence, alignment, clockwise_turns, transform
from scene_changes.paths import WORK


def cloud(scan, pose):
    with np.load(WORK / "dense-clouds" / f"{scan}.npz") as data:
        points = data["p"]
        sample = np.linspace(0, len(points) - 1, min(len(points), 42000), dtype=int)
        xyz = transform(points[sample], pose)
        color = data["c"][sample, ::-1]
    return np.column_stack((xyz, color)).round(3).tolist()


def photograph(scan, pose):
    sequence = Sequence(scan)
    try:
        frame = sequence.count // 2
        image = np.rot90(
            sequence.color(frame),
            -clockwise_turns(pose @ sequence.pose(frame) @ sequence.ec),
        )
        height, width = image.shape[:2]
        image = cv2.resize(
            image,
            (
                round(width * 480 / max(height, width)),
                round(height * 480 / max(height, width)),
            ),
        )
        ok, jpg = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError(f"Cannot encode frame {frame} of {scan}")
        return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
    finally:
        sequence.zip.close()


def save_viewer(pair, folder):
    ref, rev = pair["reference"], pair["revisit"]
    poses = (np.eye(4), alignment(ref, rev))
    scenes = [
        {"id": scan, "cloud": cloud(scan, pose), "photo": photograph(scan, pose)}
        for scan, pose in zip((ref, rev), poses, strict=True)
    ]
    source = {n["id"]: n for n in pair["reference_graph"]["nodes"]}
    changes = []
    for event in pair["events"]:
        node = source.get(event.get("reference_id"), {})
        changes.append(
            dict(
                kind=event["type"],
                name=event.get("name", node.get("name")),
                before=node.get("bbox"),
                after=event.get("bbox"),
            )
        )
    template = Path(__file__).with_name("viewer.html").read_text()
    payload = json.dumps(
        dict(scenes=scenes, changes=changes), separators=(",", ":"), allow_nan=False
    )
    path = folder / "viewer.html"
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as temp:
        temp.write(template.replace("/*SCENE_DATA*/", payload.replace("<", r"\u003c")))
    Path(temp.name).replace(path)
    return path
