"""Ground open-vocabulary changes in registered before/after views of a room."""

import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scene_changes.data import Sequence, alignment, clockwise_turns, transform
from scene_changes.features.view_hints import old_image
from scene_changes.geometry import correspondences, scene_adjust
from scene_changes.local_model import MODEL, cached_reply
from scene_changes.paths import WORK

INSTRUCTION = """Inspect before/after image pairs from an indoor inventory survey. In every row LEFT is the earlier view reprojected from depth and RIGHT is the later photograph at the identical camera pose. Grey holes mean missing earlier measurements. Locate individual objects on the RIGHT which have appeared, replaced something different, or moved into that exact location. Compare their shape, position and colour; objects of the same kind at a different location can be new. Include large furniture as well as small distinct items, wall decorations, textiles and objects on other objects. Avoid parts of an object, shadows, background walls and patches of floor. Check each region of the image. For each changed object give its integer row (1 or 2), one short category name and its tight 2D bounding rectangle [xmin,ymin,xmax,ymax] in 0..1000 coordinates LOCAL TO THE RIGHT IMAGE ONLY. Use 0,0 for its upper-left corner and 1000,1000 for its lower-right. Return each object once per row. An empty list is appropriate when nothing identifiable changed."""


def frames_for(seq, ref_to_world):
    fr = seq.frames(2, 100)
    frames = []
    features = []
    sharpness = []
    for i in fr:
        pose = ref_to_world @ seq.pose(i) @ seq.ec
        if not np.isfinite(pose).all():
            continue
        gray = cv2.resize(cv2.cvtColor(seq.color(i), cv2.COLOR_BGR2GRAY), (160, 90))
        frames.append(int(i))
        features.append(np.r_[pose[:3, 3], 0.8 * pose[:3, 2]])
        sharpness.append(cv2.Laplacian(gray, cv2.CV_32F).var())
    if not frames:
        return []
    q = np.clip(
        np.sqrt(np.asarray(sharpness) / max(1, np.median(sharpness))), 0.55, 1.3
    )
    features = np.asarray(features)
    d = np.full(len(q), np.inf)
    chosen = []
    k = int(q.argmax())
    for _ in range(min(14, len(q))):
        chosen.append(frames[k])
        d = np.minimum(d, np.linalg.norm(features - features[k], axis=1))
        k = int((d * q).argmax())
        if d[k] < 0.095:
            break
    return chosen


def query(images):
    # Row dimensions are constant within a collage, including for sideways camera frames.
    rows = []
    for i, (before, after) in enumerate(images):
        row = np.hstack((cv2.resize(before, (416, 320)), cv2.resize(after, (416, 320))))
        cv2.putText(
            row, str(i + 1), (5, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 220, 220), 2
        )
        rows.append(row)
    _, jpeg = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    rect = {
        "type": "array",
        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
        "minItems": 4,
        "maxItems": 4,
    }
    item = {
        "type": "object",
        "properties": {
            "row": {"type": "integer", "minimum": 1, "maximum": len(images)},
            "name": {"type": "string"},
            "box": rect,
        },
        "required": ["row", "name", "box"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {"changes": {"type": "array", "items": item, "maxItems": 18}},
        "required": ["changes"],
        "additionalProperties": False,
    }
    params = dict(
        model=MODEL,
        temperature=0,
        top_p=1,
        seed=2026,
        max_tokens=900,
        chat_template_kwargs={"enable_thinking": False},
        structured_outputs={"json": schema},
    )
    key = hashlib.sha256(
        jpeg.tobytes()
        + INSTRUCTION.encode()
        + json.dumps(params, sort_keys=True).encode()
    ).hexdigest()
    directory = WORK / "grounding-decisions"
    directory.mkdir(exist_ok=True)
    target = directory / (key + ".json")
    if target.exists():
        return json.loads(target.read_bytes())
    contents = [
        {"type": "text", "text": INSTRUCTION},
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
            },
        },
    ]
    payload = dict(params, messages=[{"role": "user", "content": contents}])

    def changes(choice):
        return json.loads(choice["message"]["content"])["changes"]

    return cached_reply(target, payload, changes, timeout=185, attempts=5)


def observations(ref, rev):
    from scene_changes.storage import write_json

    ver = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    folder = WORK / "change-views" / ver
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (rev + ".json")
    if dest.exists():
        return json.loads(dest.read_bytes())
    seq = Sequence(rev)
    g = alignment(ref, rev)
    with (
        np.load(WORK / "dense-clouds" / (ref + ".npz")) as a,
        np.load(WORK / "dense-clouds" / (rev + ".npz")) as b,
    ):
        ri, vi, _ = correspondences(a["d"], b["d"])
        adjust = scene_adjust(a["k"][ri], transform(b["k"][vi], g))
        world = adjust @ g
        rp, rc = a["p"], a["c"]
    records = []
    try:
        frames = frames_for(seq, world)
        for start in range(0, len(frames), 2):
            group = frames[start : start + 2]
            views = []
            turns = []
            for i in group:
                pose = world @ seq.pose(i) @ seq.ec
                t = clockwise_turns(pose)
                turns.append(t)
                views.append(
                    (
                        np.rot90(old_image(rp, rc, pose, seq.kc), -t),
                        np.rot90(seq.color(i), -t),
                    )
                )
            for answer in query(views):
                j = answer["row"] - 1
                rect = np.array(answer["box"], float) / 1000
                if not 0 <= j < len(group) or np.any(rect[2:] <= rect[:2]):
                    continue
                corners = np.array([[rect[0], rect[1]], [rect[2], rect[3]]])
                for _ in range(turns[j]):
                    corners = np.column_stack((corners[:, 1], 1 - corners[:, 0]))
                records.append(
                    dict(
                        frame=group[j],
                        name=answer["name"].strip().lower() or "object",
                        rect=np.r_[corners.min(0), corners.max(0)].tolist(),
                    )
                )
    finally:
        seq.zip.close()
    write_json(dest, records, exclusive=True)
    return records
