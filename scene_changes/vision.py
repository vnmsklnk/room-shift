"""Compare the same 3-D region in measured RGB views using a frozen vision-language model."""

import base64
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from scene_changes.data import Sequence, clockwise_turns, project, transform
from scene_changes.local_model import MODEL, cached_reply
from scene_changes.paths import WORK

SIDE = 184


@dataclass
class View:
    frame: int
    score: float
    rect: np.ndarray
    direction: np.ndarray
    turns: int


class Views:
    def __init__(self, scan, world):
        self.seq = Sequence(scan)
        self.frames = []
        for i in self.seq.frames(3, 120):
            pose = world @ self.seq.pose(i)
            if np.isfinite(pose).all():
                self.frames.append(
                    (
                        i,
                        np.linalg.inv(pose @ self.seq.ec),
                        np.linalg.inv(pose @ self.seq.ed),
                        self.seq.depth(i),
                    )
                )

    @lru_cache(maxsize=32)
    def rgb(self, frame):
        return self.seq.color(frame)

    def options(self, box, empty=False):
        lo, hi = box[:3], box[3:]
        center = (lo + hi) / 2
        corners = np.array(np.meshgrid(*zip(lo, hi))).reshape(3, -1).T
        height, width = self.seq.rgb_shape
        result = []
        for i, camera, depth_pose, depth in self.frames:
            xyz = transform(corners, camera)
            if xyz[:, 2].min() < 0.15:
                continue
            uv = project(xyz, self.seq.kc)
            low, high = uv.min(0), uv.max(0)
            pixels = np.maximum(
                0, np.minimum([width - 1, height - 1], high) - np.maximum(0, low)
            )
            if pixels.min() < 8:
                continue
            area = pixels.prod()
            fraction = area / max(1.0, np.prod(high - low))
            uv_depth = project(transform(corners, depth_pose), self.seq.kd)
            a, b = uv_depth.min(0), uv_depth.max(0)
            x, y = np.linspace(a + 0.15 * (b - a), b - 0.15 * (b - a), 7).T
            x = np.rint(x).astype(int).clip(0, depth.shape[1] - 1)
            y = np.rint(y).astype(int).clip(0, depth.shape[0] - 1)
            z = depth[np.ix_(y, x)]
            ok = z > 0.18
            if ok.sum() < 3:
                continue
            seen = z[ok] >= xyz[:, 2].min() - 0.09
            if not empty:
                seen &= z[ok] <= xyz[:, 2].max() + 0.12
            visible = seen.mean()
            if visible < 0.09:
                continue
            viewpoint = -camera[:3, :3].T @ camera[:3, 3] - center
            direction = viewpoint / max(1e-8, np.linalg.norm(viewpoint))
            score = (
                min(1.0, np.sqrt(area) / 235)
                * fraction
                * (0.20 + 0.80 * visible)
                * min(1.0, ok.mean() * 1.8)
            )
            result.append(
                View(
                    int(i),
                    score,
                    np.r_[low, high],
                    direction,
                    clockwise_turns(np.linalg.inv(camera)),
                )
            )
        return result

    def choose(self, box, empty=False, like=None, avoid=None):
        opts = self.options(box, empty)

        def score(v):
            value = v.score
            if like is not None:
                value *= 0.42 + 0.58 * max(0.0, np.dot(like.direction, v.direction))
            if avoid is not None:
                value *= 0.12 + 0.88 * min(
                    1.0, (1 - np.dot(avoid.direction, v.direction)) / 0.34
                )
            return value

        return max(opts, key=score, default=None)

    def crop(self, view):
        if view is None:
            out = np.full((SIDE, SIDE, 3), 45, np.uint8)
            cv2.putText(
                out,
                "No view",
                (41, 98),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            return out
        im = self.rgb(view.frame)
        lo, hi = view.rect[:2], view.rect[2:]
        mid = (lo + hi) / 2
        span = np.maximum(hi - lo, 55)
        lo2 = np.maximum(0, np.floor(mid - span * 0.76)).astype(int)
        hi2 = np.minimum(im.shape[1::-1], np.ceil(mid + span * 0.76)).astype(int)
        crop = im[lo2[1] : hi2[1], lo2[0] : hi2[0]].copy()
        cv2.rectangle(
            crop,
            tuple(np.rint(lo - lo2).astype(int)),
            tuple(np.rint(hi - lo2).astype(int)),
            (50, 150, 255),
            max(1, int(max(crop.shape[:2]) / 170)),
        )
        crop = np.rot90(crop, -view.turns)
        h, w = crop.shape[:2]
        scale = SIDE / max(h, w)
        small = cv2.resize(
            crop,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        out = np.full((SIDE, SIDE, 3), 39, np.uint8)
        y, x = (SIDE - small.shape[0]) // 2, (SIDE - small.shape[1]) // 2
        out[y : y + small.shape[0], x : x + small.shape[1]] = small
        return out

    def close(self):
        self.rgb.cache_clear()
        self.seq.zip.close()


ADDITION = """Each numbered row shows one proposed object, bounded by the orange box. Columns show the same 3D location BEFORE, AFTER, and AFTER from a second view. Judge the central object itself. Use new if a distinct coherent object is visible after and was absent, or that location had no usable before view. Use same if the same object is already visible there before. Use part if the box encloses an arbitrary fragment of a larger item, background, or a mixture of objects with no central object. Use unsure if the comparison is ambiguous. Name the central object in plain English. Ignore changes in lighting, camera angle, visibility of outlines and image scale."""
REFERENCE = """Each numbered row concerns the named reference object in column BEFORE. The next column shows its ORIGINAL location in the later scan. Columns A and B show possible NEW locations in the later scan. Identify the same object by its appearance, shape, colour and surroundings. Choose same if it stayed in the original place; choose A or B if the best corresponding object moved to that location. Choose rotated if the object is visibly displaced or rotated but is still inside the original box and neither alternative is better. Choose removed if the old location is visibly empty of the item and neither alternative depicts it. Choose unsure for insufficient visibility or ambiguous identity. A partly occluded object can still be present. Layout and viewing direction can differ between crops."""


def ask(images, headings, prompt, descriptions, states):
    header = np.full((30, SIDE * len(headings) + 32, 3), 32, np.uint8)
    for i, heading in enumerate(headings):
        cv2.putText(
            header,
            heading,
            (34 + i * SIDE, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (242, 242, 242),
            1,
            cv2.LINE_AA,
        )
    rows = [header]
    for i, parts in enumerate(images):
        number = np.full((SIDE, 32, 3), 32, np.uint8)
        cv2.putText(
            number,
            str(i + 1),
            (6, SIDE // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        rows.append(np.hstack([number, *parts]))
    ok, jpeg = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 87])
    if not ok:
        raise ValueError("Cannot encode RGB views")
    text = (
        prompt
        + " Return one entry per row in order. Row descriptions: "
        + json.dumps(descriptions)
    )
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "minItems": len(rows) - 1,
                "maxItems": len(rows) - 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "state": {"type": "string", "enum": states},
                        "name": {"type": "string"},
                    },
                    "required": ["state", "name"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["rows"],
        "additionalProperties": False,
    }
    params = dict(
        model=MODEL,
        temperature=0,
        top_p=1,
        seed=2026,
        max_tokens=400,
        structured_outputs={"json": schema},
        chat_template_kwargs={"enable_thinking": False},
    )
    digest = hashlib.sha256(
        jpeg.tobytes() + text.encode() + json.dumps(params, sort_keys=True).encode()
    ).hexdigest()
    directory = WORK / "visual-decisions"
    directory.mkdir(exist_ok=True)
    file = directory / f"{digest}.json"
    if file.exists():
        return json.loads(file.read_text())
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    data = dict(
        params,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": text},
                ],
            }
        ],
    )

    def decisions(choice):
        rows = json.loads(choice["message"]["content"])["rows"]
        if len(rows) != len(images) or any(row["state"] not in states for row in rows):
            raise ValueError("Unexpected number or format of visual decisions")
        return rows

    return cached_reply(file, data, decisions, timeout=140)


def check_additions(before, after, ranked):
    decisions = []
    for start in range(0, len(ranked), 5):
        rows = ranked[start : start + 5]
        images = []
        for _, box, _ in rows:
            v = after.choose(box)
            second = after.choose(box, avoid=v)
            old = before.choose(box, empty=True, like=v)
            images.append([before.crop(old), after.crop(v), after.crop(second)])
        decisions.extend(
            ask(
                images,
                ["BEFORE", "AFTER", "AFTER 2"],
                ADDITION,
                ["candidate"] * len(rows),
                ["new", "same", "part", "unsure"],
            )
        )
    return decisions


def check_reference(before, after, rows):
    decisions = []
    for start in range(0, len(rows), 5):
        group = rows[start : start + 5]
        images = []
        for obj, choices in group:
            old = before.choose(obj.box)
            now = after.choose(obj.box, empty=True, like=old)
            images.append(
                [before.crop(old), after.crop(now)]
                + [
                    after.crop(
                        after.choose(choices[j][1]) if j < len(choices) else None
                    )
                    for j in range(2)
                ]
            )
        decisions.extend(
            ask(
                images,
                ["BEFORE", "ORIGINAL NOW", "A", "B"],
                REFERENCE,
                [obj.name for obj, _ in group],
                ["same", "A", "B", "rotated", "removed", "unsure"],
            )
        )
    return decisions
