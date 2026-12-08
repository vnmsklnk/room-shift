"""Find changes in RGB views paired with a rendering of the annotated-time RGB-D."""

import argparse
import base64
import hashlib
import json
import zipfile
from collections import defaultdict

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from scene_changes.data import (
    Sequence,
    alignment,
    clockwise_turns,
    project,
    reference,
    transform,
    unproject,
)
from scene_changes.features.clouds import split_pairs
from scene_changes.local_model import MODEL, cached_reply
from scene_changes.paths import WORK


def old_image(points, colors, pose, k):
    local = transform(points, np.linalg.inv(pose))
    uv = np.rint((project(local, k) + 0.5) / 3 - 0.5).astype(int)
    ok = (
        (local[:, 2] > 0.18)
        & (local[:, 2] < 7)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < 320)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < 180)
    )
    pix = uv[ok, 0] + 320 * uv[ok, 1]
    z = local[ok, 2]
    depth = np.full(180 * 320, np.inf)
    np.minimum.at(depth, pix, z)
    front = z <= depth[pix] + 1e-6
    image = np.zeros((180 * 320, 3), np.uint8)
    image[pix[front]] = colors[ok][front]
    holes = ~np.isfinite(depth.reshape(180, 320))
    if holes.all():
        return np.full((180, 320, 3), 100, np.uint8)
    distances, idx = distance_transform_edt(holes, return_indices=True)
    im = image.reshape(180, 320, 3)[tuple(idx)]
    im[distances > 5] = 105
    return im


def eligible_views(seq, frames, a, mesh_tree):
    choices = []
    for frame in frames:
        depth = seq.depth(frame)[::4, ::4]
        y, x = np.where((depth > 0.18) & (depth < 6))
        local = unproject(np.column_stack((x * 4, y * 4)), depth[y, x], seq.kd)
        world = transform(local, a @ seq.pose(frame) @ seq.ed)
        d, _ = mesh_tree.query(world, distance_upper_bound=0.08)
        uv = np.floor((project(local, seq.kc) + 0.5) / 3).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < 320) & (uv[:, 1] >= 0) & (uv[:, 1] < 180)
        novelty = np.zeros((180, 320), np.uint8)
        valid = ok & (d > 0.065)
        novelty[uv[valid, 1], uv[valid, 0]] = 1
        novelty = cv2.dilate(novelty, np.ones((5, 5), np.uint8))
        cells = np.floor(world[valid] / 0.15).astype(np.int32)
        codes = set(
            (cells[:, 0].astype(np.int64) * 100003 + cells[:, 1]) * 100003 + cells[:, 2]
        )
        choices.append((frame, codes, novelty))
    chosen = []
    covered = set()
    for _ in range(min(14, len(choices))):
        k = max(
            range(len(choices)),
            key=lambda i: len(choices[i][1] - covered) + 0.16 * len(choices[i][1]),
        )
        frame, cells, novelty = choices.pop(k)
        covered.update(cells)
        chosen.append((frame, novelty))
    return chosen


def mark_masks(rgb, novelty, observations):
    h, w = novelty.shape
    ranked = []
    for index, name, score, mask in observations:
        area = mask.sum() / (h * w)
        if not 0.003 < area < 0.74:
            continue
        changed = novelty[mask].mean()
        priority = (
            0.46 * changed
            + 0.22 * min(1, np.sqrt(area / 0.08))
            + 0.12 * score
            + 0.12 * (name != "object")
        )
        ranked.append((priority, index, name, mask))
    picked = []
    for priority, index, name, mask in sorted(ranked, key=lambda r: -r[0]):
        if any(
            (p & mask).sum() > 0.72 * min(p.sum(), mask.sum())
            and max(p.sum(), mask.sum()) < 3 * min(p.sum(), mask.sum())
            for _, _, p in picked
        ):
            continue
        picked.append((index, name, mask))
        if len(picked) >= 15:
            break
    im = cv2.resize(rgb, (w, h)).copy()
    for i, (_, _, mask) in enumerate(picked):
        m = mask.astype(np.uint8)
        y, x = np.unravel_index(
            cv2.distanceTransform(m, cv2.DIST_L2, 3).argmax(), m.shape
        )
        contours = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        color = (30, 230, 240) if i % 2 == 0 else (240, 210, 65)
        cv2.drawContours(im, contours, -1, color, 1)
        cv2.rectangle(
            im,
            (max(0, x - 6), max(0, y - 8)),
            (min(w - 1, x + 8), min(h - 1, y + 4)),
            (35, 35, 35),
            -1,
        )
        cv2.putText(
            im,
            str(i + 1),
            (x - 5, y + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return im, picked


INSTRUCTION = """Compare the indoor scene at two times. Each row is a different viewpoint. LEFT is an RGB-D rendering of the earlier room from the same camera pose; grey holes mean that part was not observed. RIGHT is the later photograph, with numbered object regions. List regions on the RIGHT that depict a distinct object that is new at this location or has visibly moved or rotated relative to the earlier room. If the earlier view mainly has a grey hole in that location, include clearly identifiable standalone items there. Do not select mere parts of a larger item, random surfaces, or regions already occupied by the same object. Include small objects. Region numbers are local to each row. Give the row, the region number, and one plain English category name for each selected object. Empty results are allowed."""


def complete_items(choice):
    """Keep complete JSON items when generation reaches the token limit."""
    content = choice["message"]["content"]
    if choice.get("finish_reason") != "length":
        return json.loads(content)["items"]
    try:
        return json.loads(content)["items"]
    except json.JSONDecodeError:
        pass
    start = content.find("[")
    if start < 0:
        raise ValueError("Incomplete response has no items array")
    remaining = content[start + 1 :].lstrip()
    decoder = json.JSONDecoder()
    selected = []
    while remaining.startswith("{"):
        try:
            item, end = decoder.raw_decode(remaining)
        except json.JSONDecodeError:
            break
        if not (
            isinstance(item, dict)
            and type(item.get("row")) is int
            and type(item.get("region")) is int
            and isinstance(item.get("name"), str)
        ):
            raise ValueError("Invalid completed item")
        selected.append(item)
        remaining = remaining[end:].lstrip()
        if not remaining.startswith(","):
            break
        remaining = remaining[1:].lstrip()
    if not selected:
        raise ValueError("No complete items before the response cutoff")
    return selected


def ask_rows(images):
    rows = []
    for i, (before, after) in enumerate(images):
        canvas = np.hstack((before, after))
        cv2.putText(
            canvas,
            f"Row {i + 1}",
            (3, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
        )
        cv2.putText(
            canvas,
            f"Row {i + 1}",
            (3, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )
        rows.append(canvas)
    board = np.vstack(rows)
    _, jpg = cv2.imencode(".jpg", board, [cv2.IMWRITE_JPEG_QUALITY, 90])
    spec = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "row": {"type": "integer"},
                        "region": {"type": "integer"},
                        "name": {"type": "string"},
                    },
                    "required": ["row", "region", "name"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }
    params = dict(
        model=MODEL,
        temperature=0,
        top_p=1,
        seed=2026,
        max_tokens=650,
        chat_template_kwargs={"enable_thinking": False},
        structured_outputs={"json": spec},
    )
    key = hashlib.sha256(
        jpg.tobytes()
        + INSTRUCTION.encode()
        + json.dumps(params, sort_keys=True).encode()
    ).hexdigest()
    directory = WORK / "view-decisions-complete"
    directory.mkdir(exist_ok=True)
    dest = directory / (key + ".json")
    if dest.exists():
        return json.loads(dest.read_text())
    url = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
    data = dict(
        params,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": INSTRUCTION},
                ],
            }
        ],
    )
    return cached_reply(dest, data, complete_items, timeout=600)


def create(pair):
    ref, rev = pair
    directory = WORK / "sam-hints-complete"
    directory.mkdir(exist_ok=True)
    output = directory / f"{rev}.zip"
    if output.exists():
        return
    cv2.setNumThreads(1)
    seq = Sequence(rev)
    a = alignment(ref, rev)
    _, mesh, _ = reference(ref)
    with np.load(WORK / "dense-clouds" / f"{ref}.npz") as r:
        rp, rc = r["p"], r["c"]
    images = []
    mappings = []
    with zipfile.ZipFile(WORK / "sam-focus" / f"{rev}.zip") as z:
        records = defaultdict(list)
        meta = json.loads(z.read("masks.json"))
        for index, (frame, name, score, shape) in enumerate(meta):
            records[frame].append((index, name, score, shape))
        for frame, novelty in eligible_views(seq, sorted(records), a, cKDTree(mesh)):
            observations = [
                (
                    i,
                    n,
                    s,
                    np.unpackbits(
                        np.frombuffer(z.read(str(i)), np.uint8), count=np.prod(shape)
                    )
                    .reshape(shape)
                    .astype(bool),
                )
                for i, n, s, shape in records[frame]
            ]
            pose = a @ seq.pose(frame) @ seq.ec
            before = old_image(rp, rc, pose, seq.kc)
            turns = clockwise_turns(pose)
            # Apply annotation after rotation so numbers stay upright.
            before = np.rot90(before, -turns)
            rgb = np.rot90(seq.color(frame), -turns)
            observations = [
                (i, n, s, np.rot90(m, -turns)) for i, n, s, m in observations
            ]
            after, picked = mark_masks(rgb, np.rot90(novelty, -turns), observations)

            def panel(im):
                h, w = im.shape[:2]
                ratio = min(280 / w, 370 / h)
                small = cv2.resize(im, (round(w * ratio), round(h * ratio)))
                out = np.full((370, 280, 3), 43, np.uint8)
                y, x = (370 - small.shape[0]) // 2, (280 - small.shape[1]) // 2
                out[y : y + small.shape[0], x : x + small.shape[1]] = small
                return out

            images.append((panel(before), panel(after)))
            mappings.append([i for i, _, _ in picked])
        selected = {}
        for start in range(0, len(images), 4):
            chunk = images[start : start + 4]
            for item in ask_rows(chunk):
                row = item["row"] - 1
                region = item["region"] - 1
                if (
                    0 <= row < len(chunk)
                    and 0 <= region < len(mappings[start + row])
                    and item["name"].strip()
                ):
                    selected[mappings[start + row][region]] = (
                        item["name"].strip().lower()
                    )
        tmp = output.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
            new = []
            for old, name in sorted(selected.items()):
                frame, _, score, shape = meta[old]
                out.writestr(str(len(new)), z.read(str(old)))
                new.append((frame, name, score, shape))
            out.writestr("masks.json", json.dumps(new))
        tmp.replace(output)
    seq.zip.close()
    print(rev, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["train", "validation"], default="validation"
    )
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--pair", nargs=2)
    args = parser.parse_args()
    pairs = [args.pair] if args.pair else split_pairs(args.split)
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(args.jobs) as pool:
        list(
            pool.map(
                create,
                [p for p in pairs if (WORK / "sam-focus" / f"{p[1]}.zip").exists()],
            )
        )
