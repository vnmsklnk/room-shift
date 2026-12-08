"""Fuse masks using the surfaces visible to both observations and reject inconsistent 3-D points."""

import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from scene_changes.data import STATIC, Sequence, project, transform
from scene_changes.features.appearance import same_class
from scene_changes.features.observed_scene import overlaps
from scene_changes.features.proposals import GENERIC, bbox, components
from scene_changes.paths import WORK
from scene_changes.storage import write_json


def observations(scan, points, dirs):
    archives = []
    frames = defaultdict(list)
    seq = Sequence(scan)
    result = []
    visible = {}
    try:
        for name in dirs:
            path = WORK / name / (scan + ".zip")
            z = zipfile.ZipFile(path)
            archives.append(z)
            for k, (i, label, confidence, shape) in enumerate(
                json.loads(z.read("masks.json"))
            ):
                frames[i].append((z, k, label, confidence, shape, name))
        for i, rs in sorted(frames.items()):
            pose = seq.pose(i)
            if not np.isfinite(pose).all():
                continue
            local = transform(points, np.linalg.inv(pose @ seq.ed))
            front = np.flatnonzero((local[:, 2] > 0.14) & (local[:, 2] < 7))
            uv = np.rint(project(local[front], seq.kd)).astype(int)
            depth = seq.depth(i)
            ok = np.all((uv >= 0) & (uv < depth.shape[::-1]), axis=1)
            j = front[ok]
            uv = uv[ok]
            z = depth[uv[:, 1], uv[:, 0]]
            supported = (z > 0.10) & (abs(local[j, 2] - z) < 0.043 + 0.008 * z)
            j = j[supported]
            uv = np.floor(
                (
                    project(transform(points[j], np.linalg.inv(pose @ seq.ec)), seq.kc)
                    + 0.5
                )
                / 3
            ).astype(int)
            w, h = seq.rgb_shape[1] // 3, seq.rgb_shape[0] // 3
            ok = np.all((uv >= 0) & (uv < [w, h]), axis=1)
            j, uv = j[ok], uv[ok]
            vis = np.zeros(len(points), bool)
            vis[j] = True
            visible[i] = vis
            if len(j) < 10:
                continue
            frame_masks = []
            for z, k, label, cf, shape, source in rs:
                if label in STATIC:
                    continue
                mask = np.unpackbits(
                    np.frombuffer(z.read(str(k)), np.uint8), count=np.prod(shape)
                ).reshape(shape)
                sel = j[mask[uv[:, 1], uv[:, 0]].astype(bool)]
                if len(sel) < 12 or len(sel) > 33000:
                    continue
                groups = components(points[sel], 0.068)
                if not groups or len(groups[0]) < max(10, 0.31 * len(sel)):
                    continue
                idx = sel[groups[0]]
                frac = len(idx) / len(sel)
                b = bbox(points[idx], 0.012, 0.013)
                size = np.sort(b[3:] - b[:3])
                if size[1] < 0.040 or size[-1] > 4.4:
                    continue
                frame_masks.append(
                    dict(
                        i=i,
                        idx=idx,
                        b=b,
                        labels={label},
                        name=label,
                        cf=cf,
                        part=frac,
                        ground=source == "sam-ground",
                        semantic=source not in ("sam-focus", "sam-hints-complete")
                        or label != "object",
                    )
                )
            # De-duplicate prompts from the same observation, retaining the specific category.
            keep = []
            for m in sorted(
                frame_masks,
                key=lambda m: (
                    -(
                        float(m["ground"]) * 0.15
                        + 0.72 * m["cf"]
                        + 0.13 * m["part"]
                        + 0.14
                        * (m["name"] not in GENERIC | {"object", "personal item"})
                    )
                ),
            ):
                boxes = np.asarray([q["b"] for q in keep]).reshape(-1, 6)
                ov = overlaps(m["b"], boxes)
                merged = False
                for ix in np.flatnonzero(ov > 0.57):
                    q = keep[ix]
                    shared = np.intersect1d(q["idx"], m["idx"], assume_unique=True).size
                    if shared > 0.71 * min(len(q["idx"]), len(m["idx"])):
                        q["ground"] |= m["ground"]
                        q["labels"].update(m["labels"])
                        merged = True
                        break
                if not merged:
                    keep.append(m)
            result.extend(keep)
    finally:
        seq.zip.close()
        for z in archives:
            z.close()
    return result, visible


def fuse(points, obs, visibility):
    tracks = []
    boxlist = []
    # Start with larger well supported masks to anchor the full-object extent.
    for m in sorted(obs, key=lambda m: -np.sqrt(len(m["idx"])) * (0.7 + 0.3 * m["cf"])):
        j = m["idx"]
        vis = visibility[m["i"]]
        bounds = np.asarray(boxlist).reshape(-1, 6)
        overlap = overlaps(m["b"], bounds)
        best = None
        score = 0.42
        for k in np.flatnonzero(overlap > 0.029):
            tr = tracks[k]
            old = tr["indices"]
            common = np.count_nonzero(tr["mask"][j])
            a = vis[old].sum()
            b = max((visibility[o["i"]][j].sum() for o in tr["anchors"]), default=0)
            if not a or not b:
                mutual = 0.0
            else:
                mutual = min(1.0, 2.0 * common / (a + b))
            agree = bool(tr["labels"] & m["labels"]) or same_class(
                m["name"], tr["labels"]
            )
            ova = overlap[k]
            quality = 0.78 * mutual + 0.13 * ova + 0.09 * agree
            if (
                ova > 0.46
                and agree
                and min(a, b) < max(16, 0.13 * min(len(j), len(old)))
            ):
                quality = max(quality, 0.35 + 0.32 * ova)
            if m["i"] in tr["frames"] and common < 0.7 * min(len(j), a):
                continue
            if quality > score:
                best = k
                score = quality
        if best is None:
            membership = np.zeros(len(points), bool)
            membership[j] = True
            tracks.append(
                dict(
                    mask=membership,
                    indices=j,
                    frames={m["i"]},
                    labels=set(m["labels"]),
                    anchors=[m],
                    members=[m],
                )
            )
            boxlist.append(m["b"])
            continue
        tr = tracks[best]
        tr["mask"][j] = True
        tr["indices"] = np.flatnonzero(tr["mask"])
        tr["members"].append(m)
        tr["frames"].add(m["i"])
        tr["labels"].update(m["labels"])
        if len(tr["anchors"]) < 3 and m["i"] not in [a["i"] for a in tr["anchors"]]:
            tr["anchors"].append(m)
        boxlist[best] = bbox(points[tr["indices"]], 0.01, 0.016)
    return tracks


def summarize(points, tr):
    candidates = []
    for group in tr:
        js = np.sort(group["indices"])
        members = group["members"]
        byframe = defaultdict(list)
        votes = Counter()
        for m in members:
            byframe[m["i"]].append(m)
            votes[m["name"]] += m["cf"] * np.sqrt(len(m["idx"]))
        name = max(
            votes,
            key=lambda n: (n not in GENERIC | {"object", "personal item"}, votes[n]),
        )
        participation = np.zeros(len(js), int)
        exposure = np.zeros(len(js), int)
        good_by_view = []
        for i, ms in byframe.items():
            idx = np.unique(np.concatenate([m["idx"] for m in ms]))
            loc = np.searchsorted(js, idx)
            participation[loc] += 1
            exposure += group["visibility"][i][js]
            good_by_view.append(max(ms, key=lambda m: len(m["idx"]))["b"])
        support = participation / np.maximum(exposure, 1)
        valid = js[support >= 0.47]
        if len(valid) < 12:
            continue
        comps = components(points[valid], 0.074)
        valid = (
            valid[comps[0]] if comps and len(comps[0]) >= 0.55 * len(valid) else valid
        )
        body = bbox(points[valid], 0.008, 0.014)
        tight = bbox(points[valid], 0.025, 0.012)
        loose = bbox(points[js], 0.003, 0.022)
        size = np.sort(body[3:] - body[:3])
        if size[1] < 0.04 or size[2] > 4.2:
            continue
        ov = overlaps(body, np.asarray(good_by_view))
        count = len(byframe)
        max_area = max(len(m["idx"]) for m in members)
        coherent = float(support.mean())
        candidates.append(
            dict(
                box=body.tolist(),
                tight=tight.tolist(),
                loose=loose.tolist(),
                name=name,
                views=count,
                n=len(valid),
                conf=float(max(m["cf"] for m in members)),
                coherence=coherent,
                multi=float(np.mean(participation >= 2)),
                agreement=float(ov.mean()),
                best_view=float(ov.max()),
                part=float(np.mean([m["part"] for m in members])),
                coverage=max_area / len(js),
                ground=sum(any(m["ground"] for m in ms) for ms in byframe.values()),
                points=valid,
            )
        )
    return candidates


def instances(scan, dirs):
    cv2.setNumThreads(1)
    h = hashlib.sha256(Path(__file__).read_bytes())
    for d in dirs:
        h.update((WORK / d / (scan + ".zip")).read_bytes())
    folder = WORK / "multiview-segments" / h.hexdigest()[:16]
    file = folder / (scan + ".json")
    if file.exists():
        return json.loads(file.read_bytes())
    points = np.load(WORK / "dense-clouds" / (scan + ".npz"))["p"]
    obs, vis = observations(scan, points, dirs)
    tr = fuse(points, obs, vis)
    for t in tr:
        t["visibility"] = vis
    rows = summarize(points, tr)
    for row in rows:
        row["points"] = row["points"].tolist()
    folder.mkdir(exist_ok=True, parents=True)
    write_json(file, rows, exclusive=True)
    return rows
