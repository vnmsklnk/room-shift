"""Generate local validation ground truth from 3RScan and 3DSSG."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from eval.io import digest, store
from eval.matching import KINDS
from scene_changes.data import Sequence, pairs, project, transform
from scene_changes.paths import DATA, GRAPHS, ROOT, WORK
from scene_changes.storage import project_json

DEPTH_TOLERANCE = 0.05


def read(path):
    return json.loads(path.read_bytes())


def matrix(values):
    return np.asarray(values, float).reshape((4, 4), order="F")


@lru_cache(maxsize=8)
def meshes(scan):
    folder = DATA / scan
    groups = {r["id"]: r for r in read(folder / "semseg.v2.json")["segGroups"]}
    with (folder / "labels.instances.annotated.v2.ply").open("rb") as f:
        header = []
        section = None
        for line in f:
            fields = line.split()
            if fields[:1] == [b"element"]:
                section = fields[1]
                if section == b"vertex":
                    count = int(fields[2])
            if section == b"vertex" and fields[:1] == [b"property"]:
                header.append(fields[-1])
            if fields == [b"end_header"]:
                break
        columns = [header.index(k) for k in (b"x", b"y", b"z", b"objectId")]
        rows = np.loadtxt(f, usecols=columns, max_rows=count, ndmin=2)
    if len(rows) != count or not np.isfinite(rows).all():
        raise ValueError("Invalid annotated mesh")
    ids = rows[:, 3].astype(int)
    if set(ids) - {0} != set(groups) or not np.array_equal(ids, rows[:, 3]):
        raise ValueError(f"{scan}: mesh and semantic instance IDs disagree")
    return groups, {i: rows[ids == i, :3] for i in groups}


def visible_in_frame(world, inverse_pose, k, depth):
    cam = transform(world, inverse_pose)
    front = np.flatnonzero(cam[:, 2] > 0.001)
    uv = np.rint(project(cam[front], k)).astype(np.int64)
    x, y = uv.T
    valid = (x >= 0) & (y >= 0) & (x < depth.shape[1]) & (y < depth.shape[0])
    measured = depth[y[valid], x[valid]]
    indices = front[valid]
    return indices[
        (measured > 0)
        & np.isfinite(measured)
        & (measured >= cam[indices, 2] - DEPTH_TOLERANCE)
    ]


def visibility(scan, objects, to_scan):
    ids = sorted(objects)
    if not ids:
        return {}
    offsets = np.cumsum([0] + [len(objects[i]) for i in ids])
    if (np.diff(offsets) == 0).any():
        raise ValueError("Visibility requested for an instance without vertices")
    cloud = transform(np.vstack([objects[i] for i in ids]), to_scan)
    seen = np.zeros(len(cloud), dtype=bool)
    seq = Sequence(scan)
    try:
        # Sampling order only accelerates the union; all necessary frames are read.
        for residue in range(10):
            for frame in range(residue, seq.count, 10):
                active = np.flatnonzero(~seen)
                if not len(active):
                    break
                pose = seq.pose(frame) @ seq.ed
                if np.isfinite(pose).all() and abs(np.linalg.det(pose[:3, :3])) > 1e-8:
                    hit = visible_in_frame(
                        cloud[active], np.linalg.inv(pose), seq.kd, seq.depth(frame)
                    )
                    seen[active[hit]] = True
    finally:
        seq.zip.close()
    return {
        i: [int(seen[a:b].sum()), int(b - a)]
        for i, a, b in zip(ids, offsets, offsets[1:])
    }


def rotation_degrees(linear, symmetry):
    rot = Rotation.from_matrix(linear)
    if symmetry == 3:
        return float(np.degrees(np.arccos(np.clip(rot.as_matrix()[2, 2], -1, 1))))
    order = {0: 1, 1: 2, 2: 4}[symmetry]
    equivalent = Rotation.from_euler(
        "z", np.arange(order)[:, None] * 360 / order, degrees=True
    )
    return float(np.degrees((rot * equivalent).magnitude()).min())


def select_rigid(entries, global_pose, old, new):
    if len(entries) == 1:
        return entries[0]
    target = transform(new, global_pose)
    tree = cKDTree(target)

    def fit(entry):
        candidate = transform(old, global_pose @ matrix(entry["transform"]))
        return (
            tree.query(candidate)[0].mean() + cKDTree(candidate).query(target)[0].mean()
        ) / 2

    return min(entries, key=fit)


def build_pair(job):
    room, scan, out = job
    ref, rev = room["reference"], scan["reference"]
    labels, old = meshes(ref)
    later, new = meshes(rev)
    g = matrix(scan["transform"])
    boxes = {}
    for j, p in new.items():
        aligned = transform(p, g)
        lo, hi = aligned.min(0), aligned.max(0)
        if np.all(hi > lo):
            boxes[j] = [*lo.tolist(), *hi.tolist()]
    ambiguous = {
        e[k]
        for group in room["ambiguity"]
        for e in group
        for k in ("instance_source", "instance_target")
    }
    removed, deformed = set(scan["removed"]), set(scan["nonrigid"])
    entries = {}
    for e in scan["rigid"]:
        entries.setdefault((e["instance_reference"], e["instance_rescan"]), []).append(
            e
        )
    sources, targets = Counter(i for i, j in entries), Counter(j for i, j in entries)
    events = {k: [] for k in KINDS}
    for (i, j), options in sorted(entries.items()):
        if (
            i not in old
            or j not in boxes
            or i in ambiguous
            or j in ambiguous
            or i in removed
            or sources[i] != 1
            or targets[j] != 1
        ):
            continue
        entry = select_rigid(options, g, old[i], new[j])
        motion = g @ matrix(entry["transform"])
        center = np.asarray(labels[i]["obb"]["centroid"], float)
        shift = float(np.linalg.norm(transform(center, motion) - center))
        angle = rotation_degrees(motion[:3, :3], entry["symmetry"])
        if shift > 0.15 or angle > 20:
            events["moved"].append(dict(reference_id=i, revisit_id=j))
    absent = sorted(labels.keys() - later.keys())
    added = sorted(
        (later.keys() - labels.keys())
        & boxes.keys() - removed - targets.keys() - ambiguous - deformed
    )
    for k, i in visibility(rev, {i: old[i] for i in absent}, np.linalg.inv(g)).items():
        if 2 * i[0] >= i[1]:
            events["removed"].append(dict(reference_id=k))
    for k, i in visibility(ref, {i: new[i] for i in added}, g).items():
        if 2 * i[0] >= i[1]:
            events["added"].append(dict(revisit_id=k, gt_name=later[k].get("label")))
    path = f"pairs/{rev}.json"
    record = dict(
        reference=ref,
        revisit=rev,
        evaluable=dict.fromkeys(KINDS, True),
        reference_ids=sorted(labels),
        revisit_instances=[dict(revisit_id=j, bbox=boxes[j]) for j in sorted(boxes)],
        events=events,
    )
    store(out / path, record)
    return (
        dict(reference=ref, revisit=rev, file=path),
        {k: len(v) for k, v in events.items()},
        len(boxes),
        sum(bool(e["gt_name"]) for e in events["added"]),
    )


def build_changes(out, split, train_list, workers):
    meta = DATA / "3RScan.json"
    rooms = read(meta)
    subset = set(map(tuple, read(train_list))) if train_list else None
    jobs = [
        (r, s, out)
        for r in sorted(rooms, key=lambda r: r["reference"])
        if r["type"] == split
        for s in sorted(r["scans"], key=lambda s: s["reference"])
        if subset is None or (r["reference"], s["reference"]) in subset
    ]
    refs = {r["reference"] for r, _, _ in jobs}
    if (
        not jobs
        or (split == "validation" and (len(refs), len(jobs)) != (47, 110))
        or subset is not None
        and len(jobs) != len(subset)
    ):
        raise ValueError("Incomplete or invalid split")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pairs").mkdir(exist_ok=True)
    counts, records, box_count, named = Counter(), [], 0, 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record, c, b, n in pool.map(build_pair, jobs):
            counts.update(c)
            records.append(record)
            box_count += b
            named += n
    manifest = dict(
        format_version=2,
        dataset="3RScan",
        split=split,
        coordinate_frame="reference",
        units="m",
        bbox_layout=["xmin", "ymin", "zmin", "xmax", "ymax", "zmax"],
        source_metadata_sha256=digest(meta),
        evaluation_protocol_sha256=digest(ROOT / "eval/protocol.md"),
        reference_count=len(refs),
        pair_count=len(records),
        evaluable_pairs=dict.fromkeys(KINDS, len(records)),
        event_counts=dict(counts),
        revisit_box_count=box_count,
        added_with_gt_name=named,
        pairs=records,
    )
    h = hashlib.sha256()
    for row in records:
        h.update(bytes.fromhex(digest(out / row["file"])))
    manifest["gt_content_sha256"] = h.hexdigest()
    store(out / "manifest.json", manifest)
    print(f"Generated change ground truth for {len(records)} scan pairs.")


def build_graphs(output, scd_manifest):
    manifest = json.loads(scd_manifest.read_bytes())
    order = [(p["reference"], p["revisit"]) for p in manifest["pairs"]]
    if manifest["split"] != "validation" or sorted(order) != sorted(
        pairs("validation")
    ):
        raise ValueError("Validation roles or pairs differ")
    selected = {rev: True for _, rev in order}

    def project(filename, values):
        rows = project_json(
            GRAPHS / filename,
            f"[.scans[]|select($scans[.scan])|[.scan,{values}]]",
            scans=selected,
        )
        if sorted(s for s, _ in rows) != sorted(selected):
            raise ValueError(f"Missing or duplicate validation scans in {filename}")
        return dict(rows)

    nodes = project("objects.json", "[.objects[].id|tonumber]")
    edges = project(
        "relationships.json",
        "[.relationships[]|[(.[0]|tonumber),(.[1]|tonumber),.[3]]]",
    )
    (output / "pairs").mkdir(parents=True, exist_ok=True)
    records = []
    for ref, rev in order:
        ids = set(nodes[rev])
        triples = sorted(set(map(tuple, edges[rev])))
        if any(a not in ids or b not in ids for a, b, _ in triples):
            raise ValueError(f"Unknown relation endpoint in {rev}")
        file = f"pairs/{rev}.json"
        store(
            output / file,
            dict(reference=ref, revisit=rev, node_ids=sorted(ids), relations=triples),
        )
        records.append(
            dict(reference=ref, revisit=rev, file=file, sha256=digest(output / file))
        )
    store(
        output / "manifest.json",
        dict(
            format_version=1,
            split="validation",
            scd_manifest_sha256=digest(scd_manifest),
            pairs=records,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--part", choices=["all", "changes", "graphs"], default="all")
    parser.add_argument("--split", choices=["validation", "train"], default="validation")
    parser.add_argument("--train-list", type=Path, help="JSON array of training pairs")
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == WORK or not output.is_relative_to(WORK):
        parser.error("output must be a directory inside work/")
    if args.train_list and args.split != "train":
        parser.error("validation always uses the complete split")
    if args.split == "train" and args.part != "changes":
        parser.error("graph ground truth is built for validation")
    changes = output / "changes"
    if args.part != "graphs":
        build_changes(changes, args.split, args.train_list, args.jobs)
    if args.part != "changes":
        build_graphs(output / "graphs", changes / "manifest.json")


if __name__ == "__main__":
    main()
