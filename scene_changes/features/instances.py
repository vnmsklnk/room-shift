"""Build the pair-local measurements for the change classifier using role-checked inputs."""

import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from scene_changes.data import STATIC, alignment, pairs, transform
from scene_changes.features.cache import path_for, read, save
from scene_changes.features.gallery_match import compare
from scene_changes.features.ground_decisions import describe_ground
from scene_changes.features.ground_masks import pack as pack_ground
from scene_changes.features.grounded_instances import build as ground_instances
from scene_changes.features.multiview_instances import instances
from scene_changes.features.object_gallery import prepare as gallery_inputs
from scene_changes.features.observed_scene import overlaps
from scene_changes.features.proposals import GENERIC, bbox
from scene_changes.features.rigid_fit import estimate
from scene_changes.features.space_instances import measure
from scene_changes.features.surface_match import surfaces
from scene_changes.paths import WORK
from scene_changes.scd.change_candidates import extract_pair


def revisit_instances(rev, g, scene):
    # Only the later mask extents, their class names, and overlap with earlier tracking
    # nominations are required by the 3-D matcher.
    obs = instances(rev, ("sam", "sam-focus", "sam-multi", "sam-ground"))
    with np.load(WORK / "dense-clouds" / (rev + ".npz")) as file:
        points = transform(file["p"], g)
    candidates = scene["candidates"]
    boxes = np.array([p["box"] for p in candidates]).reshape(-1, 6)
    result = []
    for p in obs:
        b = bbox(points[np.asarray(p["points"], int)], 0.008, 0.014)
        name = p["name"]
        if name in STATIC | GENERIC | {"personal item", "object", "region", ""}:
            ov = overlaps(b, boxes)
            if ov.max(initial=0.0) > 0.20:
                q = candidates[ov.argmax()]
                name = q.get("ray_name") or q.get("name") or name
        result.append(dict(box=b.tolist(), name=name))
    return dict(candidates=result)


def pack_cloud(scan):
    folder = WORK / "space-clouds"
    folder.mkdir(exist_ok=True)
    target = folder / (scan + ".npz")
    if target.exists():
        return
    with (
        np.load(WORK / "dense-clouds" / (scan + ".npz")) as f,
        tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp,
    ):
        np.savez_compressed(tmp, xyz=f["p"], rgb=f["c"][:, ::-1])
    os.replace(tmp.name, target)


def build(stage, ref, rev):
    cv2.setNumThreads(1)
    g = alignment(ref, rev)
    if stage == "ground":
        pack_cloud(ref)
        pack_cloud(rev)
        pack_ground(ref, rev)
        return
    fn = path_for("candidates", ref, rev)
    if stage == "gallery":
        if not fn.exists():
            raw = extract_pair(ref, rev)
            surface = surfaces(ref, rev, raw)
            poses = estimate(ref, rev, surface)
            ground = ground_instances(ref, rev, surface)
            save(fn, dict(raw=raw, surface=surface, poses=poses, ground=ground))
        data = read(fn)
        gallery_inputs(ref, rev, data["surface"], data["ground"], data["poses"])
        return
    target = path_for("scene", ref, rev)
    if stage == "scene":
        if not target.exists():
            d = read(fn)
            ground = describe_ground(d["ground"], d["raw"])
            scene = compare(ref, rev, d["surface"], ground, d["poses"])
            save(target, scene)
        return
    target_out = path_for("measured", ref, rev)
    if target_out.exists():
        return
    scene = read(target)
    data = read(fn)
    sg = revisit_instances(rev, g, scene)
    space = measure(ref, rev, scene, sg, {})
    context = json.loads((WORK / "reference-graphs" / (ref + ".json")).read_bytes())
    # Everything retained here is measured before event selection, within this one directed pair.
    save(
        target_out,
        dict(
            reference=ref,
            revisit=rev,
            raw=dict(candidates=data["raw"]["candidates"]),
            scene=dict(objects=scene["objects"]),
            space=space,
            graph=context,
        ),
    )


def job(task):
    stage, ref, rev = task
    build(stage, ref, rev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["ground", "gallery", "scene", "measure"])
    parser.add_argument("--pair", nargs=2)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    ps = [args.pair] if args.pair else pairs("validation")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, _ in enumerate(pool.map(job, [(args.stage, r, v) for r, v in ps])):
            print(i + 1, flush=True)
