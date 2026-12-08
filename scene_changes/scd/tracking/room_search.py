"""Search the later room for each annotated reference instance, then identify unclaimed items."""

from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import STATIC, alignment, reference, transform
from scene_changes.features.appearance import (
    TokenCloud,
    bounded,
    load_pair,
    normalized,
    same_class,
)
from scene_changes.features.frame_flow import lift
from scene_changes.features.proposals import (
    GENERIC,
    bbox,
    fuse_masks,
    iou,
    residual_proposals,
)
from scene_changes.geometry import correspondences, free_space, scene_adjust, sift_poses
from scene_changes.paths import ROOT, WORK
from scene_changes.scd.tracking.flow_decisions import motion_evidence
from scene_changes.scd.tracking.visual_inventory import match_rows, new_rows
from scene_changes.storage import file_hash
from scene_changes.vision import Views


def detect(ref, rev):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(2026)
    a = alignment(ref, rev)
    names, mesh, ids = reference(ref)
    with (
        np.load(WORK / "dense-clouds" / f"{ref}.npz") as r,
        np.load(WORK / "dense-clouds" / f"{rev}.npz") as v,
    ):
        rk, vk = r["k"], transform(v["k"], a)
        ri, vi, dd = correspondences(r["d"], v["d"])
        adjust = scene_adjust(rk[ri], vk[vi])
        vp = transform(v["p"], adjust @ a)
        vk = transform(vk, adjust)
        tree_old = cKDTree(r["p"])
    rt, rf, vt, vf = load_pair(ref, rev, adjust @ a)
    old, target = TokenCloud(rt, rf), TokenCloud(vt, vf)
    mt, vtree = cKDTree(mesh), cKDTree(vp)

    def owners(p, tol):
        d, k = mt.query(p)
        return np.where(d < tol, ids[k], -1)

    key_owner = owners(rk[ri], 0.067)
    token_owner = owners(rt, 0.065)
    tracks = lift(ref, rev, a, adjust, mesh, ids)
    sample = np.concatenate([bounded(np.where(ids == oid)[0], 600) for oid in names])
    sample_xyz = mesh[sample]
    observed = free_space(rev, sample_xyz, adjust @ a)
    distances = vtree.query(sample_xyz)[0]
    boxes = {
        oid: bbox(mesh[ids == oid], pad=0.005)
        for oid in names
        if (ids == oid).sum() >= 4
    }
    d, k = mt.query(vp)
    free = free_space(ref, vp, np.eye(4))
    changed = (d > 0.075) & ((tree_old.query(vp)[0] > 0.065) | free)
    props = fuse_masks(rev, adjust @ a, vp)
    props.extend(residual_proposals(vp, changed, free))
    _, near_token = target.tree.query(vp)
    signatures = [
        normalized(vf[np.unique(near_token[item.ids])].mean(0)) for item in props
    ]
    before, after = Views(ref, np.eye(4)), Views(rev, adjust @ a)
    rows = []
    states = {}
    for oid, box in boxes.items():
        name = names[oid]
        if name in STATIC:
            continue
        ii = ids[sample] == oid
        vacancy = observed[ii].mean()
        near = (distances[ii] < 0.07).mean()
        jj = token_owner == oid
        appearance = target.supports(rt[jj], rf[jj]).mean() if jj.any() else near
        part = bounded(mesh[ids == oid], 700)
        obj = SimpleNamespace(
            oid=oid,
            name=name,
            box=box,
            mesh=part,
            free=vacancy,
            near=near,
            visual=appearance,
        )
        flow = motion_evidence(obj, tracks, old, target)
        if (
            flow is not None
            and flow[0] == "same"
            and vacancy < 0.12
            and appearance > 0.30
        ):
            continue
        if (
            flow is None
            and vacancy < 0.040
            and (near > 0.76 and appearance > 0.40 or near < 0.12)
        ):
            continue
        if flow is not None and flow[0] == "moved" and flow[2] > 0.45:
            states[oid] = ("moved", flow[1], 1.0 + flow[2])
            continue
        alternatives = []
        if flow is not None and flow[0] == "moved":
            alternatives.append((1.0 + flow[2], flow[1], name))
        is_key = key_owner == oid
        poses = sift_poses(rk[ri[is_key]], vk[vi[is_key]], dd[is_key], rng)
        obj.feature = None
        for pose, votes in poses[:3]:
            placed = transform(part, pose)
            b = bbox(placed, pad=0.006)
            if np.median(np.linalg.norm(placed - part, axis=1)) < 0.045:
                continue
            supported = (vtree.query(placed)[0] < 0.07).mean()
            if votes >= 1.8 and supported > 0.23:
                alternatives.append(
                    (0.61 + 0.22 * min(votes / 5, 1) + 0.22 * supported, b, name)
                )
                if (
                    obj.feature is None
                    and votes > 3.1
                    and supported > 0.40
                    and (vacancy > 0.10 or supported > near + 0.12)
                ):
                    obj.feature = b
        signature = normalized(rf[jj].mean(0)) if jj.any() else None
        size = np.sort(box[3:] - box[:3]).clip(0.04)
        for t, feat in zip(props, signatures):
            shape = np.exp(
                -np.abs(np.log(np.sort(t.box[3:] - t.box[:3]).clip(0.04) / size)).mean()
            )
            affinity = float(feat @ signature) if signature is not None else 0.0
            sem = same_class(name, t.labels)
            if shape < (0.40 if sem else 0.59) or not sem and affinity < 0.45:
                continue
            if iou(t.box, box) > 0.76:
                continue
            novelty = changed[t.ids].mean()
            score = (
                0.31 * shape
                + 0.29 * affinity
                + 0.16 * sem
                + 0.13 * novelty
                + 0.11 * min(1, t.views / 4)
            )
            alternatives.append((score, t.box, t.name or name))
        choices = []
        for row in sorted(alternatives, key=lambda a: -a[0]):
            if not any(iou(row[1], other[1]) > 0.31 for other in choices):
                choices.append(row)
            if len(choices) == 5:
                break
        obj.flow = flow
        rows.append((obj, choices))
    for (obj, choices), ans in zip(rows, match_rows(before, after, rows)):
        answer = ans["state"]
        if answer in ("A", "B", "C", "D", "E") and ord(answer) - 65 < len(choices):
            score, b, _ = choices[ord(answer) - 65]
            states[obj.oid] = ("moved", b, 0.60 + score * 0.4)
        elif answer == "TURNED":
            b = (
                obj.flow[1]
                if obj.flow is not None and obj.flow[0] == "moved"
                else obj.box
            )
            states[obj.oid] = ("moved", b, 0.92)
        elif obj.feature is not None and (answer != "SAME" or obj.free > 0.42):
            states[obj.oid] = ("moved", obj.feature, 0.90)
        elif (
            answer == "GONE"
            and (obj.free > 0.045 or obj.near > 0.16)
            and (obj.visual < 0.52 or obj.free > 0.32)
        ):
            states[obj.oid] = ("removed", None, 0.9)
        elif (
            answer == "UNSURE"
            and obj.free > 0.28
            and obj.near < 0.50
            and obj.visual < 0.29
        ):
            states[obj.oid] = ("removed", None, 0.65)
    claimed = []
    events = []

    def emit(kind, box, **other):
        corners = np.array(np.meshgrid(*zip(box[:3], box[3:]))).reshape(3, -1).T
        events.append(
            dict(
                type=kind,
                revisit_id=len(claimed) + 1,
                bbox=bbox(transform(corners, np.linalg.inv(adjust))).round(5).tolist(),
                **other,
            )
        )
        claimed.append(box)

    for oid, (state, b, score) in sorted(states.items(), key=lambda row: -row[1][2]):
        if state == "removed":
            events.append(dict(type="removed", reference_id=oid))
        elif not any(iou(b, used) > 0.46 for used in claimed):
            emit("moved", b, reference_id=oid)
    ranked = []
    for t in props:
        size = np.sort(t.box[3:] - t.box[:3])
        if (
            size[1] < 0.075
            or size[-1] > 3.5
            or len(t.ids) < 36
            or any(iou(t.box, b) > 0.25 for b in claimed)
        ):
            continue
        geo = changed[t.ids].mean()
        vacuum = free[t.ids].mean()
        overlaps = sorted(
            ((iou(t.box, b), oid) for oid, b in boxes.items()), reverse=True
        )
        shape_match = max(
            (o for o, oid in overlaps if same_class(names[oid], t.labels)), default=0.0
        )
        new = (d[t.ids] > 0.085).mean()
        if shape_match > 0.32 or overlaps[0][0] > 0.58 or not t.name and vacuum < 0.36:
            continue
        named = bool(t.name and t.name not in GENERIC)
        if not named and not t.hints and (t.views < 2 or geo < 0.34):
            continue
        rank = (
            0.21 * geo
            + 0.17 * vacuum
            + 0.14 * new
            + 0.16 * (1 - overlaps[0][0])
            + 0.13 * min(1, t.views / 4)
            + 0.09 * t.confidence
            + 0.10 * named
            + 0.10 * min(t.hints, 2)
        )
        if rank < 0.48 or t.views < 2 and not t.hints and vacuum < 0.5:
            continue
        context = dict(
            candidate=t.name,
            old_overlapping_instances=[
                names[oid] for o, oid in overlaps[:3] if o > 0.14
            ],
            old_same_type_overlap=round(shape_match, 2),
            views=t.views,
        )
        ranked.append((rank, t, context))
    unique = []
    for row in sorted(ranked, key=lambda a: -a[0]):
        if not any(iou(row[1].box, v[1].box) > 0.29 for v in unique):
            unique.append(row)
        if len(unique) >= 17:
            break
    for (_, t, _), ans in zip(unique, new_rows(before, after, unique)):
        if ans["state"] == "ADDED" and not any(iou(t.box, b) > 0.25 for b in claimed):
            emit("added", t.box, name=ans["name"].strip() or t.name or "object")
    before.close()
    after.close()
    return events


def survey(ref, rev):
    """Cache the independent room-wide visual search by input products and code."""
    import hashlib
    import json

    from scene_changes.scd.tracking.tracking_cache import tracker_version
    from scene_changes.storage import write_json

    h = hashlib.sha256(tracker_version())
    for name in (
        "scene_changes/scd/tracking/room_search.py",
        "scene_changes/scd/tracking/visual_inventory.py",
    ):
        h.update((ROOT / name).read_bytes())
    for folder, suffix, keys in (
        ("dense-clouds", "npz", (ref, rev)),
        ("tokens3d", "npz", (ref, rev)),
        ("raft", "npz", (rev,)),
        ("sam", "zip", (rev,)),
        ("sam-hints-complete", "zip", (rev,)),
        ("sam-focus", "zip", (rev,)),
    ):
        for k in keys:
            with (WORK / folder / (k + "." + suffix)).open("rb") as f:
                h.update(file_hash(f).digest())
    path = WORK / "room-survey" / h.hexdigest()[:16] / (ref + "_" + rev + ".json")
    if path.exists():
        return json.loads(path.read_bytes())
    rows = detect(ref, rev)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, rows, exclusive=True)
    return rows
