"""Reference-guided RGB-D scene change detection with frozen visual features."""

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from scene_changes.data import STATIC, alignment, reference, transform
from scene_changes.features.appearance import (
    Object,
    TokenCloud,
    bounded,
    load_pair,
    normalized,
    same_class,
    tracker,
)
from scene_changes.features.frame_flow import lift as lift_flow
from scene_changes.features.proposals import (
    GENERIC,
    Proposal,
    bbox,
    fuse_masks,
    iou,
    residual_proposals,
)
from scene_changes.geometry import (
    Surface,
    correspondences,
    free_space,
    lab,
    scene_adjust,
    support,
)
from scene_changes.paths import WORK
from scene_changes.scd.tracking.adjudicate import inspect_reference
from scene_changes.scd.tracking.flow_decisions import (
    inventory_additions,
    motion_evidence,
    reconcile,
)
from scene_changes.scd.tracking.inventory import allocate
from scene_changes.scd.tracking.local_motion import nearby_motion
from scene_changes.scd.tracking.shape_search import ShapeSearch
from scene_changes.scd.tracking.transfer import transfer
from scene_changes.vision import Views, check_additions


def token_regions(tokens, selected, assigned, cloud):
    ids = np.flatnonzero(selected)
    if len(ids) < 8:
        return []
    pairs = cKDTree(tokens.p[ids]).query_pairs(0.12, output_type="ndarray")
    u, v = pairs.T
    sim = np.einsum("ij,ij->i", tokens.f[ids[u]], tokens.f[ids[v]])
    graph = coo_matrix(
        (np.ones((sim > 0.59).sum()), (u[sim > 0.59], v[sim > 0.59])),
        shape=(len(ids), len(ids)),
    )
    count, labels = connected_components(graph, directed=False)
    membership = np.full(len(tokens.p) + 1, -1, int)
    membership[ids] = labels
    point_labels = membership[assigned]
    found = []
    for group in np.flatnonzero(np.bincount(labels, minlength=count) >= 9):
        j = np.flatnonzero(point_labels == group)
        if len(j) < 40:
            continue
        b = bbox(cloud[j], 0.014, 0.024)
        size = np.sort(b[3:] - b[:3])
        if size[2] > 2.5 or size[1] < 0.085 or (size[0] < 0.09 and size[2] > 0.85):
            continue
        found.append(Proposal(j, b, "", 0.0, 0, set()))
    return found


def added_candidates(
    proposals,
    vp,
    refboxes,
    names,
    moved_boxes,
    novel,
    ray_free,
    md,
    owner,
    visual_old,
    static_boxes,
):
    ranked = []
    reliable = [
        t for t in proposals if t.views >= 2 and t.name and t.name not in GENERIC
    ]
    for item in proposals:
        ids, box = item.ids, item.box
        size = np.sort(box[3:] - box[:3])
        if len(ids) < 32 or size[1] < 0.065 or size[2] > 3.5:
            continue
        label = item.name
        is_region = not label or label in GENERIC
        multiview = min(1, np.log1p(item.views) / np.log(5))
        geo = novel[ids].mean()
        free = ray_free[ids].mean()
        unexplored = (md[ids] > 0.09).mean()
        if not label and (len(ids) < 65 or max(unexplored, free) < 0.30):
            continue
        # A visible surface may belong to a larger reference object, e.g. a
        # monitor's stand. Check object-wise ownership as well as box overlap.
        near = md[ids] < 0.065
        owners, freq = np.unique(owner[ids][near], return_counts=True)
        owned = {oid: n / len(ids) for oid, n in zip(owners, freq)}
        old_overlap = max((iou(b, box) for b in refboxes.values()), default=0.0)
        fraction_static = max((owned.get(oid, 0) for oid in static_boxes), default=0.0)
        ratios = [
            np.sort(b[3:] - b[:3]).clip(0.035) / size
            for oid, b in refboxes.items()
            if same_class(names[oid], item.labels)
        ]
        typical = max((np.exp(-abs(np.log(r)).mean()) for r in ratios), default=0.75)
        if fraction_static > 0.69 and geo < 0.49 or typical < 0.39:
            continue
        named_overlap = max(
            (
                max(iou(b, box), owned.get(oid, 0) * 0.64)
                for oid, b in refboxes.items()
                if same_class(names[oid], item.labels)
            ),
            default=0.0,
        )
        known_appearance = visual_old[ids].mean()
        if old_overlap > 0.42 and (geo < 0.44 or named_overlap > 0.40):
            continue
        if named_overlap > 0.43 and geo < 0.47:
            continue
        if item.views < 2 and label and len(ids) < 100:
            continue
        # Prefer whole, repeatedly segmented objects over pieces of their difference surface.
        if is_region:
            overlap, mask = max(
                ((iou(box, t.box), t) for t in reliable),
                key=lambda t: t[0],
                default=(0.0, None),
            )
            if overlap > 0.22:
                box = 0.15 * box + 0.85 * mask.box
                label = mask.name
                multiview = max(multiview, min(1, np.log1p(mask.views) / np.log(5)))
        if any(iou(box, b) > 0.25 for b in moved_boxes):
            continue
        area_score = min(1, np.sqrt(len(ids) / 350))
        geometry = 0.50 * geo + 0.30 * free + 0.20 * unexplored
        unexplained = 1 - min(1, 2.4 * old_overlap)
        rank = (
            0.35 * geometry
            + 0.23 * unexplained
            + 0.13 * (1 - known_appearance)
            + 0.13 * multiview
            + 0.10 * area_score
            + 0.06 * item.confidence
        )
        if item.views < 2 and item.name:
            rank -= 0.09
        if is_region and not label:
            rank -= 0.05
        rank += 0.10 * (typical - 0.60) - 0.12 * fraction_static
        if item.views >= 3 and size[1] > 0.11:
            rank += 0.045
        hints = getattr(item, "hints", 0)
        if hints:
            rank += 0.13 + 0.045 * min(3, hints)
        elif not label and free < 0.48:
            continue
        elif free < 0.20 and (unexplored < 0.52 or is_region or item.views < 3):
            continue
        if rank < (0.48 if hints else 0.62) or (
            known_appearance > 0.64 and geo < 0.12 and unexplained < 0.65
        ):
            continue
        if not label or label in GENERIC:
            choices = [
                (
                    np.mean(abs(np.log(np.sort(b[3:] - b[:3]).clip(0.035) / size))),
                    names[oid],
                )
                for oid, b in refboxes.items()
                if names[oid] not in STATIC
            ]
            label = min(choices)[1] if choices else "object"
        ranked.append((rank, box, label, hints))
    return sorted(ranked, key=lambda r: -r[0])


def collect(ref, rev):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(2026)
    a = alignment(ref, rev)
    names, mesh, oids = reference(ref)
    with (
        np.load(WORK / "dense-clouds" / f"{ref}.npz") as r,
        np.load(WORK / "dense-clouds" / f"{rev}.npz") as v,
    ):
        rp, rc, rk = r["p"], lab(r["c"]), r["k"]
        vp0, vc, vk = transform(v["p"], a), lab(v["c"]), transform(v["k"], a)
        ri, vi, dist = correspondences(r["d"], v["d"])
    adjust = scene_adjust(rk[ri], vk[vi])
    vp, vk = transform(vp0, adjust), transform(vk, adjust)
    old_geom, new_geom, mesh_tree = cKDTree(rp), cKDTree(vp), cKDTree(mesh)
    neighbors, j = new_geom.query(rp)
    near = neighbors < 0.04
    if near.sum() > 40:
        vc += np.clip(np.median(rc[near] - vc[j[near]], axis=0), -0.04, 0.04)
    surface = Surface.from_points(vp, vc)
    rtp, rf, vtp, vf = load_pair(ref, rev, adjust @ a)
    old_tokens, tokens = TokenCloud(rtp, rf), TokenCloud(vtp, vf)
    td, token_ids = tokens.tree.query(vp, distance_upper_bound=0.11)
    token_mask = np.isfinite(td)
    old_vis = old_tokens.supports(vtp, vf)
    apparent = np.zeros(len(vp))
    apparent[token_mask] = old_vis[token_ids[token_mask]]
    raw_d, _ = old_geom.query(vp)
    md, mi = mesh_tree.query(vp)
    ref_free = free_space(ref, vp, np.eye(4))
    novel = ((md > 0.06) & (raw_d > 0.055)) | (ref_free & (raw_d > 0.047))
    tmd, _ = mesh_tree.query(vtp)
    tok_raw, _ = old_geom.query(vtp)
    _, dense_nn = new_geom.query(vtp)
    tokens.changed = (tmd > 0.065) | (ref_free[dense_nn] & (old_vis < 0.48))
    available = np.flatnonzero((old_vis < 0.48) | ((tmd > 0.065) & (tok_raw > 0.06)))
    index = (
        cv2.flann_Index(
            np.ascontiguousarray(vf[available], dtype="f"), dict(algorithm=1, trees=4)
        )
        if len(available) >= 6
        else None
    )
    tokens.search = ShapeSearch(vp, novel)
    props = fuse_masks(rev, adjust @ a, vp)
    fd, fi = mesh_tree.query(rtp)
    associations = np.where(fd < 0.075, oids[fi], -1)
    props.extend(transfer(rf, associations, tokens, vp, token_ids, names))
    props.extend(residual_proposals(vp, novel, ref_free))
    props.extend(token_regions(tokens, (tmd > 0.065) & (old_vis < 0.44), token_ids, vp))
    signatures = []
    for item in props:
        ts = np.unique(token_ids[item.ids])
        ts = ts[ts < len(vf)]
        signatures.append(normalized(vf[ts].mean(0)) if len(ts) else None)

    def assigned(p, tol):
        d, j = mesh_tree.query(p)
        return np.where(d < tol, oids[j], -1)

    source_ids, feature_ids, landmark_ids = (
        assigned(rp, 0.085),
        assigned(rtp, 0.070),
        assigned(rk, 0.075),
    )
    # Work with surface points from the entire annotated reference object.
    # An unobserved point in the revisit cannot supply a vote for disappearance.
    sample_ids = np.concatenate(
        [bounded(np.where(oids == oid)[0], 600) for oid in names]
    )
    sample_xyz = mesh[sample_ids]
    new_free = free_space(rev, sample_xyz, adjust @ a)
    close, _ = new_geom.query(sample_xyz)
    tracks = lift_flow(ref, rev, a, adjust, mesh, oids)
    records, log = [], []
    refboxes = {}
    for oid, name in names.items():
        pts = mesh[oids == oid]
        if len(pts) < 4:
            continue
        box = bbox(pts, pad=0.005)
        refboxes[oid] = box
        if name in STATIC:
            continue
        select = oids[sample_ids] == oid
        free = new_free[select].mean()
        near = (close[select] < 0.062).mean()
        si = bounded(np.where(source_ids == oid)[0], 260)
        if len(si) < 6:
            _, si = old_geom.query(bounded(pts, 220))
        ti = bounded(np.where(feature_ids == oid)[0], 220)
        stat = support(surface.distances(rp[si], rc[si])[0])
        vision = tokens.supports(rtp[ti], rf[ti])
        vis = vision.mean() if len(vision) else stat
        obj = Object(
            oid,
            name,
            bounded(pts, 2500),
            box,
            rp[si],
            rc[si],
            rtp[ti],
            rf[ti],
            free,
            near,
            stat,
            vis,
        )
        center = (box[:3] + box[3:]) / 2
        radius = np.linalg.norm(box[3:] - box[:3]) / 2 + 0.32
        j = np.asarray(mesh_tree.query_ball_point(center, radius), dtype=int)
        j = bounded(
            j[
                (oids[j] != oid)
                & np.all(
                    (mesh[j] > box[:3] - 0.30) & (mesh[j] < box[3:] + 0.30), axis=1
                )
            ],
            400,
        )
        obj.surround = (new_geom.query(mesh[j])[0] < 0.07).mean() if len(j) else 0.0
        vowners, vweights = tokens.votes
        votes = ((vowners == oid) * vweights).sum(1)
        obj.present = (votes > 0.33).sum() / max(6, len(ti))
        sel = landmark_ids[ri] == oid
        candidates = tracker(
            obj,
            (rk[ri[sel]], vk[vi[sel]], dist[sel]),
            tokens,
            surface,
            props,
            signatures,
            index,
            available,
            rng,
        )
        local = nearby_motion(obj, tokens, rng)
        obj.local_motion = local
        if local is not None:
            confidence, b = local
            candidates.append((0.59 + 0.30 * confidence, b, confidence > 0.46))
        obj.measured = motion_evidence(obj, tracks, old_tokens, tokens)
        records.append((obj, candidates))
    before, after = Views(ref, np.eye(4)), Views(rev, adjust @ a)
    assigned = allocate(records)
    inspect_reference(records, assigned, before, after)
    assigned = allocate(records)
    reconcile(records, assigned)
    moved, removed = [], []
    static_boxes = {}
    for obj, _ in records:
        state, b, confidence = assigned.get(obj.oid, ("unsure", None, 0.0))
        if state == "moved":
            moved.append((confidence, b, obj.oid))
        elif state == "removed":
            removed.append((confidence, obj.oid))
        elif state == "same" or obj.near > 0.58 and obj.free < 0.15:
            static_boxes[obj.oid] = obj.box
        log.append(
            dict(
                oid=int(obj.oid),
                state=state,
                near=float(obj.near),
                free=float(obj.free),
                appearance=float(obj.original_visual),
                static=float(obj.static),
                present=float(obj.present),
                surround=float(obj.surround),
                advice=obj.advice[0],
                flow=obj.measured[0] if obj.measured else None,
            )
        )
    boxes, events, used = [], [], set()
    inverse = np.linalg.inv(adjust)

    def emit(kind, b, **fields):
        corners = np.array(np.meshgrid(*zip(b[:3], b[3:]))).reshape(3, -1).T
        events.append(
            dict(
                type=kind,
                revisit_id=len(boxes) + 1,
                bbox=bbox(transform(corners, inverse)).round(5).tolist(),
                **fields,
            )
        )
        boxes.append(b)

    for score, b, oid in sorted(moved, key=lambda row: -row[0]):
        if oid in used or any(iou(b, c) > 0.43 for c in boxes):
            continue
        emit("moved", b, reference_id=oid)
        used.add(oid)
    for _, oid in sorted(removed, reverse=True):
        if oid not in used:
            events.append(dict(type="removed", reference_id=oid))
    ranked = added_candidates(
        props,
        vp,
        refboxes,
        names,
        boxes,
        novel,
        ref_free,
        md,
        oids[mi],
        apparent,
        static_boxes,
    )
    pool = []
    for rank, b, label, hints in ranked:
        if not any(iou(b, other[1]) > 0.32 for other in pool):
            pool.append((rank, b, label, hints))
        if len(pool) >= 19:
            break
    visual = []
    decisions = check_additions(before, after, [row[:3] for row in pool])
    for (rank, b, label, hints), answer in zip(pool, decisions):
        visual.append(
            dict(
                box=b.tolist(),
                name=answer["name"].strip() or label,
                rank=float(rank),
                advice=answer["state"],
                hints=int(hints),
            )
        )
        allow = answer["state"] == "new" or (
            answer["state"] == "unsure" and (hints or rank > 0.81)
        )
        if allow and not any(iou(b, c) > 0.26 for c in boxes):
            emit("added", b, name=answer["name"].strip() or label)
    extra = inventory_additions(
        props, refboxes, names, oids[mi], md, novel, ref_free, boxes
    )
    inspect = []
    for row in extra:
        if not any(iou(row[1], b[1]) > 0.30 for b in inspect):
            inspect.append(row)
        if len(inspect) >= 7:
            break
    for (_, b, label, unlisted), answer in zip(
        inspect, check_additions(before, after, [row[:3] for row in inspect])
    ):
        visual.append(
            dict(
                box=b.tolist(),
                name=answer["name"].strip() or label,
                rank=0.0,
                advice=answer["state"],
                hints=0,
            )
        )
        if answer["state"] == "new" or (
            unlisted
            and answer["state"] == "same"
            and same_class(answer["name"].strip().lower(), {label})
        ):
            if not any(iou(b, c) > 0.26 for c in boxes):
                emit("added", b, name=answer["name"].strip() or label)
    before.close()
    after.close()
    return dict(events=events, objects=log, visual=visual)
