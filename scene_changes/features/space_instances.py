"""Pair-local object matching between frozen 3-D masks and the annotated earlier inventory."""

import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import STATIC, alignment, reference, transform
from scene_changes.features.appearance import normalized, same_class
from scene_changes.features.observed_scene import overlaps, ray_evidence
from scene_changes.features.proposals import GENERIC, bbox
from scene_changes.geometry import correspondences, scene_adjust
from scene_changes.paths import WORK


def regions(scan, points):
    with np.load(WORK / "space-masks" / (scan + ".npz")) as file:
        masks = np.unpackbits(file["mask"], axis=1, count=len(points)).astype(bool)
        scores, stability, quality = file["scores"], file["stability"], file["quality"]
        embeddings = normalized(file["features"].astype("f"))
    order = np.argsort(-(scores * 0.48 + quality * 0.30 + stability * 0.22))
    kept = []
    bounds = []
    for j in order:
        idx = np.flatnonzero(masks[j])
        if len(idx) < 14:
            continue
        box = bbox(points[idx], 0.010, 0.012)
        ov = overlaps(box, np.asarray(bounds).reshape(-1, 6))
        if any(
            np.sum(masks[k, idx]) / (len(idx) + masks[k].sum() - np.sum(masks[k, idx]))
            > 0.70
            for k in np.array(kept, int)[ov > 0.20]
        ):
            continue
        kept.append(j)
        bounds.append(box)
    k = np.array(kept, int)
    return (
        masks[k],
        np.array(bounds).reshape(-1, 6),
        embeddings[k],
        np.c_[scores[k], quality[k], stability[k]],
    )


def measure(ref, rev, gallery, segments, verification):
    g = alignment(ref, rev)
    names, mesh, ids = reference(ref)
    tree = cKDTree(mesh)
    keys = list(names)
    ob = np.array([bbox(mesh[ids == k]) for k in keys])
    source_names = [names[k] for k in keys]
    with (
        np.load(WORK / "dense-clouds" / (ref + ".npz")) as a,
        np.load(WORK / "dense-clouds" / (rev + ".npz")) as b,
    ):
        ai, bi, _ = correspondences(a["d"], b["d"])
        adj = scene_adjust(a["k"][ai], transform(b["k"][bi], g))
        rp = a["p"]
        rc = a["c"].astype("f")
        native = transform(b["p"], g)
        vp = transform(native, adj)
        vc = b["c"].astype("f")
    rm, rb, rf, rq = regions(ref, rp)
    vm, vb, vf, vq = regions(rev, native)
    if not len(vm) or not len(rm):
        return dict(candidates=[], source={})
    rd, ri = tree.query(rp)
    rids = np.where(rd < 0.065, ids[ri], -1)
    vd, vi = tree.query(vp)
    vids = np.where(vd < 0.065, ids[vi], -1)
    dt, near = cKDTree(rp).query(vp)
    ok = dt < 0.035
    if ok.any():
        vc = np.clip(vc - np.median(vc[ok] - rc[near[ok]], axis=0), 0, 255)
    cd = np.linalg.norm(vc - rc[near], axis=1)
    seen, free, surface = ray_evidence(ref, vp, np.eye(4)).T
    # Compare each labelled object with segments observed by the same model on the reference.
    rcount = np.array([(rids == k).sum() for k in keys])
    over = np.array([overlaps(box, rb) for box in ob])
    inter = np.array([rm[:, rids == k].sum(1) for k in keys])
    mask_iou = inter / np.maximum(1, rcount[:, None] + rm.sum(1) - inter)
    repro = 0.54 * over + 0.46 * mask_iou
    positive = repro.max(0)
    which = repro.argmax(0)
    represent = repro.max(1)
    ri = repro.argmax(1)
    rc_sig = np.array([np.median(rc[m], axis=0) for m in rm])
    vc_sig = np.array([np.median(vc[m], axis=0) for m in vm])
    sim = rf @ vf.T
    rsizes = np.maximum(0.012, rb[:, 3:] - rb[:, :3])
    vsizes = np.maximum(0.012, vb[:, 3:] - vb[:, :3])
    np.maximum(0.012, ob[:, 3:] - ob[:, :3])
    shape = np.exp(
        -np.abs(np.log(np.sort(rsizes)[:, None] / np.sort(vsizes)[None])).mean(2)
    )
    color = np.exp(
        -(np.linalg.norm(rc_sig[:, None] - vc_sig[None], axis=-1) ** 2) / (2 * 73**2)
    )
    cross = np.clip((sim - 0.18) / 0.77, 0, 1) * 0.52 + 0.28 * shape + 0.20 * color
    repr_score = np.clip((repro - 0.075) / 0.53, 0, 1)
    # Different granularities in the two scans can give an instance several good source masks.
    identity = np.max(
        cross[None, :, :] * (0.30 + 0.70 * repr_score[:, :, None]), axis=1
    )
    odv = np.array([overlaps(b, vb) for b in ob])
    old = np.array([overlaps(b, vb) for b in rb])
    known = np.array([vm[:, vids == k].sum(1) / vm.sum(1).clip(1) for k in keys])
    sv = segments.get("candidates", [])
    sb = np.array([s["box"] for s in sv]).reshape(-1, 6)
    gb = np.array([r["box"] for r in gallery["candidates"]]).reshape(-1, 6)
    qrows = verification.get("later", [])
    qb = np.array([r["box"] for r in qrows]).reshape(-1, 6)
    rows = []
    hint = np.zeros((len(keys), len(vb)))
    for i, k in enumerate(keys):
        p = next((x for x in gallery["objects"] if x["obj"]["oid"] == k), None)
        if p:
            for h in p["hypotheses"]:
                if h["kind"] in ("base", "room", "rigid", "assigned"):
                    hint[i] = np.maximum(
                        hint[i],
                        overlaps(np.asarray(h["box"]), vb)
                        * (
                            {
                                "base": 1.0,
                                "room": 0.88,
                                "rigid": 0.84,
                                "assigned": 0.70,
                            }[h["kind"]]
                        ),
                    )
    identity += np.minimum(0.12, 0.12 * hint)
    for j, (box, m) in enumerate(zip(vb, vm)):
        # In a room where unannotated background masks are common, a raw objectness logit is
        # insufficient. Compare to the most similar reconstructed earlier segments.
        d = (
            0.53 * (1 - shape[:, j])
            + 0.28 * (1 - np.clip((sim[:, j] + 0.1) / 1.04, 0, 1))
            + 0.19 * np.abs(rq - vq[j]).mean(1)
        )
        ix = np.argsort(d)[:8]
        w = np.exp(-(d[ix] - d[ix[0]]) / 0.072)
        plausible = float(np.average(positive[ix] > 0.24, weights=w))
        matches = positive[ix] > 0.27
        adjusted = box.copy()
        if matches.any():
            dsize = np.maximum(rsizes[ix[matches]], 0.035)
            true = ob[which[ix[matches]]]
            rb0 = rb[ix[matches]]
            ratio = (true - rb0) / np.tile(dsize, (1, 2))
            correction = np.average(ratio.clip(-0.65, 0.65), axis=0, weights=w[matches])
            adjusted = box + np.tile(vsizes[j], 2) * correction
            if (adjusted[3:] - adjusted[:3]).min() <= 0.012:
                adjusted = box.copy()
        sg = overlaps(box, sb)
        ixs = int(sg.argmax()) if len(sg) else None
        s = sv[ixs] if ixs is not None and sg[ixs] > 0.13 else {}
        mg = overlaps(box, gb)
        cg = (
            gallery["candidates"][int(mg.argmax())]
            if len(mg) and mg.max() > 0.17
            else {}
        )
        q = overlaps(box, qb)
        qrow = qrows[q.argmax()] if q.max(initial=0.0) > 0.25 else {}
        isrc = which[int(np.argmax(sim[:, j] * np.clip(positive / 0.50, 0, 1)))]
        fallback = source_names[isrc]
        n = s.get("name") or cg.get("name") or fallback
        if (
            n in GENERIC | {"object", "region", "personal item"}
            and sim[ri[isrc], j] > 0.68
            and represent[isrc] > 0.25
        ):
            n = fallback
        same = np.array([same_class(x, {n}) for x in source_names])
        generic = n in GENERIC | {"object", "region", "personal item"}
        stable = np.array(
            [
                np.mean((dt[m] < 0.053) & (cd[m] < 58.0)),
                np.mean(seen[m]),
                np.mean(free[m]),
                np.mean(dt[m] > 0.073),
            ]
        )
        same_location = old[:, j] * np.clip((sim[:, j] + 0.05) / 0.93, 0, 1)
        match = same_location.max()
        unlisted = np.max(same_location * (1 - np.clip(positive / 0.37, 0, 1)))
        owner = max(
            np.max(odv[:, j] * known[:, j] ** 0.5),
            float(np.max(known[same, j], initial=0)) * (not generic),
        )
        structure = float(
            np.mean(
                np.isin(vids[m], [k for k in keys if names[k] in STATIC])
                & (dt[m] < 0.050)
            )
        )
        sem_known = (
            max(odv[same, j].max(initial=0), known[same, j].max(initial=0))
            if not generic
            else 0
        )
        row = dict(
            box=box.tolist(),
            full=adjusted.tolist(),
            name=n,
            specific=not generic,
            score=float(vq[j, 0]),
            quality=float(vq[j, 1]),
            stability=float(vq[j, 2]),
            plausible=plausible,
            sam=float(sg.max(initial=0)),
            samfull=s.get("completed", box.tolist()),
            over=float(odv[:, j].max()),
            owner=float(owner),
            sem=float(sem_known),
            structure=structure,
            same=float(stable[0]),
            seen=float(stable[1]),
            free=float(stable[2]),
            new=float(stable[3]),
            old=float(match),
            unlisted=float(unlisted),
            vote=max(
                cg.get("prior", 0), 0.55 * cg.get("base", 0) + 0.45 * cg.get("room", 0)
            ),
            checked=qrow.get("state", ""),
            nearest=float(identity[:, j].max()),
            known=float(np.max(odv[:, j] * identity[:, j])),
            count=int(m.sum()),
        )
        rows.append(row)
    src = {}
    for i, k in enumerate(keys):
        choices = []
        for j in np.argsort(-(identity[i] + 0.08 * hint[i] + 0.05 * vq[:, 1]))[:8]:
            choices.append(
                dict(
                    index=int(j),
                    score=float(identity[i, j]),
                    scene=float(hint[i, j]),
                    over=float(odv[i, j]),
                    appearance=float(sim[ri[i], j]),
                    shape=float(shape[ri[i], j]),
                    color=float(color[ri[i], j]),
                )
            )
        src[str(k)] = dict(
            represent=float(represent[i]),
            local=float((identity[i] * np.clip(odv[i] / 0.65, 0, 1)).max()),
            choices=choices,
        )
    return dict(candidates=rows, source=src)
