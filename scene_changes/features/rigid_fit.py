"""Verify motion proposals by fitting the reference object's measured surface to the revisit."""

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from scene_changes.data import STATIC, alignment, reference, transform
from scene_changes.features.appearance import bounded, load_pair
from scene_changes.features.frame_flow import lift
from scene_changes.features.proposals import bbox, iou
from scene_changes.geometry import (
    correspondences,
    fit_at,
    rigid,
    scene_adjust,
    sift_poses,
    yaw,
)
from scene_changes.paths import WORK


def rootsift(desc):
    arr = desc.astype("f")
    return np.sqrt(arr / np.maximum(1, arr.sum(1, keepdims=True)))


def mutual_matches(a, b):
    av, bv = rootsift(a), rootsift(b)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=55))
    cv2.setRNGSeed(2026)
    forward = matcher.knnMatch(av, bv, k=2)
    reverse = matcher.knnMatch(bv, av, k=2)
    take = [
        (m.queryIdx, m.trainIdx, m.distance)
        for m, n in forward
        if m.distance < 0.62
        and m.distance < 0.93 * n.distance
        and (
            reverse[m.trainIdx][0].trainIdx == m.queryIdx
            or m.distance < 0.71 * n.distance
        )
    ]
    return np.array(take).reshape(-1, 3)


def distinct_pose(a, b):
    return (
        np.linalg.norm(a[:3, 3] - b[:3, 3]) > 0.04
        or np.linalg.norm(a[:3, :3] - b[:3, :3]) > 0.14
    )


def solve_matches(x, y, weight, rng):
    if len(x) < 2:
        return []
    out = [p for p, v in sift_poses(x, y, weight * 350, rng)[:5]]
    if len(x) < 4:
        return out
    n = min(len(x), 200)
    ids = np.argsort(weight)[:n]
    x = x[ids]
    y = y[ids]
    samples = rng.integers(n, size=(300, 3))
    left = x[samples]
    right = y[samples]
    dm = np.linalg.norm(left - np.roll(left, 1, axis=1), axis=2)
    dn = np.linalg.norm(right - np.roll(right, 1, axis=1), axis=2)
    good = (np.max(abs(dm - dn), axis=1) < 0.056) & (dm.min(axis=1) > 0.052)
    left, right = left[good][:72], right[good][:72]
    if not len(left):
        return out
    R = []
    for a, b in zip(left, right):
        R.append(rigid(a, b))
    poses = np.stack(R)
    moved = np.einsum("tij,kj->tki", poses[:, :3, :3], x) + poses[:, None, :3, 3]
    err = np.linalg.norm(moved - y, axis=-1)
    score = np.maximum(0.0, 1 - (err / 0.065) ** 2).sum(1)
    for idx in np.argsort(-score)[:4]:
        keep = err[idx] < 0.055
        if keep.sum() >= 4:
            h = rigid(x[keep], y[keep])
            if all(distinct_pose(h, other) for other in out):
                out.append(h)
    return out


def estimate(ref, rev, scene):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(42)
    g = alignment(ref, rev)
    names, mesh, ids = reference(ref)
    mt = cKDTree(mesh)
    with (
        np.load(WORK / "dense-clouds" / (ref + ".npz")) as a,
        np.load(WORK / "dense-clouds" / (rev + ".npz")) as b,
    ):
        ri, vi, _ = correspondences(a["d"], b["d"])
        adjust = scene_adjust(a["k"][ri], transform(b["k"][vi], g))
        world = adjust @ g
        inv = np.linalg.inv(adjust)
        rp, rc = a["p"], a["c"].astype("f")
        vp, vc = transform(b["p"], world), b["c"].astype("f")
        rk, vk = a["k"], transform(b["k"], world)
        glob = mutual_matches(a["d"], b["d"])
    rt, rf, vt, vf = load_pair(ref, rev, world)
    rpt, vpt = cKDTree(rp), cKDTree(vp)
    rtree, vtree = cKDTree(rt), cKDTree(vt)
    if len(glob):
        xkey = rk[glob[:, 0].astype(int)]
        ykey = vk[glob[:, 1].astype(int)]
        rd, ii = mt.query(xkey)
        kid = np.where(rd < 0.049, ids[ii], -1)
    else:
        xkey = ykey = np.empty((0, 3))
        kid = np.array([])
    pr, pj = mt.query(rp)
    owns = np.where(pr < 0.06, ids[pj], -1)
    dr, ir = mt.query(rt)
    rtid = np.where(dr < 0.07, ids[ir], -1)
    _, irc = rtree.query(rp)
    _, ivc = vtree.query(vp)
    d, nb = rpt.query(vp)
    ok = d < 0.035
    if ok.any():
        vc = np.clip(vc - np.median(vc[ok] - rc[nb[ok]], axis=0), 0, 255)
    flows = lift(ref, rev, g, adjust, mesh, ids)
    out = {}
    for obj in scene["objects"]:
        oid = obj["oid"]
        sample = bounded(np.flatnonzero(owns == oid), 200)
        raw = mesh[ids == oid]
        if names[oid] in STATIC or len(sample) < 8 or not len(raw):
            continue
        points = rp[sample]
        colors = rc[sample]
        feat = rf[irc[sample]]
        tokens = bounded(np.flatnonzero(rtid == oid), 110)
        src = bbox(raw)
        ctr = (src[:3] + src[3:]) * 0.5
        size = src[3:] - src[:3]
        seeds = [(ctr, "local")]
        poses = [np.eye(4)]
        origin = ["still"]
        mark = lambda p, t: (poses.append(p), origin.append(t))
        k = kid == oid
        sift_x, sift_y = xkey[k], ykey[k]
        for p in solve_matches(sift_x, sift_y, glob[k, 2] if len(glob) else [], rng):
            mark(p, "sift")
        if oid in flows:
            fx, fy, fr = flows[oid]
            da, ia = rtree.query(fx)
            db, ib = vtree.query(fy)
            similar = np.einsum("ij,ij->i", rf[ia], vf[ib])
            use = np.flatnonzero((da < 0.095) & (db < 0.095) & (similar > 0.36))
            use = bounded(use, 350)
            if len(use) >= 4:
                for p in solve_matches(fx[use], fy[use], 0.5 * (1 - similar[use]), rng):
                    mark(p, "flow")
        for e in obj["nominations"]:
            if e.get("type") == "moved":
                b = np.asarray(e["bbox"])
                seeds.append((transform((b[:3] + b[3:]) * 0.5, adjust), "track"))
        for e in obj["alternative"]:
            if e and e["score"] > 0.48:
                b = np.asarray(e["box"])
                seeds.append((transform((b[:3] + b[3:]) * 0.5, adjust), "mask"))
        use_centers = []
        for c, label in seeds:
            if any(np.linalg.norm(c - y) < 0.065 for y in use_centers):
                continue
            use_centers.append(c)
            for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                mark(fit_at(yaw(angle), ctr, c), label)
            if len(tokens) < 4:
                continue
            near = np.asarray(
                vtree.query_ball_point(c, np.linalg.norm(size) * 0.61 + 0.17), dtype=int
            )
            if len(near) < 5:
                continue
            affin = rf[tokens] @ vf[near].T
            fwd = affin.argmax(1)
            back = affin.argmax(0)[fwd]
            x = rt[tokens]
            y = vt[near[fwd]]
            confidence = affin[np.arange(len(x)), fwd]
            ok = (confidence > 0.43) & (np.linalg.norm(x - x[back], axis=1) < 0.09)
            for p in solve_matches(x[ok], y[ok], 1 - confidence[ok], rng):
                mark(p, "patch")
        H = np.array(poses)
        transformed = np.einsum("pij,kj->pki", H[:, :3, :3], points) + H[:, None, :3, 3]

        def measure(warped):
            ds, j = vpt.query(warped, k=3)
            gd = np.exp(-0.5 * (ds / 0.052) ** 2)
            cd = np.exp(
                -0.5
                * (np.linalg.norm(vc[j] - colors[None, :, None, :], axis=-1) / 65) ** 2
            )
            sim = np.einsum("nkld,kd->nkl", vf[ivc[j]], feat)
            ab = np.clip((sim - 0.05) / 0.84, 0, 1)
            value = gd * (0.34 + 0.31 * cd + 0.35 * ab)
            where = value.argmax(2)
            index = np.take_along_axis(j, where[..., None], axis=-1)[..., 0]
            geo = gd.max(2).mean(1)
            appearance = (gd * (0.50 * cd + 0.50 * ab)).max(2).mean(1)
            return 0.36 * geo + 0.64 * appearance, geo, appearance, index

        scores, geo, appearance, nearest = measure(transformed)
        top = np.argsort(-scores)[:5]
        extra = []
        for k in top:
            w = transformed[k]
            nn = vp[nearest[k]]
            valid = np.linalg.norm(nn - w, axis=1) < 0.10
            if valid.sum() >= 8:
                extra.append(rigid(w[valid], nn[valid]) @ H[k])
        if extra:
            h = np.array(extra)
            hh = np.einsum("pij,kj->pki", h[:, :3, :3], points) + h[:, None, :3, 3]
            s, gq, ap, _ = measure(hh)
            H = np.concatenate((H, h))
            scores = np.r_[scores, s]
            geo = np.r_[geo, gq]
            appearance = np.r_[appearance, ap]
            origin += ["refine"] * len(extra)
        cm = np.einsum("nij,j->ni", H[:, :3, :3], ctr) + H[:, :3, 3]
        shift = np.linalg.norm(cm - ctr, axis=1)
        angle = np.degrees(Rotation.from_matrix(H[:, :3, :3]).magnitude())
        moved = (shift > 0.082) | ((angle > 17) & (np.linalg.norm(size) > 0.1))
        valuable = np.flatnonzero(moved)
        stable = scores[~moved].max(initial=scores[0])
        if not len(valuable):
            continue
        verified = []
        for ii in valuable[np.argsort(-scores[valuable])[:18]]:
            h = H[ii]
            box = bbox(transform(raw, inv @ h), pad=0.006)
            if any(iou(box, np.asarray(z["box"])) > 0.84 for z in verified):
                continue
            fit = (
                np.linalg.norm(transform(sift_x, h) - sift_y, axis=1) < 0.07
                if len(sift_x)
                else np.array([], bool)
            )
            nsp = (
                len(np.unique(np.floor(sift_x[fit] / 0.055).astype(int), axis=0))
                if np.any(fit)
                else 0
            )
            verified.append(
                dict(
                    box=box.tolist(),
                    gain=float(scores[ii] - stable),
                    fit=float(scores[ii]),
                    appearance=float(appearance[ii]),
                    geo=float(geo[ii]),
                    shift=float(shift[ii]),
                    angle=float(angle[ii]),
                    origin=origin[ii],
                    support=nsp,
                )
            )
            if len(verified) >= 4:
                break
        out[str(oid)] = dict(
            still=float(stable), original=float(scores[0]), verified=verified
        )
    return out
