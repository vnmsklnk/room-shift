"""Compare multi-view object crops with the annotated reference inventory."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from scene_changes.data import STATIC
from scene_changes.features.appearance import normalized, same_class
from scene_changes.features.observed_scene import overlaps
from scene_changes.paths import WORK


def descriptor_matrix(ref, later):
    n, m = len(ref), len(later)
    observed = np.linalg.norm(ref, axis=-1) > 0.01
    seen = np.linalg.norm(later, axis=-1) > 0.01
    components = []
    reliability = []
    for start in (0, 768):
        a = ref[:, :, start : start + 768].astype("f")
        b = later[:, :, start : start + 768].astype("f")
        vectors = np.concatenate((a[observed], b[seen]))
        center = np.median(vectors, axis=0) if len(vectors) else np.zeros(768)
        a = normalized(a - center) * observed[:, :, None]
        b = normalized(b - center) * seen[:, :, None]
        scores = (
            (a.reshape(n * 3, -1) @ b.reshape(m * 3, -1).T)
            .reshape(n, 3, m, 3)
            .transpose(0, 2, 1, 3)
        )
        valid = observed[:, None, :, None] & seen[None, :, None, :]
        scores = np.where(valid, scores, -1)
        top = scores.max(axis=(2, 3))
        sr = (scores.max(axis=3) * observed[:, None, :]).sum(2) / np.maximum(
            1, observed.sum(1)
        )[:, None]
        rv = (scores.max(axis=2) * seen[None, :, :]).sum(2) / np.maximum(
            1, seen.sum(1)
        )[None, :]
        components.append(0.46 * top + 0.27 * (sr + rv))
        selfview = (b[:, 0] * b[:, 1]).sum(1)
        reliability.append(np.where(seen[:, 0] & seen[:, 1], selfview, 0.28))
    return (
        0.55 * components[0] + 0.45 * components[1],
        np.clip((0.55 * reliability[0] + 0.45 * reliability[1] + 0.06) / 0.92, 0, 1),
        seen.sum(1),
    )


def compare(ref, rev, scene, candidates, poses):
    with (
        np.load(WORK / "gallery-features" / (ref + ".npz")) as a,
        np.load(WORK / "gallery-features" / (rev + ".npz")) as b,
    ):
        src = a["boxes"]
        dst = b["boxes"]
        keys = a["keys"]
        names = a["names"]
        values, consistency, views = descriptor_matrix(a["features"], b["features"])
    if not len(dst):
        return dict(objects=[], candidates=candidates)
    objects = {o["oid"]: o for o in scene["objects"]}
    idmap = {int(k): i for i, k in enumerate(keys)}
    size = np.maximum(src[:, 3:] - src[:, :3], 0.02)
    ext = np.maximum(dst[:, 3:] - dst[:, :3], 0.02)
    sh = np.exp(
        -np.abs(np.log(np.sort(size)[:, None, :] / np.sort(ext)[None, :, :])).mean(2)
    )
    height = np.exp(-np.abs(np.log(size[:, None, 2] / ext[None, :, 2])))
    distance = np.linalg.norm(
        (src[:, None, :3] + src[:, None, 3:] - dst[None, :, :3] - dst[None, :, 3:])
        * 0.5,
        axis=-1,
    )
    old = np.array([overlaps(box, dst) for box in src])
    real = [p for p in candidates if p["origin"] in ("ground", "mask")]
    rb = np.array([p["box"] for p in real]).reshape(-1, 6)
    labels = []
    objectness = []
    for b in dst:
        ov = overlaps(b, rb)
        members = np.flatnonzero(ov > 0.22)
        s = np.array(
            [
                float(real[j]["explicit"]) * 0.15
                + 0.15 * min(1, real[j]["views"] / 3)
                + 0.70 * ov[j]
                for j in members
            ]
        )
        j = members[s.argmax()] if len(s) else None
        labels.append(real[j]["name"] if j is not None else "")
        objectness.append(float(s.max(initial=0)))
    sem = np.array(
        [[same_class(n, {label}) and bool(label) for label in labels] for n in names],
        float,
    )
    real = np.asarray(objectness)
    appearance = np.clip((values + 0.08) / 0.92, 0, 1)
    # The unnormalized descriptor score matters, as does its margin over similar source instances.
    competitor = (
        np.partition(appearance, -2, axis=0)[-2] if len(src) > 1 else np.zeros(len(dst))
    )
    relative = np.clip(0.50 + (appearance - competitor) / 0.33, 0, 1)
    proximity = np.maximum(old, np.exp(-distance / 0.24))
    similar = (
        0.55 * appearance
        + 0.18 * sh
        + 0.07 * height
        + 0.08 * sem
        + 0.07 * relative
        + 0.05 * real
    )
    similar[:, views == 0] = 0
    score = similar + 0.085 * proximity + 0.04 * old
    chosen = []
    for j in np.argsort(-(real + 0.23 * consistency + 0.13 * (views > 1))):
        if views[j] and (not chosen or overlaps(dst[j], dst[chosen]).max() < 0.43):
            chosen.append(j)
    chosen = np.array(chosen, int)
    elig = np.array([n not in STATIC for n in names])
    ix = np.flatnonzero(elig)
    if len(ix):
        rr, cc = linear_sum_assignment(
            np.column_stack((score[ix][:, chosen], np.full((len(ix), len(ix)), 0.49))),
            maximize=True,
        )
        assigned = {
            int(ix[i]): int(chosen[j]) for i, j in zip(rr, cc) if j < len(chosen)
        }
    else:
        assigned = {}
    near = old > 0.36
    local = np.max(np.where(near, appearance, 0.0), axis=1)
    staying = np.max(np.where(near, similar + 0.08 * proximity, 0.0), axis=1)
    unique = np.max(similar * elig[:, None], axis=0)
    stationary = np.max(appearance * proximity * elig[:, None], axis=0)
    need = np.clip((0.80 - staying) / 0.48, 0, 1)
    transfer = np.max(
        similar * (1 - np.minimum(old * 2.0, 1.0)) * need[:, None] * elig[:, None],
        axis=0,
    )
    occupied = np.zeros(len(dst))
    for i, j in assigned.items():
        occupied = np.maximum(
            occupied,
            overlaps(dst[j], dst) * np.clip((similar[i, j] - 0.38) / 0.53, 0, 1),
        )
    source = []
    for key, p in objects.items():
        i = idmap[key]
        fits = poses.get(str(key), {}).get("verified", [])
        rows = []
        proposals = []
        for k, e in zip(("base", "room"), p["nominations"]):
            if e.get("type") == "moved":
                proposals.append((np.array(e["bbox"]), k))
        proposals.extend((np.array(f["box"]), "rigid") for f in fits[:2])
        if i in assigned:
            proposals.append((dst[assigned[i]], "assigned"))
        mask = (distance[i] > 0.10) & (old[i] < 0.85) & (views > 0)
        indices = np.flatnonzero(mask)
        order = indices[np.argsort(-similar[i, indices])[:3]]
        proposals.extend((dst[j], "search") for j in order)
        proposals.append((np.asarray(p["original"]), "old"))
        for bound, kind in proposals:
            match = overlaps(bound, dst)
            valid = np.flatnonzero(match > 0.18)
            if len(valid):
                j = int(valid[np.argmax(0.7 * match[valid] + 0.3 * similar[i, valid])])
                strength = float(match[j])
            else:
                j = int(match.argmax())
                strength = 0.0
            aligned = float(
                max(
                    (
                        f["fit"]
                        * min(1.0, overlaps(bound, np.array([f["box"]]))[0] / 0.60)
                        for f in fits
                    ),
                    default=0.0,
                )
            )
            sift = float(
                max(
                    (
                        min(1, f["support"] / 4)
                        * min(1.0, overlaps(bound, np.array([f["box"]]))[0] / 0.60)
                        for f in fits
                    ),
                    default=0.0,
                )
            )
            rows.append(
                dict(
                    box=bound.tolist(),
                    kind=kind,
                    sim=float(appearance[i, j]) * min(1.0, strength / 0.42),
                    relative=float(relative[i, j]),
                    shape=float(sh[i, j]),
                    semantic=float(sem[i, j]),
                    score=float(similar[i, j]),
                    over=float(old[i, j]),
                    travel=float(distance[i, j]),
                    change=float(appearance[i, j] - local[i]),
                    strength=strength,
                    fit=aligned,
                    sift=sift,
                    quality=float(consistency[j]),
                    local=float(local[i]),
                    object=float(real[j]),
                )
            )
        source.append(dict(obj=p, hypotheses=rows))
    later = []
    for p in candidates:
        ov = overlaps(np.asarray(p["box"]), dst)
        j = int(ov.argmax())
        support = min(1.0, ov[j] / 0.55)
        later.append(
            dict(
                p,
                gal=float(unique[j]) * support,
                gal_near=float(stationary[j]) * support,
                gal_move=float(transfer[j]) * support,
                gal_assigned=float(occupied[j]) * support,
                repeat=float(consistency[j]),
                ngallery=int(views[j]),
                gallery_box=dst[j].tolist(),
            )
        )
    return dict(objects=source, candidates=later)
