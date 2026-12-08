"""Non-parametric transfer of reference identities to revisit DINOv2 surface patches."""

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from scene_changes.data import STATIC
from scene_changes.features.proposals import Proposal, bbox, canonical


def transfer(rf, reference_ids, target, cloud, token_ids, names):
    # Balance the exemplar bank so a densely sampled floor does not swamp small objects.
    bank = []
    for oid in np.unique(reference_ids):
        ids = np.flatnonzero(reference_ids == oid)
        bank.extend(ids[np.linspace(0, len(ids) - 1, min(len(ids), 450), dtype=int)])
    bank = np.asarray(bank)
    available = min(9, len(bank))
    index = cv2.flann_Index(
        np.ascontiguousarray(rf[bank], dtype="f"), dict(algorithm=1, trees=5)
    )
    near, dist = index.knnSearch(
        np.ascontiguousarray(target.f, dtype="f"), available, params=dict(checks=64)
    )
    cosine = 1 - dist * 0.5
    owners = reference_ids[bank[near]]
    weights = np.exp(11 * (cosine - cosine[:, :1]))
    weights /= weights.sum(1, keepdims=True)
    target.votes = owners, weights
    labels = sorted({canonical(n) for n in names.values()})
    lookup = np.full(max(max(names), int(reference_ids.max())) + 2, len(labels))
    for oid, name in names.items():
        lookup[oid] = labels.index(canonical(name))
    target.class_codes = lookup
    category = lookup[owners]
    votes = np.zeros((len(target.p), len(labels) + 1), np.float32)
    np.add.at(votes, (np.arange(len(votes))[:, None], category), weights)
    winner = votes.argmax(1)
    reliable = (votes.max(1) > 0.47) & (cosine[:, 0] > 0.42)
    links = cKDTree(target.p).query_pairs(0.12, output_type="ndarray")
    u, v = links.T
    retain = reliable[u] & reliable[v] & (winner[u] == winner[v])
    u, v = u[retain], v[retain]
    affinity = np.einsum("ni,ni->n", target.f[u], target.f[v])
    graph = coo_matrix(
        (np.ones((affinity > 0.37).sum()), (u[affinity > 0.37], v[affinity > 0.37])),
        shape=(len(votes), len(votes)),
    )
    _, groups = connected_components(graph, directed=False)
    membership = np.r_[groups, -1][token_ids]
    found = []
    for group in np.flatnonzero(np.bincount(groups) >= 8):
        token = np.flatnonzero(groups == group)
        label = int(winner[token[0]])
        if label >= len(labels) or labels[label] in STATIC:
            continue
        ids = np.flatnonzero(membership == group)
        if len(ids) < 32:
            continue
        b = bbox(cloud[ids], 0.012, 0.025)
        size = np.sort(b[3:] - b[:3])
        if size[2] > 3.8 or size[1] < 0.06:
            continue
        found.append(
            Proposal(
                ids,
                b,
                labels[label],
                float(votes[token, label].mean()),
                0,
                {labels[label]},
            )
        )
    return found


def refine_visual(obj, target, pose):
    if len(obj.tp) < 6:
        return pose
    for radius in (0.16, 0.105, 0.07):
        p = obj.tp @ pose[:3, :3].T + pose[:3, 3]
        distances, j = target.tree.query(p, k=10, distance_upper_bound=radius * 1.6)
        sims = np.einsum(
            "ni,nki->nk", obj.tf, target.f[np.minimum(len(target.p) - 1, j)]
        )
        s = np.maximum(0, (sims - 0.27)) ** 2 * np.exp(-0.5 * (distances / radius) ** 2)
        i = s.argmax(1)
        w = s[np.arange(len(s)), i]
        good = w > 0.035
        if good.sum() < 6:
            break
        w = w[good]
        x = p[good]
        y = target.p[j[np.arange(len(s)), i][good]]
        xc, yc = np.average(x, axis=0, weights=w), np.average(y, axis=0, weights=w)
        cov = ((x - xc) * w[:, None]).T @ (y - yc)
        angle = np.clip(
            np.arctan2(cov[0, 1] - cov[1, 0], cov[0, 0] + cov[1, 1]), -0.23, 0.23
        )
        from scene_changes.geometry import fit_at, yaw

        pose = fit_at(yaw(angle), xc, yc) @ pose
    return pose
