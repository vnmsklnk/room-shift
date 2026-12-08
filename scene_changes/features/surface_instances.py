"""Extract object-scale components on surfaces not explained by the reference scene."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from scene_changes.features.observed_scene import overlaps
from scene_changes.features.proposals import bbox


def groups(points, color, feature, changed, structure, old_instance, distance, visible):
    n = len(points)
    tree = cKDTree(points)
    d, j = tree.query(points, k=11, distance_upper_bound=0.075)
    i = np.broadcast_to(np.arange(n)[:, None], d.shape)
    keep = (i < j) & (d < 0.075)
    l, r = i[keep], j[keep]
    dc = np.linalg.norm(color[l] - color[r], axis=1)
    sim = np.einsum("ij,ij->i", feature[l], feature[r])
    cost = dc / 100.0 + 0.65 * (1 - sim)
    known = old_instance > 0
    seed = (changed > 0.48) & (visible > 0.12)
    proposals = []
    # Foreground subtraction splits touching furniture. Appearance edges preserve a
    # smaller item placed on a large support such as a desk or bed.
    regions = (
        (~structure & ((changed > 0.16) | (~known)), 0.69),
        (~structure & ((changed > 0.30) | (~known)), 1.24),
        (~structure & ((changed > 0.43) | (distance > 0.065)), 1.85),
        (~structure, 0.49),
        ((changed > 0.59) & ~structure, 3.0),
    )
    for mask, cut in regions:
        use = mask[l] & mask[r] & (cost < cut)
        graph = coo_matrix(
            (np.ones(int(use.sum()), np.uint8), (l[use], r[use])), shape=(n, n)
        ).tocsr()
        _, labels = connected_components(graph, directed=False)
        ids = np.flatnonzero(mask)
        order = ids[np.argsort(labels[ids])]
        for idx in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
            if not 19 <= len(idx) <= 10500 or np.mean(visible[idx]) < 0.20:
                continue
            if np.mean(seed[idx]) < 0.12 and np.mean(~known[idx]) < 0.38:
                continue
            b = bbox(points[idx], 0.012, 0.025)
            size = np.sort(b[3:] - b[:3])
            if size[1] < 0.058 or size[2] > 3.1 or size[0] < 0.055 and size[1] > 0.8:
                continue
            proposals.append((idx, b))
    # Distinct geometry, before scoring it for a change.
    result = []
    allboxes = np.array([b for _, b in proposals]).reshape(-1, 6)
    kept = []
    for k in sorted(range(len(proposals)), key=lambda k: -len(proposals[k][0])):
        if kept and overlaps(allboxes[k], allboxes[kept]).max() > 0.74:
            continue
        kept.append(k)
        result.append(proposals[k])
    return result
