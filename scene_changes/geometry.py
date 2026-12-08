"""Surface evidence and rigid transformations estimated from RGB-D alone."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from scene_changes.data import Sequence, project, transform
from scene_changes.features.proposals import bbox


def lab(bgr):
    colors = cv2.cvtColor(bgr[:, None, :].astype(np.uint8), cv2.COLOR_BGR2LAB)[:, 0]
    return colors.astype("f") * [0.0016, 0.0032, 0.0032]


def correspondences(rd, vd):
    cv2.setRNGSeed(2026)
    idx = cv2.flann_Index(rd.astype("f"), dict(algorithm=1, trees=4))
    ids, dist = idx.knnSearch(vd.astype("f"), 4, params=dict(checks=45))
    dist = np.sqrt(dist)
    take = (dist < 245) & (dist < 1.10 * dist[:, :1] + 12)
    vi, j = np.where(take)
    return ids[vi, j], vi, dist[vi, j]


def rigid(x, y):
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    s = np.eye(3)
    s[-1, -1] = np.linalg.det(vt.T @ u.T)
    r = vt.T @ s @ u.T
    out = np.eye(4)
    out[:3, :3] = r
    out[:3, 3] = y.mean(0) - x.mean(0) @ r.T
    return out


def scene_adjust(x, y):
    # Revisit -> reference, fitted only to mutually nearby local features.
    ok = np.linalg.norm(x - y, axis=1) < 0.20
    x, y = x[ok], y[ok]
    pose = np.eye(4)
    for radius in (0.14, 0.09, 0.055):
        if len(x) < 20:
            break
        delta = np.median(x - y, axis=0)
        keep = np.linalg.norm(x - y - delta, axis=1) < radius
        x, y = x[keep], y[keep]
        if len(x) >= 20:
            pose = rigid(y, x)
            if np.linalg.norm(pose[:3, 3]) > 0.25:
                return np.eye(4)
    return pose


def free_space(scan, points, world, steps=135):
    # A vote for empty space requires a measured surface behind this location.
    seq = Sequence(scan)
    free, surface = np.zeros((2, len(points)), np.int16)
    for frame in seq.frames(3, steps):
        pose = world @ seq.pose(frame) @ seq.ed
        if not np.isfinite(pose).all():
            continue
        cam = transform(points, np.linalg.inv(pose))
        u, v = np.rint(project(cam, seq.kd)).astype(int).T
        h, w = seq.depth_shape
        ok = (cam[:, 2] > 0.18) & (u >= 1) & (v >= 1) & (u < w - 1) & (v < h - 1)
        ids = np.flatnonzero(ok)
        z = seq.depth(frame)[v[ids], u[ids]]
        delta = z - cam[ids, 2]
        tol = 0.055 + 0.012 * cam[ids, 2]
        free[ids] += delta > tol
        surface[ids] += abs(delta) < tol
    seq.zip.close()
    return (free >= 1) & (free > surface)


def yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def fit_at(r, src, dest):
    p = np.eye(4)
    p[:3, :3] = r
    p[:3, 3] = dest - r @ src
    return p


def axis(points):
    cov = np.cov(points[:, :2].T)
    vector = np.linalg.eigh(cov)[1][:, -1]
    return np.arctan2(vector[1], vector[0])


def sift_poses(x, y, dist, rng):
    if len(x) < 2:
        return []
    # Collapse repeated votes from near-identical views before sampling hypotheses.
    keys = np.round(np.c_[x, y] / 0.035).astype(int)
    order = np.argsort(dist, kind="stable")
    _, first = np.unique(keys[order], axis=0, return_index=True)
    order = order[np.sort(first)][:450]
    x, y, dist = x[order], y[order], dist[order]
    n = len(x)
    if n < 2:
        return []
    weights = np.exp(-((dist / 200) ** 2))
    a, b = rng.choice(n, (2, 750), replace=True, p=weights / weights.sum())
    dx, dy = x[b] - x[a], y[b] - y[a]
    ok = (
        (np.linalg.norm(dx[:, :2], axis=1) > 0.055)
        & (abs(np.linalg.norm(dx, axis=1) - np.linalg.norm(dy, axis=1)) < 0.075)
        & (abs(dx[:, 2] - dy[:, 2]) < 0.075)
    )
    angles = np.arctan2(dy[ok, 1], dy[ok, 0]) - np.arctan2(dx[ok, 1], dx[ok, 0])
    anchors = np.r_[a[ok], np.arange(min(80, n))]
    angles = np.r_[angles, np.zeros(min(80, n))]
    c, s = np.cos(angles), np.sin(angles)
    ox = x[None, :, 0] - x[anchors, None, 0]
    oy = x[None, :, 1] - x[anchors, None, 1]
    ex = c[:, None] * ox - s[:, None] * oy + y[anchors, None, 0] - y[None, :, 0]
    ey = s[:, None] * ox + c[:, None] * oy + y[anchors, None, 1] - y[None, :, 1]
    ez = (x[:, 2] - y[:, 2])[None, :] - (x[anchors, 2] - y[anchors, 2])[:, None]
    error = ex**2 + ey**2 + ez**2
    votes = (np.maximum(0, 1 - error / 0.075**2) * weights).sum(1)
    poses = []
    center = x.mean(0)
    for i in np.argsort(-votes):
        if votes[i] < 0.8:
            break
        selected = error[i] < 0.075**2
        if (
            np.count_nonzero(selected) >= 4
            and np.linalg.norm(np.ptp(x[selected], axis=0)) > 0.12
        ):
            p = rigid(x[selected], y[selected])
        else:
            p = fit_at(yaw(angles[i]), x[anchors[i]], y[anchors[i]])
        if all(
            np.linalg.norm(transform(center, p) - transform(center, other)) > 0.09
            or np.linalg.norm(p[:3, :3] - other[:3, :3]) > 0.65
            for other, _ in poses
        ):
            poses.append((p, float(votes[i])))
            if len(poses) >= 6:
                break
    return poses


@dataclass
class Surface:
    xyz: np.ndarray
    color: np.ndarray
    tree: cKDTree

    @classmethod
    def from_points(cls, xyz, color):
        return cls(xyz, color, cKDTree(np.c_[xyz, color]))

    def distances(self, p, color, limit=0.25):
        d, j = self.tree.query(np.c_[p, color], distance_upper_bound=limit)
        return d, j


def support(dist):
    return float(np.mean(np.exp(-(np.minimum(dist, 0.25) ** 2) / (2 * 0.060**2))))


def refine(src, color, target, pose):
    for radius in (0.15, 0.10, 0.075):
        now = transform(src, pose)
        dist, idx = target.distances(now, color, radius)
        good = np.isfinite(dist)
        if good.sum() < max(8, 0.15 * len(src)):
            break
        x, y = now[good], target.xyz[idx[good]]
        # Yaw and translation ICP, constrained by indoor gravity.
        cov = (x - x.mean(0)).T @ (y - y.mean(0))
        angle = np.clip(
            np.arctan2(cov[0, 1] - cov[1, 0], cov[0, 0] + cov[1, 1]), -0.18, 0.18
        )
        pose = fit_at(yaw(angle), x.mean(0), y.mean(0)) @ pose
    return pose


def template_poses(src, dst, src_box, dst_box):
    ar = axis(dst) - axis(src)
    sc = (src_box[:3] + src_box[3:]) / 2
    dc = (dst_box[:3] + dst_box[3:]) / 2
    for angle in [0, np.pi / 2, np.pi, -np.pi / 2, ar, ar + np.pi]:
        r = yaw(angle)
        rb = bbox(src @ r.T)
        yield fit_at(r, sc, dc + (sc @ r.T - (rb[:3] + rb[3:]) / 2))
