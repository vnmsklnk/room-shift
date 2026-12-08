"""Coarse gravity-aligned template search on the observed and newly occupied voxels."""

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from scene_changes.geometry import fit_at, yaw


class ShapeSearch:
    def __init__(self, cloud, changed):
        self.step = max(0.08, float(np.max(np.ptp(cloud, axis=0))) / 180)
        self.origin = cloud.min(0) - 0.30
        ijk = np.rint((cloud - self.origin) / self.step).astype(int)
        shape = ijk.max(0) + 5
        volume = np.zeros(shape, np.float32)
        for mask, weight in [(np.ones(len(cloud), bool), 0.40), (changed, 0.60)]:
            if not np.any(mask):
                continue
            empty = np.ones(shape, bool)
            empty[tuple(ijk[mask].T)] = False
            distance = distance_transform_edt(empty).astype(np.float32)
            volume += weight * np.exp(-0.5 * (distance / 1.05) ** 2)
        self.field = volume
        self.xy = np.indices(shape[:2], dtype=int)
        self.shape = shape

    def poses(self, obj):
        if obj.free < 0.095 or len(obj.src) < 12:
            return []
        center = (obj.box[:3] + obj.box[3:]) / 2
        sample = obj.src[
            np.linspace(0, len(obj.src) - 1, min(85, len(obj.src)), dtype=int)
        ]
        relative = sample - center
        z = int(round((center[2] - self.origin[2]) / self.step))
        out = []
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            rot = yaw(angle)
            offsets = np.unique(
                np.rint(relative @ rot.T / self.step).astype(int), axis=0
            )
            score = np.zeros(self.shape[:2], np.float32)
            for dx, dy, dz in offsets:
                if not 0 <= z + dz < self.shape[2]:
                    continue
                x0, x1 = max(0, -dx), min(self.shape[0], self.shape[0] - dx)
                y0, y1 = max(0, -dy), min(self.shape[1], self.shape[1] - dy)
                if x0 < x1 and y0 < y1:
                    score[x0:x1, y0:y1] += self.field[
                        x0 + dx : x1 + dx, y0 + dy : y1 + dy, z + dz
                    ]
            score /= len(offsets)
            peaks = (score == maximum_filter(score, size=7)) & (score > 0.36)
            x, y = np.where(peaks)
            for i in np.argsort(-score[x, y])[:4]:
                dest = self.origin + self.step * np.array([x[i], y[i], z])
                out.append(fit_at(rot, center, dest))
        return out
