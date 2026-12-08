"""Reference geometry shared by the graph predictors."""

from functools import lru_cache

import numpy as np

from scene_changes.data import reference


@lru_cache(maxsize=2)
def reference_boxes(scan):
    _, points, ids = reference(scan)
    boxes = {}
    for i in np.unique(ids):
        p = points[ids == i]
        boxes[int(i)] = np.r_[p.min(axis=0), p.max(axis=0)].tolist()
    return boxes
