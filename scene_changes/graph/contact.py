"""Sample reference surfaces for the support rules."""

from functools import lru_cache

import numpy as np

from scene_changes.data import reference


@lru_cache(maxsize=3)
def surface_samples(scan):
    _, xyz, labels = reference(scan)
    rng = np.random.default_rng(42)
    result = {}
    for i in np.unique(labels):
        points = xyz[labels == i]
        if len(points) > 1600:
            points = points[rng.choice(len(points), 1600, replace=False)]
        result[int(i)] = points
    return result
