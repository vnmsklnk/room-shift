"""Use size, mobility and independent instance matches to distinguish relocation from removal."""

from scene_changes.data import STATIC
from scene_changes.features.proposals import canonical


def mobility_class(label):
    n = canonical(label.lower()).replace("-", " ")
    if n in STATIC or any(
        s in n
        for s in (
            "radiator",
            "cupboard",
            "wardrobe",
            "counter",
            "cabinet",
            "socket",
            "wall",
            "curtain rod",
            "doorframe",
            "bathtub",
            "shower",
            "sink",
            "toilet",
            "refrigerator",
        )
    ):
        return -0.65
    if any(
        s in n
        for s in (
            "chair",
            "stool",
            "ottoman",
            "table",
            "bench",
            "armchair",
            "sofa",
            "cart",
            "trolley",
            "seat",
            "footstool",
            "pouf",
            "vacuum",
            "suitcase",
            "laundry basket",
            "trash",
            "bin",
        )
    ):
        return 0.90
    if any(
        s in n
        for s in (
            "pillow",
            "cushion",
            "box",
            "bag",
            "basket",
            "plant",
            "lamp",
            "monitor",
            "fan",
        )
    ):
        return 0.20
    return 0.0
