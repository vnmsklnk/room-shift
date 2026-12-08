"""Relationships used by the graph predictor and its scorer."""

SUPPORT = (
    "standing on",
    "lying on",
    "supported by",
    "hanging on",
    "leaning against",
    "inside",
    "standing in",
    "lying in",
    "hanging in",
)
SPATIAL = ("left", "right", "front", "behind", "close by")
LABELS = (
    *[r for r in SUPPORT if r not in {"inside", "hanging in"}],
    "attached to",
    *SPATIAL,
)
