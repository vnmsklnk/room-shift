"""Load detector and spatial-relation thresholds from the run configuration."""

import math
import os
from functools import lru_cache
from pathlib import Path

import yaml

from scene_changes.paths import ROOT

DETECTION_SCORES = (
    "motion",
    "extra_motion",
    "removal",
    "reservation_reference",
    "reservation_revisit",
    "added_reference",
    "added_revisit",
)
DETECTION_RATIOS = (
    "hidden_discount",
    "minimum_source_visibility",
    "extent_blend",
    "addition_overlap",
)
DEFAULT_MINIMUM_SOURCE_VISIBILITY = 0.50
SPATIAL_MODES = ("move", "addition")
SPATIAL_AXES = ("left_right", "front_behind", "close_by")


def _fields(section, expected, label):
    if not isinstance(section, dict) or set(section) != set(expected):
        raise ValueError(
            f"{label} must contain exactly these fields: {', '.join(expected)}"
        )
    return section


def _ratio(value, label):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a number from 0 to 1")


@lru_cache(maxsize=1)
def load_settings():
    path = Path(os.environ.get("ROOMSHIFT_RUN_CONFIG") or ROOT / "config.yaml")
    with path.open(encoding="utf-8") as handle:
        try:
            data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    settings = _fields(data, ("detection", "spatial_relations"), str(path))
    detection = settings["detection"]
    if isinstance(detection, dict):
        detection.setdefault(
            "minimum_source_visibility", DEFAULT_MINIMUM_SOURCE_VISIBILITY
        )
    _fields(
        detection,
        (*DETECTION_SCORES, *DETECTION_RATIOS, "reservation_limit", "moved_scale"),
        "detection",
    )
    for key in DETECTION_SCORES:
        value = detection[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"detection.{key} must be a finite number")
    for key in DETECTION_RATIOS:
        _ratio(detection[key], f"detection.{key}")
    limit = detection["reservation_limit"]
    if type(limit) is not int or limit <= 0:
        raise ValueError("detection.reservation_limit must be a positive integer")
    scale = detection["moved_scale"]
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("detection.moved_scale must be a positive finite number")
    spatial = _fields(settings["spatial_relations"], SPATIAL_MODES, "spatial_relations")
    for mode, thresholds in spatial.items():
        name = f"spatial_relations.{mode}"
        for axis, value in _fields(thresholds, SPATIAL_AXES, name).items():
            _ratio(value, f"{name}.{axis}")
    return settings
