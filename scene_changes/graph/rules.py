"""Update an incident graph with reference supports, RGB-D surfaces and a frozen VLM."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtr

from scene_changes.data import alignment, reference, transform
from scene_changes.features.observed_scene import overlaps
from scene_changes.features.proposals import bbox, iou
from scene_changes.features.space_instances import regions
from scene_changes.graph.boxes import reference_boxes
from scene_changes.graph.contact import surface_samples
from scene_changes.graph.coverage import coverage_measurements
from scene_changes.graph.nodes import build_inventory
from scene_changes.graph.reference import FLAT, PARENTS, SURFACES, name_match
from scene_changes.graph.registration import (
    added_surface,
    fit_template,
    source_templates,
)
from scene_changes.graph.vision import category_observation, review_additions
from scene_changes.graph.vocabulary import LABELS
from scene_changes.paths import WORK
from scene_changes.settings import SPATIAL_AXES, load_settings

STRUCTURE = {"floor", "wall", "ceiling"}

# Visibility and surface geometry
REGION_BOX_TRIM_QUANTILE = 0.001
REGION_BOX_PADDING_M = 0.005
MIN_VISIBILITY_HIT_COUNT = 10
MIN_VISIBILITY_NEAR_FRACTION = 0.05
VISIBILITY_WITH_DEPTH_HITS = 0.68
SURFACE_REGION_MIN_IOU = 0.20
SURFACE_REGION_RELATIVE_IOU = 0.70
SURFACE_REGION_IOU_EXPONENT = 4
STRONG_TEMPLATE_FIT = 0.5
VISIBILITY_WITH_STRONG_TEMPLATE = 0.8
WEAK_TEMPLATE_FIT = 0.14
WEAK_TEMPLATE_COVERAGE = 0.10
WEAK_TEMPLATE_VISIBILITY_SCALE = 0.5

# Support relations
FOOTPRINT_SAMPLE_FRACTIONS = (0.18, 0.5, 0.82)
FOOTPRINT_CONTACT_SCALE_M = (0.10, 0.10, 0.12)
MAX_SUPPORT_GAP_M = 0.44
SUPPORT_HEIGHT_DECAY_M = 0.11
SIBLING_HEIGHT_DECAY_M = 0.12
SIBLING_HORIZONTAL_DECAY_M = 0.45
MATCHED_SUPPORT_GAP_DECAY_M = 0.14
SUPPORT_GAP_DECAY_M = 0.10
REVIEWED_SUPPORT_SCORE_MULTIPLIER = 1.70
MIN_SUPPORT_SCORE = 0.16
FRAGMENT_SUPPORT_CONFIDENCE_SCALE = 0.60
CONFIRMED_SUPPORT_MIN_CONFIDENCE = 0.92
MIN_ADDITION_SUPPORT_VOTES = 2
MIN_SUPPORT_EDGE_VISIBILITY = 0.18
MAX_SUPPORT_HEIGHT_SHIFT_M = 0.18

# Direction and proximity
DIRECTION_GAP_TARGET_M = 1
FLOOR_SUPPORT_DISTANCE_DECAY_M = 1.1
ADDED_OBJECT_UNCERTAINTY_SCALE = (0.65, 0.65, 3.0)
BOUNDS_SPATIAL_SIGMA_M = 0.055
SURFACE_SPATIAL_SIGMA_M = 0.05
MAX_REFERENCE_HEIGHT_SHIFT_M = 0.20
REFERENCE_HEIGHT_SPATIAL_SIGMA_M = 0.035


def geometry(row):
    ref, rev = row["reference"], row["revisit"]
    pose = alignment(ref, rev)
    with np.load(WORK / "dense-clouds" / (rev + ".npz")) as data:
        points = transform(data["p"], pose)
        colors = data["c"] / 255.0
    coverage = coverage_measurements(ref, rev, points)
    templates = source_templates(ref)
    names = (
        reference(ref, geometry=False)
        if any(n.get("type") == "added" for n in row["nodes"])
        else {}
    )
    masks = regions(rev, points)[0]
    boxes = np.array(
        [bbox(points[m], REGION_BOX_TRIM_QUANTILE, REGION_BOX_PADDING_M) for m in masks]
    ).reshape(-1, 6)
    tree = cKDTree(points)
    bounds, surfaces, visible = {}, {}, {}
    for node in row["nodes"]:
        k, name, kind = node["id"], node["name"], node.get("type")
        anchor = np.array(node["bbox"])
        bounds[k] = surfaces[k] = anchor
        visible[k] = 1.0
        if not kind:
            ev = coverage.get(str(k))
            if ev is None:
                continue
            strength = max(ev["near"], ev["coverage"][2])
            visible[k] = min(1.0, 0.05 + 3.4 * strength)
            if (
                ev["n"] > MIN_VISIBILITY_HIT_COUNT
                and ev["near"] > MIN_VISIBILITY_NEAR_FRACTION
            ):
                visible[k] = max(VISIBILITY_WITH_DEPTH_HITS, visible[k])
            if ev["robust"] is not None:
                bounds[k] = 0.65 * anchor + 0.35 * np.array(ev["robust"])
        if name in STRUCTURE:
            continue
        overlap = overlaps(bounds[k], boxes)
        best = overlap.max(initial=0)
        measured = bounds[k]
        if best > SURFACE_REGION_MIN_IOU:
            use = overlap >= max(
                SURFACE_REGION_MIN_IOU, SURFACE_REGION_RELATIVE_IOU * best
            )
            measured = np.average(
                boxes[use], axis=0, weights=overlap[use] ** SURFACE_REGION_IOU_EXPONENT
            )
        surfaces[k] = measured
        if kind == "added":
            bounds[k] = surfaces[k] = added_surface(
                name,
                anchor,
                measured,
                templates,
                names,
                reference_boxes(ref),
                points,
                colors,
                tree,
            )
            continue
        if k not in templates:
            continue
        matched = fit_template(
            templates[k], anchor, points, colors, tree, kind == "moved"
        )
        if matched:
            weight = np.clip(1.5 * matched["fit"], 0, 0.85)
            observed = (
                0.4 * np.array(matched["box"])
                + 0.35 * np.array(matched["visible"])
                + 0.25 * np.array(matched["surface"])
            )
            surfaces[k] = (1 - weight) * measured + weight * observed
            if not kind:
                if matched["fit"] > STRONG_TEMPLATE_FIT:
                    visible[k] = max(VISIBILITY_WITH_STRONG_TEMPLATE, visible[k])
                if (
                    matched["fit"] < WEAK_TEMPLATE_FIT
                    and matched["coverage"] < WEAK_TEMPLATE_COVERAGE
                ):
                    visible[k] *= WEAK_TEMPLATE_VISIBILITY_SCALE
    return bounds, surfaces, visible


def footprint_contact(child, parent_points):
    # Sample the footprint; chair legs and cabinet sides can touch a box without supporting it.
    fractions = np.array(FOOTPRINT_SAMPLE_FRACTIONS)
    x, y = np.meshgrid(
        *(lo + fractions * (hi - lo) for lo, hi in zip(child[:2], child[3:5]))
    )
    grid = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, child[2])))
    scale = np.array(FOOTPRINT_CONTACT_SCALE_M)
    delta = (grid[:, None, :] - parent_points[None, :, :]) / scale
    return np.exp(-0.5 * np.square(delta).sum(2).min(1)).mean()


def supports(nodes, changed, graph, boxes, visible, vision, cloud, previous, review):
    ref, edges = graph
    siblings = defaultdict(list)
    parents = defaultdict(dict)
    explicit = set()
    for a, b, r in sorted(edges):
        if r not in PARENTS:
            continue
        siblings[b].append((a, r))
        if a in nodes and b in nodes:
            parents[a][b] = 1.0
            if r in LABELS and (a in changed or b in changed):
                explicit.add((a, b, r))
    for a in changed:
        if parents[a]:
            continue
        x = boxes[a]
        answer = vision.get(str(a), {})
        second = review.get(str(a), {}) if changed[a] == "added" else {}
        reviewed_support = (
            second.get("name", "")
            if second.get("state") in ("clear", "separate")
            else ""
        )
        options = []
        for b, category in nodes.items():
            if b == a:
                continue
            y = boxes[b]
            gap = np.linalg.norm(
                np.maximum(0, np.maximum(x[:3] - y[3:], y[:3] - x[3:]))
            )
            if gap > MAX_SUPPORT_GAP_M:
                continue
            matches = name_match(answer.get("name", ""), category)
            peer_labels = [r for j, r in siblings[b] if name_match(nodes[a], ref[j])]
            if not (matches or peer_labels or category in SURFACES):
                continue
            footprint = footprint_contact(x, cloud[b]) if b in cloud else 0.0
            overlap_area = np.prod(
                np.maximum(0, np.minimum(x[3:5], y[3:5]) - np.maximum(x[:2], y[:2]))
                / np.maximum(0.005, x[3:5] - x[:2])
            )
            contact = max(
                footprint,
                overlap_area * np.exp(-abs(x[2] - y[5]) / SUPPORT_HEIGHT_DECAY_M),
            )
            prior = 0.0
            replacement = 0.0
            for j, r in siblings[b]:
                if j not in previous:
                    continue
                old = previous[j]
                xy = np.linalg.norm(
                    np.maximum(0, np.maximum(old[:2] - x[3:5], x[:2] - old[3:5]))
                )
                z = abs(old[2] - x[2])
                local = np.exp(
                    -z / SIBLING_HEIGHT_DECAY_M - xy / SIBLING_HORIZONTAL_DECAY_M
                )
                similar = name_match(nodes[a], ref[j])
                prior = max(prior, local * (1 if similar else 0.70))
                if j not in nodes:
                    replacement = max(replacement, iou(old, x))
            is_floor = category == "floor"
            if (
                not is_floor
                and matches
                and category
                in {"cabinet", "shelf", "bed", "sofa", "chair", "wardrobe", "wall"}
            ):
                contact = max(
                    contact, 0.65 * np.exp(-gap / MATCHED_SUPPORT_GAP_DECAY_M)
                )
            score = (
                0.52 * contact
                + 0.30 * prior
                + 0.18 * np.exp(-gap / SUPPORT_GAP_DECAY_M)
            ) * (0.48 + 0.38 * matches + 0.18 * bool(peer_labels)) + 0.48 * replacement
            if name_match(reviewed_support, category):
                score *= REVIEWED_SUPPORT_SCORE_MULTIPLIER
                if not matches:
                    score += 0.126 * contact
            options.append(
                (score, b, contact, prior, matches, peer_labels, replacement)
            )
        if not options:
            continue
        score, b, contact, prior, match, votes, replacement_overlap = max(
            options, key=lambda z: z[0]
        )
        if score < MIN_SUPPORT_SCORE:
            continue
        if nodes[b] == "floor":
            # Reference graph peers on the same physical floor explain extensive co-support.
            confidence = (
                0.24
                + 0.16 * contact
                + 0.10 * prior
                + 0.10 * bool(votes)
                + 0.055 * match
            )
        else:
            confidence = (
                0.35
                + 0.33 * contact
                + 0.27 * prior
                + 0.16 * match
                + 0.12 * bool(votes)
                + 0.22 * replacement_overlap
            )
        if changed[a] == "added":
            if second.get("state") in ("empty", "fragment"):
                confidence = min(1.0, confidence) * FRAGMENT_SUPPORT_CONFIDENCE_SCALE
            elif (
                second.get("state") == "clear"
                and match
                and nodes[b] != "floor"
                and name_match(second.get("name", ""), nodes[b])
            ):
                confidence = max(CONFIRMED_SUPPORT_MIN_CONFIDENCE, confidence)
        parents[a][b] = min(1.0, confidence)
        label = (
            Counter(votes).most_common(1)[0][0]
            if votes
            else answer.get("state")
            if match and answer.get("state") in LABELS
            else "lying on"
            if nodes[a] in FLAT
            else "standing on"
            if nodes[b] == "floor"
            else "supported by"
        )
        if label in LABELS:
            if changed[a] == "added":
                # Require agreement before reporting support for a new object.
                # Its geometric hypothesis still informs neighbours.
                confirmed = second.get("state") == "clear" and name_match(
                    second.get("name", ""), nodes[b]
                )
                if int(match) + bool(votes) + confirmed < MIN_ADDITION_SUPPORT_VOTES:
                    continue
            explicit.add((a, b, label))
    return parents, {
        e
        for e in explicit
        if min(visible[e[0]], visible[e[1]]) > MIN_SUPPORT_EDGE_VISIBILITY
    }


def adjust_support_heights(row, graph, previous, boxes, surfaces):
    nodes = {n["id"]: n for n in row["nodes"]}
    measurements = defaultdict(list)
    children = defaultdict(set)
    for k, b, r in graph[1]:
        if r not in PARENTS or b not in nodes or k not in nodes or k not in previous:
            continue
        children[b].add(k)
        if nodes[k].get("type") == "moved" and r in (
            "standing on",
            "lying on",
            "supported by",
        ):
            dz = boxes[k][2] - previous[k][2]
            if abs(dz) < MAX_SUPPORT_HEIGHT_SHIFT_M:
                measurements[b].append((k, dz))
    for b, values in measurements.items():
        for k in children[b]:
            if "type" in nodes[k]:
                continue
            center = (boxes[k][:2] + boxes[k][3:5]) / 2
            offsets = []
            weights = []
            for j, dz in values:
                distance = np.linalg.norm(center - (boxes[j][:2] + boxes[j][3:5]) / 2)
                offsets.append(dz)
                weights.append(1 / (0.4 + distance))
            dz = np.average(offsets, weights=weights)
            new = np.array(previous[k])[[2, 5]] + dz
            for geometry in (boxes, surfaces):
                box = geometry[k].copy()
                box[[2, 5]] = 0.5 * box[[2, 5]] + 0.5 * new
                geometry[k] = box


def spatial(x, y, sigma):
    low = ndtr((x[:3] - y[:3]) / sigma)
    high = ndtr((x[3:] - y[3:]) / sigma)
    gap = np.maximum(x[:3] - y[3:], y[:3] - x[3:])
    near = ndtr((DIRECTION_GAP_TARGET_M - abs(gap)) / sigma)
    pos, neg = low * high, (1 - low) * (1 - high)
    height = pos[2] + neg[2]
    return np.array(
        [
            pos[0] * near[0],
            neg[0] * near[0],
            pos[1] * near[1] * height,
            neg[1] * near[1] * height,
            np.prod(ndtr(-gap / sigma)),
        ]
    )


def relations(row, graph, bounds, surfaces, visible, vision, review):
    nodes = {n["id"]: n["name"] for n in row["nodes"]}
    changed = {n["id"]: n["type"] for n in row["nodes"] if "type" in n}
    before = {k: np.asarray(b) for k, b in reference_boxes(row["reference"]).items()}
    adjust_support_heights(row, graph, before, bounds, surfaces)
    cloud = surface_samples(row["reference"]).copy()
    for k in changed:
        if k in before and k in cloud:
            cloud[k] = cloud[k] + (bounds[k] - before[k]).reshape(2, 3).mean(0)
    parents, output = supports(
        nodes, changed, graph, bounds, visible, vision, cloud, before, review
    )
    pairs = (
        ("right", "left"),
        ("left", "right"),
        ("behind", "front"),
        ("front", "behind"),
        ("close by", "close by"),
    )
    thresholds = load_settings()["spatial_relations"]
    move = thresholds["move"]
    addition = thresholds["addition"]
    for a, b in combinations(sorted(nodes), 2):
        if (a not in changed and b not in changed) or {nodes[a], nodes[b]} & STRUCTURE:
            continue
        common = parents[a].keys() & parents[b].keys()
        if not common:
            continue
        w = max(parents[a][j] * parents[b][j] for j in common) * visible[a] * visible[b]
        added = changed.get(a) == "added" or changed.get(b) == "added"
        x, y = bounds[a], bounds[b]
        if added and any(nodes[j] == "floor" for j in common):
            gap = np.maximum(0, np.maximum(x[:2] - y[3:5], y[:2] - x[3:5]))
            w *= 0.55 + 0.45 * np.exp(
                -np.linalg.norm(gap) / FLOOR_SUPPORT_DISTANCE_DECAY_M
            )
        # Allow more vertical uncertainty at the contact surface of new objects.
        uncertainty = np.array(ADDED_OBJECT_UNCERTAINTY_SCALE) if added else 1.0
        p = 0.55 * spatial(x, y, BOUNDS_SPATIAL_SIGMA_M * uncertainty) + 0.45 * spatial(
            surfaces[a], surfaces[b], SURFACE_SPATIAL_SIGMA_M * uncertainty
        )
        if a in before and b in before:
            # The original heights remain informative after a predominantly horizontal move.
            xx, yy = bounds[a].copy(), bounds[b].copy()
            if (
                abs((xx - before[a])[[2, 5]].mean()) < MAX_REFERENCE_HEIGHT_SHIFT_M
                and abs((yy - before[b])[[2, 5]].mean()) < MAX_REFERENCE_HEIGHT_SHIFT_M
            ):
                for k, z in ((a, xx), (b, yy)):
                    z[[2, 5]] = before[k][[2, 5]]
                p[2:4] = (
                    0.6 * p[2:4]
                    + 0.4 * spatial(xx, yy, REFERENCE_HEIGHT_SPATIAL_SIGMA_M)[2:4]
                )
        for i, (r, inv) in enumerate(pairs):
            threshold = (addition if added else move)[SPATIAL_AXES[i // 2]]
            if w * p[i] > threshold:
                output.update(((a, b, r), (b, a, inv)))
    return sorted(output)


def predict_incident(pair, graph):
    nodes, targets = build_inventory(pair, graph[0], reference_boxes(pair["reference"]))
    row = {
        "reference": pair["reference"],
        "revisit": pair["revisit"],
        "nodes": list(nodes.values()),
        "relations": [],
    }
    if targets:
        prompts = [
            {"id": i, "name": nodes[i]["name"], "box": nodes[i]["bbox"]}
            for i in targets
        ]
        vision = category_observation(dict(row, targets=prompts))[1]
        review = review_additions(row)
        row["relations"] = relations(row, graph, *geometry(row), vision, review)
    return row
