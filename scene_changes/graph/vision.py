"""Read support categories and review proposed additions in RGB views."""

import cv2
import numpy as np

from scene_changes.data import alignment
from scene_changes.vision import Views, ask

CATEGORY_STATES = (
    "standing on",
    "lying on",
    "hanging on",
    "attached to",
    "supported by",
    "unsure",
)
CATEGORY_PROMPT = """Each row shows two views of ONE named object in the orange rectangle in an indoor room.
Identify the physical object or surface that directly supports or anchors it. In name return
the support category, e.g. table, shelf, floor, bed, wall, or unknown. State describes how
the marked object is supported: standing on for resting upright/on its base, lying on for
lying flat/sideways on another object, hanging on for a suspended item, attached to for a
fixed or mounted item, supported by for other visible support, unsure if not identifiable.
Use visible physical contact, object orientation and indoor context."""


def category_observation(row):
    cv2.setNumThreads(1)
    result = {}
    if not row["targets"]:
        return row["revisit"], result
    v = Views(row["revisit"], alignment(row["reference"], row["revisit"]))
    try:
        items = []
        for e in row["targets"]:
            box = np.array(e["box"])
            first = v.choose(box)
            if first is not None:
                items.append((e, [v.crop(first), v.crop(v.choose(box, avoid=first))]))
        for i in range(0, len(items), 4):
            group = items[i : i + 4]
            answers = ask(
                [im for _, im in group],
                ["View A", "View B"],
                CATEGORY_PROMPT,
                [e["name"] for e, _ in group],
                list(CATEGORY_STATES),
            )
            result.update(
                {str(e["id"]): ans for (e, _), ans in zip(group, answers, strict=True)}
            )
    finally:
        v.close()
    return row["revisit"], result


OBJECT_PROMPT = """Each row marks one proposed indoor scene graph object in two current camera views. The third view shows the same location earlier. Examine whether the rectangle tightly describes one distinct, countable object whose supporting surface or attachment can be seen. Say clear for a distinct object with clear support, separate for a distinct object with hidden/uncertain support, fragment for part of a larger piece of furniture or undifferentiated clutter, empty if the named object is not recognizable, or unsure. Use name for the category of the direct physical support or anchor (floor, table, shelf, etc.), or unknown. A named pillow on a sofa is a separate object when its outline is clear."""


def review_additions(row):
    ns = [n for n in row["nodes"] if n.get("type") == "added"]
    out = {}
    if not ns:
        return out
    old = Views(row["reference"], np.eye(4))
    now = Views(row["revisit"], alignment(row["reference"], row["revisit"]))
    try:
        for i in range(0, len(ns), 4):
            chunk = ns[i : i + 4]
            ims = []
            for n in chunk:
                b = np.asarray(n["bbox"])
                v = now.choose(b)
                ims.append(
                    [
                        now.crop(v),
                        now.crop(now.choose(b, avoid=v)),
                        old.crop(old.choose(b, like=v, empty=True)),
                    ]
                )
            ans = ask(
                ims,
                ["Current A", "Current B", "Earlier"],
                OBJECT_PROMPT,
                [n["name"] for n in chunk],
                ["clear", "separate", "fragment", "empty", "unsure"],
            )
            out.update({str(n["id"]): a for n, a in zip(chunk, ans, strict=True)})
    finally:
        old.close()
        now.close()
    return out
