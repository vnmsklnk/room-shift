"""Find an annotated reference instance among room-wide revisit candidates."""

from scene_changes.vision import ask

MATCH = """Track a particular reference instance through two indoor scans. Each row is independent. REF shows the original object inside the orange outline. OLD PLACE shows the same place later. A through E show candidate locations later, possibly from other camera angles. Look at material, colour pattern, shape, approximate size and surrounding furniture. Multiple similar instances may be present. Choose the most likely matching instance. Choose SAME for an object still at its original pose. Choose TURNED if it shifted or rotated significantly within the old outline. Choose GONE when the original object disappeared and no plausible match can be seen in the later views. Use UNSURE for insufficient visual evidence. Choose a letter only when its picture shows the desired instance. In the name field, return its category."""
ADDED = """Decide whether each highlighted object should be added to a room's instance inventory. BEFORE and AFTER show the same place at two times. AFTER2 shows another view of the proposed object. The row text gives the old annotated objects that could explain the region and possible alternative identities. Choose ADDED when the later pictures show a distinct recognizable whole object which has no matching earlier instance. This includes newly visible regions and separately visible objects that were previously grouped into a larger labelled surface. Choose OLD when an object of this kind already occupied this location as an inventoried instance. Choose PART when the outline selects a fragment, a wall, ceiling, floor, arbitrary surface or multiple unrelated things. Use UNSURE if a separate item cannot be identified. Identify the actual central item in the name field with one category noun."""


def match_rows(before, after, rows):
    states = ["SAME", "TURNED", "GONE", "UNSURE", "A", "B", "C", "D", "E"]
    result = []
    for start in range(0, len(rows), 3):
        group = rows[start : start + 3]
        images = []
        descriptions = []
        for obj, candidates in group:
            source = before.choose(obj.box)
            current = after.choose(obj.box, empty=True, like=source)
            panels = [before.crop(source), after.crop(current)]
            panels.extend(after.crop(after.choose(row[1])) for row in candidates)
            panels.extend(after.crop(None) for _ in range(7 - len(panels)))
            images.append(panels)
            descriptions.append(
                {"reference": obj.name, "locations": [c[2] for c in candidates]}
            )
        result.extend(
            ask(
                images,
                ["REF", "OLD PLACE", "A", "B", "C", "D", "E"],
                MATCH,
                descriptions,
                states,
            )
        )
    return result


def new_rows(before, after, rows):
    result = []
    for start in range(0, len(rows), 5):
        group = rows[start : start + 5]
        images = []
        descriptions = []
        for _, item, context in group:
            v = after.choose(item.box)
            images.append(
                [
                    before.crop(before.choose(item.box, empty=True, like=v)),
                    after.crop(v),
                    after.crop(after.choose(item.box, avoid=v)),
                ]
            )
            descriptions.append(context)
        result.extend(
            ask(
                images,
                ["BEFORE", "AFTER", "AFTER2"],
                ADDED,
                descriptions,
                ["ADDED", "OLD", "PART", "UNSURE"],
            )
        )
    return result
