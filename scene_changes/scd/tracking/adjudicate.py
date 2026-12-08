"""Use photographed object evidence for ambiguous inventory assignments."""

from scene_changes.features.proposals import iou
from scene_changes.vision import check_reference


def inspect_reference(records, assigned, before, after):
    questions = []
    for obj, choices in records:
        state, b, _ = assigned.get(obj.oid, ("unsure", None, 0.0))
        vacancy = obj.free / max(0.035, obj.free + obj.near)
        if (
            state == "removed"
            or (obj.free > 0.095 and (vacancy > 0.29 or obj.original_visual < 0.23))
            or (
                state == "unsure"
                and obj.surround > 0.54
                and obj.near < 0.34
                and obj.original_visual < 0.26
            )
        ):
            unique = []
            if state == "moved":
                unique.append((1.0, b, True))
            for choice in sorted(choices, key=lambda row: -row[0]):
                if not any(iou(choice[1], other[1]) > 0.30 for other in unique):
                    unique.append(choice)
                if len(unique) >= 2:
                    break
            questions.append((obj, unique))
        obj.advice = ("unsure", None)
    answers = check_reference(before, after, questions)
    for (obj, choices), ans in zip(questions, answers):
        state = ans["state"]
        if state in ("A", "B"):
            i = ("A", "B").index(state)
            obj.advice = (
                ("target", choices[i][1]) if i < len(choices) else ("unsure", None)
            )
        else:
            obj.advice = (state, None)
