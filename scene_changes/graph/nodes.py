"""Apply change events to the reference inventory while retaining its instance IDs."""


def build_inventory(pair, reference_names, reference_boxes):
    removed = set(pair["removed"])
    nodes = {
        i: {"id": i, "name": name, "bbox": reference_boxes[i]}
        for i, name in reference_names.items()
        if i not in removed
    }
    next_id = max(reference_names, default=0) + 1
    target_ids = []
    for event in pair["targets"]:
        kind = event["type"]
        if kind == "moved":
            i = event["reference_id"]
            name = reference_names[i]
        elif kind == "added":
            i, name = next_id, event["name"]
            next_id += 1
        else:
            raise ValueError(f"Unexpected graph target: {kind}")
        nodes[i] = {
            "id": i,
            "name": name,
            "bbox": event["bbox"],
            "type": kind,
            "revisit_id": event["revisit_id"],
        }
        target_ids.append(i)
    for i, node in nodes.items():
        if i in reference_names:
            node["reference_id"] = i
    return nodes, target_ids
