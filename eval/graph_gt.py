"""Load the verified directed triples for each validation revisit."""

import hashlib
import json

def load_edges(directory, change_manifest, order):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    scd_hash = hashlib.sha256(change_manifest.read_bytes()).hexdigest()
    if (
        manifest["format_version"] != 1
        or manifest["split"] != "validation"
        or manifest["scd_manifest_sha256"] != scd_hash
        or [(p["reference"], p["revisit"]) for p in manifest["pairs"]] != order
    ):
        raise ValueError("Graph GT does not match the official validation split")
    edges = {}
    for pair in manifest["pairs"]:
        raw = (directory / pair["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != pair["sha256"]:
            raise ValueError(f"Graph GT checksum mismatch: {pair['file']}")
        row = json.loads(raw)
        rev = pair["revisit"]
        if (row["reference"], row["revisit"]) != (pair["reference"], rev):
            raise ValueError("Graph GT direction mismatch")
        edges[rev] = set(map(tuple, row["relations"]))
    return edges
