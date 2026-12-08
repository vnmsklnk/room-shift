"""Read the digest of a frozen input and write an evaluation artifact atomically."""

import hashlib
import json
import tempfile
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        json.dump(data, temp, ensure_ascii=False, indent=2, allow_nan=False)
        temp.write("\n")
    Path(temp.name).replace(path)
