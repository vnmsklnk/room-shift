"""Atomic JSON outputs and file checksums."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


def file_hash(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest


def sha(path):
    with path.open("rb") as stream:
        return file_hash(stream).hexdigest()


def write_json(path, data, exclusive=False):
    payload = (
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(payload)
        tmp = Path(temp.name)
    if exclusive:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"{path} already contains a different run")
        finally:
            tmp.unlink()
    else:
        tmp.replace(path)


def project_json(path, query, **variables):
    args = ["jq", "-c"]
    for key, value in variables.items():
        args.extend(["--argjson", key, json.dumps(value)])
    return json.loads(subprocess.check_output([*args, query, path]))
