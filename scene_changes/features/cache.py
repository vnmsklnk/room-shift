"""Content-addressed storage for pair-local RGB-D measurements."""

import gzip
import hashlib
import json
import os
import tempfile
from functools import lru_cache

from scene_changes.paths import ROOT, WORK


@lru_cache(maxsize=1)
def fingerprint():
    package = ROOT / "scene_changes"
    sources = {
        *package.glob("*.py"),
        *(package / "features").rglob("*.py"),
        *(package / "scd/tracking").glob("*.py"),
        package / "scd/change_candidates.py",
        package / "scd/candidate_scores.py",
    }
    # Only the modules that contribute to RGB-D measurements belong in this digest.
    sources -= {
        package / name
        for name in (
            "__init__.py",
            "__main__.py",
            "viewer.py",
            "pipeline.py",
            "isolation.py",
        )
    }
    digest = hashlib.sha256()
    for path in sorted(sources):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def folder(stage):
    d = WORK / "measurements" / fingerprint() / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def path_for(stage, ref, rev):
    return folder(stage) / (ref + "_" + rev + ".json.gz")


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as fp:
        return json.load(fp)


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        name = f.name
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as stream:
            stream.write(
                json.dumps(
                    data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ).encode()
            )
    os.replace(name, path)
