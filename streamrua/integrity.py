"""Verify the actual files before any GPU is claimed. Reuse unchanged checks in a batch."""

import functools
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "requirements/weights.json"


def digest(file):
    sha = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def matches(path, expected):
    return (
        path.is_file()
        and path.stat().st_size == expected["size"]
        and digest(path) == expected["sha256"]
    )


def signature(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


@functools.lru_cache(maxsize=32)
def _verify(path, stamp, size, sha256):
    if stamp[2] != size or digest(path) != sha256 or signature(path) != stamp:
        raise ValueError(f"Model integrity check failed for {path.name}")
    return sha256


def verify_weights(root):
    manifest = json.loads(MANIFEST.read_text())
    results = {}
    for name, expected in manifest.items():
        if name == "README.md":
            continue
        path = Path(root) / name
        results[name] = _verify(path, signature(path), **expected)
    return results["model.safetensors"]
