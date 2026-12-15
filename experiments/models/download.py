"""Acquire optional checkpoints separately. Verification never imports model code."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from streamrua.integrity import matches
from tools.weights import fetch


def manifest(name):
    if name not in ("9b", "35b"):
        raise ValueError("Use 9b or 35b")
    return json.loads(Path(__file__).with_name(f"{name}.json").read_text())


def check(folder, name, download=False, workers=2, metadata=False, *, quiet=False):
    spec = manifest(name)
    folder = Path(folder)
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    for filename, expected in spec["files"].items():
        if metadata and filename.endswith(".safetensors"):
            continue
        path = folder / filename
        if not matches(path, expected):
            if not download:
                raise ValueError(f"Missing or corrupt {filename}")
            fetch(
                path,
                expected,
                checkpoint=spec["modelscope"],
                revision=spec["revision"],
                workers=workers,
            )
        if not quiet:
            print("Verified", filename, expected["sha256"], flush=True)


def default_dir(name):
    base = Path(os.environ.get("STREAMRUA_HOME", ROOT / ".local"))
    return base / manifest(name)["modelscope"].split("/")[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["9b", "35b"])
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--metadata", action="store_true")
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    a = parser.parse_args()
    check(a.folder or default_dir(a.name), a.name, a.download, a.workers, a.metadata)
