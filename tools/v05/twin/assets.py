"""Install the two research assets from the pinned upstream ZIP using HTTP ranges."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

REVISION = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
URL = f"https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/{REVISION}/objects.zip"
SIZE = 3737778549
# Local file headers, compressed members, and central directory with EOCD.
RANGES = (
    (452806450, 48206, "9e104ad9d7b94dbd60d051dc435cb2c3be2c9445b7aa654ed9126f480edc3c5f"),
    (453098403, 6553378, "04097e2ce341b843e4824fa139fa7e418287703f225c1776b3bc5583ec0fd102"),
    (1434374208, 883036, "8467c5b04d2c310128a2a5efb70a4c4f9faf8b181bea936e5c087bfaf7b5c3e7"),
    (3736521413, 1257136, "cf2136da2bcb83d69ac459c508dcb3e435cd8b589666d75a35b09da6bf9177aa"),
)
MANIFEST_SHA256 = "a47c21eb7ec55076747e4008c1381370f7ff67a736b5b3e8dcbbf289130a5fe1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(root, contents):
    if digest(json.dumps(contents, sort_keys=True).encode()) != MANIFEST_SHA256:
        raise ValueError("Unexpected RoboTwin asset list")
    for name, wanted in contents.items():
        if digest((root / name).read_bytes()) != wanted:
            raise ValueError(f"RoboTwin asset differs from pinned release: {name}")


def install(assets):
    import requests

    root = assets / "objects"
    index = assets / ".streamrua-objects.json"
    if index.exists():
        verified(root, json.loads(index.read_bytes()))
        return
    # The sparse archive occupies only the downloaded ranges. Let zipfile
    # handle descriptors, path decoding and the CRC of every selected member.
    with tempfile.TemporaryFile() as data:
        for start, length, checksum in RANGES:
            span = f"{start}-{start + length - 1}"
            with requests.get(
                URL, headers={"Range": f"bytes={span}"}, stream=True, timeout=(15, 60)
            ) as response:
                if (
                    response.status_code != 206
                    or response.headers.get("Content-Range") != f"bytes {span}/{SIZE}"
                ):
                    raise RuntimeError(f"Expected partial content for {span}")
                chunk = response.raw.read(length)
            if digest(chunk) != checksum:
                raise ValueError(f"Incorrect upstream ZIP range {span}")
            data.seek(start)
            data.write(chunk)
        with zipfile.ZipFile(data) as archive:
            selected = {
                name.removeprefix("objects/"): archive.read(name)
                for name in archive.namelist()
                if not name.endswith("/")
                and (
                    name.startswith("objects/060_kitchenpot/100015/")
                    or name in {
                        "objects/018_microphone/model_data0.json",
                        "objects/018_microphone/visual/base0.glb",
                        "objects/018_microphone/collision/base0.glb",
                    }
                )
            }
    contents = {key: digest(value) for key, value in selected.items()}
    if digest(json.dumps(contents, sort_keys=True).encode()) != MANIFEST_SHA256:
        raise ValueError("Incomplete RoboTwin asset set")
    for name, blob in selected.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(blob)
    verified(root, contents)
    with index.open("x") as stream:
        json.dump(contents, stream, sort_keys=True)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
