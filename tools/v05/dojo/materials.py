"""Prepare the native camera stand's external materials, once, before running.

Run python -m tools.v05.dojo.materials in an environment with HTTPS access.
Only this explicit command downloads the upstream assets. Kit resolves them
from the checked cache without changing the source USD.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from tools.bench_isaac_server import HOST

BASE = f"{HOST}/Materials/2023_1/Base"
FILES = {
    "Metals/Aluminum_Anodized.mdl": "5469bfef01fbd8c4b1784ed90884a29d93eb68ce6f27a8ae61803411ea3fb713",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_BaseColor.png": "d1d042502d7d94bca13cee10c63ab5b3801fb0a46e26d79169e13f5b9c7b5a31",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_Normal.png": "6dc1cb1b23a9abd766188a85ccbad1a2639d0a9a334f284e359c6c5d4438608e",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_ORM.png": "768f2dbb4f702a9624b912b431efd1a6a8e0ff3e93744cf54f3866ef8f7986e9",
    "Metals/Aluminum_Cast.mdl": "78c3edb2398c7a48618ebe011a9a9d09802e56e1af041ea7797b115f934bce53",
    "Metals/Aluminum_Cast/Aluminum_Cast_BaseColor.png": "03ab7494d37e1f6551a26894628c5fe03a65b4d85a09ed11337e184852a580b3",
    "Metals/Aluminum_Cast/Aluminum_Cast_N.png": "812c0161ea14abc581cb35c47b33dc6005c089f8e82dca6cb4dd4832deb0556c",
    "Metals/Aluminum_Cast/Aluminum_Cast_ORM.png": "571eba5a99da444b681609a722a29914490c6dae45d230dac471a45875211a4c",
    "Plastics/Plastic_ABS.mdl": "996caa235e62010e15fcf8c820ffdf502a3c276fc416d3f95298e325adf44616",
}


def cache_dir():
    default = Path(__file__).resolve().parents[3] / ".local/v05/dojo"
    return Path(os.environ.get("STREAMRUA_DOJO_CACHE", default)).expanduser().resolve()


def verify(*, download=False):
    root = cache_dir() / "materials"
    for name, digest in FILES.items():
        path = root / BASE / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        if not download:
            raise FileNotFoundError(
                f"Missing or altered {name}. Run python -m tools.v05.dojo.materials"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://{BASE}/{name}", timeout=40) as src:
            data = src.read(32 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA256 of {name}")
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            staged = Path(scratch) / path.name
            staged.write_bytes(data)
            staged.replace(path)
    return root


if __name__ == "__main__":
    print(verify(download=True))
