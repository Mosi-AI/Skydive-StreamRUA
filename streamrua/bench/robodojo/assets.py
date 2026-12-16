"""Fetch the exact public RoboDojo assets used for this single layout."""

from __future__ import annotations

import hashlib
import http.client
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = "7289160159f99f9a65d3dc56921b053e14676326"
UPSTREAM = "1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e"
DATASET = "RoboDojo-Benchmark/RoboDojo"
LAYOUT = "Eval_Layout/RoboDojo/arx_x5/0/general_pickup_3.json"
HOME = Path(os.getenv("ROBODOJO_HOME", Path.home() / "local/streamrua/robodojo"))
RAW = HOME / ("assets-" + REVISION[:7])
ASSETS = RAW / "Assets"
MANIFEST = Path(__file__).with_name("assets.sha256")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(rel: str, sha: str) -> None:
    """Validate existing files and resume truncated HF responses in memory."""
    path = RAW / rel
    if path.exists():
        if digest(path) != sha:
            raise ValueError(f"SHA-256 mismatch, preserved {path}")
        return
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/datasets/{DATASET}/resolve/{REVISION}/{rel}"
    buffer = bytearray()
    for attempt in range(6):
        req = Request(url + ("?download=true" if attempt % 2 else ""))
        if buffer:
            req.add_header("Range", f"bytes={len(buffer)}-")
        try:
            with urlopen(req, timeout=60) as response:
                if response.status == 200:
                    buffer.clear()
                elif not response.headers.get("Content-Range", "").startswith(
                    f"bytes {len(buffer)}-"
                ):
                    raise OSError("Unexpected partial response")
                try:
                    buffer.extend(response.read())
                except http.client.IncompleteRead as exc:
                    buffer.extend(exc.partial)
                    print(f"Resuming {rel} at {len(buffer)}", flush=True)
                    continue
            if hashlib.sha256(buffer).hexdigest() != sha:
                buffer.clear()
                raise OSError("Unexpected file hash")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                output.write(buffer)
            print(f"Verified {rel}", flush=True)
            return
        except (OSError, http.client.HTTPException) as exc:
            print(
                f"{rel} attempt {attempt + 1} failed ({type(exc).__name__})", flush=True
            )
            time.sleep(attempt + 1)
    raise RuntimeError(f"Could not verify {rel} at {REVISION}")


def ensure_assets() -> None:
    for line in MANIFEST.read_text().splitlines():
        sha, rel = line.split("  ", 1)
        fetch(rel, sha)
