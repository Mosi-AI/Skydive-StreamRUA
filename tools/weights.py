"""Download only the public SFT checkpoint, or check a separately provisioned copy."""

import argparse
import sys
import http.client
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "da4651652375dea3fbffa859e3150c4ee1bb5751"
CHECKPOINT = "haodong123/Fast-RUA-4B-SFT"
PART = 32 << 20


sys.path.insert(0, str(ROOT))
from streamrua.integrity import matches


def fetch(path, expected, *, checkpoint=CHECKPOINT, revision=REVISION, workers=4):
    if path.exists():
        raise FileExistsError(f"Existing file differs from manifest: {path}")
    size = expected["size"]

    def download(i):
        dest = path.with_name(path.name + f".part-{i}")
        start = i * PART
        end = min(size, start + PART) - 1
        if dest.exists() and dest.stat().st_size == end - start + 1:
            return dest
        completed = bytearray()
        failure = 0
        while start + len(completed) <= end:
            offset = start + len(completed)
            limit = min(end, offset + (8 << 20) - 1) if failure else end
            split = size > PART or bool(completed) or limit < end
            origin = ("www.modelscope.cn", "modelscope.cn")[failure % 2]
            rev = revision if failure < 2 else "master"
            url = f"https://{origin}/models/{checkpoint}/resolve/{rev}/{path.name}"
            expected_bytes = limit - offset + 1
            try:
                req = urllib.request.Request(
                    url,
                    headers={"Range": f"bytes={offset}-{limit}"} if split else {},
                )
                with urllib.request.urlopen(req, timeout=90) as reply:
                    if split and (
                        reply.status != 206
                        or reply.headers.get("Content-Range")
                        != f"bytes {offset}-{limit}/{size}"
                    ):
                        raise OSError("Server did not honor the byte range")
                    data = reply.read(expected_bytes + 1)
                if not data or len(data) > expected_bytes:
                    raise OSError("Unexpected response length")
                # If a transfer ends early, resume at the next unreceived byte.
                completed.extend(data)
                if len(data) != expected_bytes:
                    raise OSError("Partial response")
            except (OSError, http.client.HTTPException) as exc:
                failure += 1
                if failure >= 12:
                    raise RuntimeError(
                        f"Failed at {path.name} part {i}. Re-run to resume."
                    ) from exc
                if failure >= 2:
                    print(
                        f"Retry {path.name} part {i} ({type(exc).__name__}, {failure})",
                        flush=True,
                    )
                time.sleep(min(10, failure))
        dest.write_bytes(completed)
        return dest

    count = (size + PART - 1) // PART
    tmp = path.with_name(path.name + ".partial")
    with ThreadPoolExecutor(workers) as pool, tmp.open("wb") as f:
        parts = []
        for part in pool.map(download, range(count)):
            f.write(part.read_bytes())
            parts.append(part)
            if len(parts) % 16 == 0:
                print(path.name, len(parts), count, flush=True)
    if not matches(tmp, expected):
        # Equal sizes cannot distinguish corrupted pieces. Preserve the bad
        # assembly for diagnosis and force the next attempt to refetch them.
        bad = path.with_name(f"{path.name}.failed-{time.time_ns()}.partial")
        tmp.rename(bad)
        for piece in parts:
            piece.unlink()
        raise ValueError(f"SHA-256 failed: {path.name}. Inspect {bad} and retry.")
    os.replace(tmp, path)
    for piece in parts:
        piece.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    folder = Path(os.environ.get("STREAMRUA_WEIGHTS", ROOT / ".local/Fast-RUA-4B-SFT"))
    if args.download:
        folder.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((ROOT / "requirements/weights.json").read_text())
    for name, expected in manifest.items():
        dest = folder / name
        if not matches(dest, expected):
            if not args.download:
                raise ValueError(f"Missing or invalid {name}")
            fetch(dest, expected)
        print("Verified", name, expected["sha256"])


if __name__ == "__main__":
    main()
