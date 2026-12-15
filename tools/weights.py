"""Download only the public SFT checkpoint, or check a separately provisioned copy."""

import argparse
import sys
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


def fetch(path, expected):
    if path.exists():
        raise FileExistsError(f"Existing file differs from manifest: {path}")
    size = expected["size"]

    def download(i):
        dest = path.with_name(path.name + f".part-{i}")
        start = i * PART
        end = min(size, start + PART) - 1
        if dest.exists() and dest.stat().st_size == end - start + 1:
            return dest
        for attempt in range(6):
            origin = ("www.modelscope.cn", "modelscope.cn")[attempt % 2]
            rev = REVISION if attempt < 2 else "master"
            url = f"https://{origin}/models/{CHECKPOINT}/resolve/{rev}/{path.name}"
            try:
                req = urllib.request.Request(
                    url,
                    headers={"Range": f"bytes={start}-{end}"} if size > PART else {},
                )
                with urllib.request.urlopen(req, timeout=90) as reply:
                    if size > PART and (
                        reply.status != 206
                        or not reply.headers.get("Content-Range", "").startswith(
                            f"bytes {start}-{end}/"
                        )
                    ):
                        raise OSError("Expected byte range")
                    data = reply.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise OSError("Short response")
                dest.write_bytes(data)
                return dest
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(attempt + 1)

    count = (size + PART - 1) // PART
    tmp = path.with_name(path.name + ".partial")
    with ThreadPoolExecutor(4) as pool, tmp.open("wb") as f:
        parts = []
        for part in pool.map(download, range(count)):
            f.write(part.read_bytes())
            parts.append(part)
            if len(parts) % 16 == 0:
                print(path.name, len(parts), count, flush=True)
    if not matches(tmp, expected):
        raise ValueError(f"SHA-256 failed: {path.name}. Inspect partial files.")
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
