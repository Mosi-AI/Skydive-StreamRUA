"""Pinned, data-only VLM downloads. The CLI needs only Python's standard library."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_MANIFESTS = Path(__file__).with_name("manifests")
_NAMES = {
    "fast-rua-4b-sft": ("4b", "4b-sft", "fast-rua-4b"),
    "fast-rua-9b-sft": ("9b", "9b-sft", "fast-rua-9b"),
    "fast-rua-27b-sft": ("27b-sft",),
    "fast-rua-27b-rl": ("27b-rl",),
    "fast-rua-27b-real": ("27b-real",),
    "fast-rua-qwen4-35b-a3b-sft": (
        "35b",
        "35b-sft",
        "fast-rua-35b",
        "fast-rua-35b-sft",
        "qwen4-35b-a3b-sft",
    ),
    "qwen3.5-2b": ("qwen-2b",),
    "qwen3.5-0.8b": ("qwen-0.8b",),
    "qwen3-vl-2b-instruct": ("qwen3-vl-2b",),
    "internvl3_5-2b-hf": ("internvl3.5-2b",),
    "smolvlm-500m-instruct": ("smolvlm-500m",),
}
MODELS = tuple(_NAMES)
_CHUNK = 16 << 20
if os.getenv("STREAMRUA_MODELS_HOME"):
    # The v0.4 launcher uses one isolated snapshot directory for downloads,
    # the serving worker and the native simulator. Legacy defaults stay intact.
    ROOT = _HOME = Path(os.environ["STREAMRUA_MODELS_HOME"]).expanduser().resolve()
else:
    _HOME = Path.home() / "local/streamrua"
    ROOT = _HOME / "bench-hf"


def _read(key):
    data = json.loads((_MANIFESTS / (key + ".json")).read_text())
    if not re.fullmatch("[0-9a-f]{40}", data["revision"]):
        raise ValueError(f"Unpinned model {key}")
    if (
        not re.fullmatch(r"[\w.-]+/[\w.-]+", data["modelscope"])
        or data["modelscope"].split("/")[1].lower() != key
    ):
        raise ValueError(f"Unexpected repository for {key}")
    for filename, info in data["files"].items():
        if not (
            re.fullmatch(r"[\w.-]+\.(json|safetensors|txt|model|jinja)", filename)
            and re.fullmatch("[0-9a-f]{64}", info["sha256"])
            and info["size"] > 0
        ):
            raise ValueError(f"Invalid manifest entry {filename}")
    return data


_SPECS = {key: _read(key) for key in MODELS}
ALIASES = {}
for _key, _extra in _NAMES.items():
    _spec = _SPECS[_key]
    for _alias in (_key, *_extra, _spec["huggingface"], _spec["modelscope"]):
        if ALIASES.setdefault(_alias.lower(), _key) != _key:
            raise ValueError(f"Conflicting alias {_alias}")


def canonical(model: str) -> str:
    try:
        return ALIASES[model.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown model {model!r}. Choose one of {', '.join(MODELS)}"
        ) from None


def manifest(model: str) -> dict:
    return _SPECS[canonical(model)]


def _complete(folder, spec):
    for filename, info in spec["files"].items():
        path = folder / filename
        if not path.is_file() or path.stat().st_size != info["size"]:
            return False
    return True


def location(model: str) -> Path:
    """Reuse installed snapshots read-only. New downloads always live under ROOT."""
    spec = manifest(model)
    name = spec["modelscope"].split("/")[1]
    if ROOT == _HOME:
        return ROOT / name
    for folder in (ROOT / name, _HOME / name, _HOME / "options" / name):
        if _complete(folder, spec):
            return folder
    return ROOT / name


def resolve(model: str) -> Path:
    if model.lower() in ALIASES:
        path = location(model)
        if not _complete(path, manifest(model)):
            raise FileNotFoundError(
                f"Run python -m streamrua.bench.weights download {canonical(model)}"
            )
        return path
    path = Path(model).expanduser()
    if not model.strip() or not path.is_dir():
        raise ValueError(
            f"Expected a registered alias or an existing local model directory, got {model!r}"
        )
    return path.resolve()


def available() -> list[dict]:
    """Fast inventory. Presence and byte count only. Use check() to verify hashes."""
    rows = []
    for key, spec in _SPECS.items():
        folder = location(key)
        rows.append(
            {
                "model": key,
                "aliases": [a for a, k in ALIASES.items() if k == key and a != key],
                "path": str(folder),
                "available": _complete(folder, spec),
                "bytes": sum(item["size"] for item in spec["files"].values()),
                "revision": spec["revision"],
            }
        )
    return rows


def _verify(path, info):
    before = path.stat()
    if not path.is_file() or before.st_size != info["size"]:
        raise ValueError(f"Size mismatch for {path}")
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(8 << 20), b""):
            sha.update(block)
    after = path.stat()
    if sha.hexdigest() != info["sha256"] or (before.st_ino, before.st_ctime_ns) != (
        after.st_ino,
        after.st_ctime_ns,
    ):
        raise ValueError(f"SHA-256 mismatch or file changed while reading {path}")


def check(model: str, *, metadata_only: bool = False) -> Path:
    folder = location(model)
    for name, info in manifest(model)["files"].items():
        if metadata_only and name.endswith(".safetensors"):
            if (folder / name).stat().st_size != info["size"]:
                raise ValueError(f"Size mismatch for {folder / name}")
            continue
        _verify(folder / name, info)
    return folder


def _part(spec, name, size, start):
    end = min(size, start + _CHUNK) - 1
    for attempt in range(8):
        host = ("www.modelscope.cn", "modelscope.cn")[attempt % 2]
        url = f"https://{host}/models/{spec['modelscope']}/resolve/{spec['revision']}/{name}"
        headers = {"Range": f"bytes={start}-{end}"} if end - start + 1 != size else {}
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=60
            ) as reply:
                if headers and (
                    reply.status != 206
                    or reply.headers.get("Content-Range")
                    != f"bytes {start}-{end}/{size}"
                ):
                    raise OSError("Incorrect byte range")
                block = reply.read(end - start + 2)
                if len(block) != end - start + 1:
                    raise OSError("Incorrect response length")
                return block
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 7:
                raise RuntimeError(
                    f"Download failed at {name} byte {start}. Rerun to resume."
                ) from exc
            time.sleep(min(8, 1 + attempt))


def _fetch(path, spec, info, workers):
    """Bound in-flight reads. Keep only an ordered prefix on disk for resumption."""
    tmp = path.with_name(f".{path.name}.{info['sha256'][:16]}.partial")
    size = info["size"]
    if tmp.is_symlink():
        raise ValueError(f"Refusing symlink {tmp}")
    with tmp.open("ab") as dest, ThreadPoolExecutor(workers) as pool:
        offsets = iter(range(dest.tell(), size, _CHUNK))
        pending = deque()
        while True:
            while len(pending) < workers:
                start = next(offsets, None)
                if start is None:
                    break
                pending.append(pool.submit(_part, spec, path.name, size, start))
            if not pending:
                break
            dest.write(pending.popleft().result())
            if dest.tell() % (1 << 30) < _CHUNK:
                print(f"{path.name} {dest.tell()}/{size}", flush=True)
    try:
        _verify(tmp, info)
    except ValueError:
        tmp.rename(tmp.with_suffix(f".failed-{time.time_ns()}"))
        raise
    os.link(tmp, path)  # Publish atomically without replacing any existing file.
    tmp.unlink()


def download(model: str, workers: int = 4) -> Path:
    import fcntl

    if not 1 <= workers <= 16:
        raise ValueError("Use 1 to 16 parallel reads")
    spec = manifest(model)
    folder = location(model)
    if folder.parent != ROOT or (_HOME == ROOT and _complete(folder, spec)):
        return check(model)
    if folder.is_symlink():
        raise ValueError(f"Refusing symlink {folder}")
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, info in sorted(
            spec["files"].items(), key=lambda pair: pair[1]["size"]
        ):
            path = folder / name
            if path.exists():
                _verify(path, info)
            else:
                _fetch(path, spec, info, workers)
            print("Verified", path, info["sha256"], flush=True)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("available").add_argument("--json", action="store_true")
    commands.add_parser("check").add_argument("models", nargs="+")
    get = commands.add_parser("download")
    get.add_argument("models", nargs="+")
    get.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.command == "available":
        if args.json:
            print(json.dumps(available(), indent=2))
        else:
            for row in available():
                state = "present" if row["available"] else "missing"
                print(
                    row["model"],
                    state,
                    row["bytes"],
                    row["path"],
                    ", ".join(row["aliases"]),
                    sep="\t",
                )
        return 0
    for model in args.models:
        try:
            folder = (
                check(model)
                if args.command == "check"
                else download(model, args.workers)
            )
            print("Verified", canonical(model), folder, flush=True)
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"{model}: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
