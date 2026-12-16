"""Install or verify the native RoboDojo arx_x5 general_pickup assets for set 0, layout 3."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import re
import secrets
import stat
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REVISION = "7289160159f99f9a65d3dc56921b053e14676326"
DATASET = f"https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/resolve/{REVISION}/"
HOST = "omniverse-content-production.s3.us-west-2.amazonaws.com"
MANIFEST = Path(__file__).with_name("isaac_assets.sha256")
MANIFEST_SHA256 = "dbb6f1fae2458b7db71091fa3c0c5dcaff688c27c5486df9c2a299f58ab6c157"
TEMPLATE = "Assets/Robots/x5/curobo_tmp.yml"
CONFIG = "Assets/Robots/x5/curobo.yml"
CHUNK = 1024 * 1024
LIMIT = 64 * CHUNK  # largest pinned file is 49,511,458 bytes


class AssetError(Exception):
    """An installation cannot continue without changing or substituting an input."""


def url_for(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", name) or any(p in ("", ".", "..") for p in name.split("/")):
        raise AssetError("Unsafe path in asset manifest")
    if name.startswith("Assets/") and name != CONFIG:
        return DATASET + name
    if name.startswith(f"external/{HOST}/Materials/2023_1/"):
        return "https://" + name.removeprefix("external/")
    raise AssetError("Unexpected source in asset manifest")


def manifest(with_external: bool) -> dict[str, str]:
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise AssetError("isaac_assets.sha256 does not match this installer")
    entries = {}
    for line in raw.decode("ascii").splitlines():
        digest, name = line.split("  ")
        url_for(name)
        if name in entries or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise AssetError("Duplicate path or invalid SHA-256 in manifest")
        entries[name] = digest
    if len(entries) != 111 or sum(n.startswith("Assets/") for n in entries) != 102:
        raise AssetError("Expected 102 RoboDojo files and 9 external files")
    return {n: h for n, h in entries.items() if with_external or n.startswith("Assets/")}


@contextmanager
def parent(root: Path, name: str, create: bool = False):
    """Walk below the explicit prefix without following a symlink into another tree."""
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise AssetError("Unsafe relative path")
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    if create:
        root.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(root, flags)
    try:
        for part in parts[:-1]:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd, parts[-1]
    finally:
        os.close(fd)


def local_file(root: Path, name: str):
    try:
        with parent(root, name) as (directory, leaf):
            info = os.stat(leaf, dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise AssetError(f"{name} is not a regular file")
            fd = os.open(leaf, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
            if not os.path.samestat(info, os.fstat(fd)):
                os.close(fd)
                raise AssetError(f"{name} changed while opening")
            return os.fdopen(fd, "rb")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise AssetError(f"Cannot read {name} without following links ({exc.strerror})") from exc


def check(stream, name: str, expected: str) -> int:
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(CHUNK):
        size += len(block)
        digest.update(block)
    if digest.hexdigest() != expected:
        raise AssetError(f"SHA-256 mismatch, preserved {name}. Expected {expected}, got {digest.hexdigest()}")
    return size


def download(name: str):
    url = url_for(name)
    for attempt in range(3):
        suffix = "?download=true" if attempt == 1 and name.startswith("Assets/") else ""
        try:
            response = urlopen(Request(url + suffix, headers={"Accept-Encoding": "identity"}), timeout=60)
            if response.status != 200 or not response.geturl().startswith("https://"):
                response.close()
                raise AssetError(f"Unexpected HTTP response for {name}")
            return response
        except (OSError, http.client.HTTPException) as exc:
            reason = type(exc).__name__
            if isinstance(exc, HTTPError):
                reason = f"HTTP {exc.code}"
                exc.close()
                if exc.code not in (408, 429) and exc.code < 500:
                    break
            if attempt < 2:
                time.sleep(2**attempt)
    raise AssetError(f"Cannot download {name} ({reason})")


def publish(root: Path, name: str, source, expected: str) -> int:
    """Keep failed transfers, and publish verified bytes atomically without replacement."""
    with parent(root, name, create=True) as (directory, leaf):
        tmp = f".{leaf}.part-{secrets.token_hex(8)}"
        saved = name.removesuffix(leaf) + tmp
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "w+b") as stage:
                try:
                    while block := source.read(CHUNK):
                        stage.write(block)
                        if stage.tell() > LIMIT:
                            raise AssetError(f"Oversized file, preserved {saved}")
                except http.client.IncompleteRead as exc:
                    stage.write(exc.partial)
                    raise
                stage.seek(0)
                size = check(stage, saved, expected)
            os.link(tmp, leaf, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        except (OSError, http.client.HTTPException) as exc:
            raise AssetError(f"Cannot publish {name} ({type(exc).__name__}), preserved {saved}") from exc
        os.unlink(tmp, dir_fd=directory)
        return size


def render_config(root: Path, expected: str, prefix: str) -> bytes:
    """Expand the verified X5 template, retaining the user's logical mount path."""
    stream = local_file(root, TEMPLATE)
    if stream is None:
        raise AssetError(f"Missing {TEMPLATE}")
    with stream:
        template = stream.read(CHUNK)
    check(io.BytesIO(template), TEMPLATE, expected)
    text, count = re.subn(r"\$\{ASSETS_PATH\}|\$ASSETS_PATH", lambda _: prefix, template.decode("utf-8"))
    if count != 2:
        raise AssetError("Unexpected X5 planner template")
    return text.encode("utf-8")


def setup(root, entries, *, runtime_root=None, reuse=None, offline=False, verify_only=False):
    root = root.expanduser().absolute()
    runtime_root = runtime_root or root
    prefix = str(runtime_root)
    if not runtime_root.is_absolute() or any(c in prefix for c in ("\r", "\n", "\t", " #", ": ")):
        raise AssetError("cuRobo requires an absolute prefix safe for the template's plain YAML paths")
    if not root.parent.is_dir():
        raise AssetError("The parent of --root must exist")
    if reuse is not None and not reuse.is_dir():
        raise AssetError("Cannot read --reuse directory")
    stats = {"existing": 0, "copied": 0, "downloaded": 0, "verified_bytes": 0}
    missing = []
    # Check already present bytes before any network or writes.
    for name, expected in entries.items():
        stream = local_file(root, name)
        if stream is None:
            if verify_only:
                raise AssetError(f"Missing {name}")
            missing.append(name)
        else:
            with stream:
                stats["verified_bytes"] += check(stream, name, expected)
            stats["existing"] += 1

    def obtain(name):
        source = local_file(reuse, name) if reuse is not None else None
        kind = "copied"
        if source is None:
            if offline:
                raise AssetError(f"Missing offline input {name}")
            source = download(name)
            kind = "downloaded"
        with source:
            stats["verified_bytes"] += publish(root, name, source, entries[name])
        stats[kind] += 1
        print(kind, name, file=sys.stderr, flush=True)

    if TEMPLATE in missing:
        obtain(TEMPLATE)
        missing.remove(TEMPLATE)
    content = render_config(root, entries[TEMPLATE], prefix)
    config_hash = hashlib.sha256(content).hexdigest()
    config = local_file(root, CONFIG)
    if config is not None:
        with config:
            check(config, CONFIG, config_hash)
    elif verify_only:
        raise AssetError(f"Missing {CONFIG}")
    for name in missing:
        if name.startswith("Assets/"):
            obtain(name)
    if config is None:
        publish(root, CONFIG, io.BytesIO(content), config_hash)
    for name in missing:
        if name.startswith("external/"):
            obtain(name)
    return {
        "dataset_revision": REVISION,
        "dataset_files": sum(n.startswith("Assets/") for n in entries),
        "external_files": sum(n.startswith("external/") for n in entries),
        "curobo": "created" if config is None else "verified",
        "curobo_sha256": config_hash,
        **stats,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True, help="installation prefix containing Assets/")
    parser.add_argument("--with-external", action="store_true", help="include 9 NVIDIA files under external/")
    parser.add_argument(
        "--verify-only", action="store_true", help="check files and curobo.yml without writes or network"
    )
    parser.add_argument("--reuse", type=Path, help="read missing files from this prefix before downloading")
    parser.add_argument("--offline", action="store_true", help="allow local installation only")
    parser.add_argument(
        "--runtime-root", type=Path, help="prefix visible inside the simulator for curobo.yml"
    )
    args = parser.parse_args(argv)
    if args.verify_only and args.reuse:
        parser.error("--verify-only checks the destination alone")
    try:
        report = setup(
            args.root,
            manifest(args.with_external),
            runtime_root=args.runtime_root,
            reuse=args.reuse.expanduser() if args.reuse else None,
            offline=args.offline,
            verify_only=args.verify_only,
        )
    except (AssetError, OSError) as exc:
        message = exc.strerror if isinstance(exc, OSError) else str(exc)
        print(message, file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
