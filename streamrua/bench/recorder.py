"""Append-only per-episode evidence. Camera is never driven by rendered video."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path


def save(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")


def hashfile(path):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
        return sha.hexdigest()


def new_dir(base, prefix):
    base.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(
            dir=base, prefix=time.strftime("%Y%m%d-%H%M%S-") + prefix + "-"
        )
    ).resolve()


def ffmpeg():
    if exe := os.getenv("FFMPEG_EXE"):
        return exe
    user = Path.home() / "local/streamrua"
    for prefix in (
        Path(os.environ.get("STREAMRUA_HOME", ".local")) / "sim",
        Path(os.environ.get("STREAMRUA_LIBERO_HOME", user / "clean")) / "sim",
        Path(os.environ.get("ROBODOJO_HOME", user / "robodojo")) / "venv",
        Path(os.environ.get("ROBOTWIN_HOME", user / "robotwin")) / "venv",
    ):
        for exe in prefix.glob(
            "lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg*-*"
        ):
            if exe.is_file() and os.access(exe, os.X_OK):
                return str(exe.resolve())
    try:
        import imageio_ffmpeg
    except ImportError:
        return "ffmpeg"
    return imageio_ffmpeg.get_ffmpeg_exe()


def hashes(folder):
    save(
        folder / "hashes.json",
        {
            str(p.relative_to(folder)): hashfile(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file() and not p.is_symlink() and p.name != "hashes.json"
        },
    )


def sources(name):
    base = Path(__file__).resolve().parent
    files = [*base.glob("*.py"), *(base / name).rglob("*.py")]
    return {str(p.relative_to(base)): hashfile(p) for p in sorted(files)}


def snapshot(root, scene, *, actions=False):
    """Archive known source files only, never home, weights or Git metadata."""
    base = Path(__file__).resolve().parents[2]
    bench = base / "streamrua/bench"
    files = {
        base / "run.sh",
        base / "tools/bench.sh",
        *(
            [base / "tools/bench_isaac_server.py", base / "tools/bench_native_frame.py"]
            if scene == "robodojo"
            else []
        ),
        base / f"tools/{scene}_env.sh",
        base / "streamrua/__init__.py",
        base / "streamrua/devices.py",
        base / "experiments/models/moe.py",
        *(base / "streamrua").glob("*.py"),
        *(base / "streamrua/camera").glob("*.py"),
        bench / "live.html",
        *bench.glob("*.py"),
        *(bench / scene).glob("*.py"),
        *(bench / scene).glob("*.sha256"),
        *(bench / "manifests").glob("*.json"),
    }

    if actions:
        files.update((base / "streamrua/actions").glob("*.py"))
        files.update((base / "docs/data/voice-v03").glob("*"))

    def scrub(info):
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    with tarfile.open(root / "source.tar.gz", "x:gz") as archive:
        for path in sorted(files):
            if path.is_file() and not path.is_symlink():
                archive.add(
                    path,
                    arcname=str(path.relative_to(base)),
                    recursive=False,
                    filter=scrub,
                )


class Writer:
    def __init__(self, root):
        self.root = root
        self.events = (root / "events.jsonl").open("x", encoding="utf-8", buffering=1)
        self.steps = (root / "steps.jsonl").open("x", encoding="utf-8", buffering=1)
        self.encoder = None
        self.count = 0
        self.frames = ThreadPoolExecutor(1, thread_name_prefix="recorder")
        self.notes = ThreadPoolExecutor(1, thread_name_prefix="evidence")
        self.images = ThreadPoolExecutor(1, thread_name_prefix="inputs")
        self.pending = deque()
        self.pending_notes = deque()
        self.pending_images = []

    def event(self, name, **data):
        line = json.dumps(
            dict(kind=name, logged=time.monotonic_ns(), **data),
            ensure_ascii=False,
            allow_nan=False,
        )
        self.pending_notes.append(self.notes.submit(print, line, file=self.events))
        if len(self.pending_notes) > 128:
            self.pending_notes.popleft().result()

    def prepare(self, env, doc):
        # Copy the frame and overlay state on the simulation thread. No
        # background task accesses the live simulator.
        if hasattr(env, "future_image"):
            image = env.future_image()
        else:
            image = env.image().copy()

        def write():
            folder = self.root / f"q{doc['seq']:02d}"
            folder.mkdir()
            path = folder / "input.png"
            rgb = (image() if callable(image) else image).convert("RGB")
            rgb.save(path, compress_level=1)
            extra = {}
            if "observation" in doc:
                extra["rgb"] = hashlib.sha256(rgb.tobytes()).hexdigest()
            save(
                folder / "input.json", dict(**doc, image_sha256=hashfile(path), **extra)
            )
            return str(path)

        job = self.images.submit(write)
        self.pending_images.append(job)
        return job

    def capture(self, env, **control):
        photo = (
            env.future_frame() if hasattr(env, "future_frame") else env.frame().copy()
        )
        state = env.state()
        self.pending.append(
            self.frames.submit(
                self._encode, photo, env.info["hz"], state, self.count, control
            )
        )
        self.count += 1
        if len(self.pending) > 12:
            self.pending.popleft().result()
        return state

    def _encode(self, photo, hz, state, index, control):
        frame = photo.result()[0] if isinstance(photo, Future) else photo
        frame = frame.convert("RGB")
        if not self.encoder:
            self.size = frame.size
            self.stderr = (self.root / "encode.log").open("xb")
            self.encoder = subprocess.Popen(
                [
                    ffmpeg(),
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s:v",
                    f"{frame.width}x{frame.height}",
                    "-framerate",
                    str(hz),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "17",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.root / "camera.mp4"),
                ],
                stdin=subprocess.PIPE,
                stderr=self.stderr,
            )
            frame.save(self.root / "initial.png")
        if frame.size != self.size:
            raise ValueError("Camera geometry changed")
        rgb = frame.tobytes()
        self.encoder.stdin.write(rgb)
        row = dict(
            frame=index,
            rgb=hashlib.sha256(rgb).hexdigest(),
            captured=time.monotonic_ns(),
            state=state,
            **control,
        )
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=self.steps)
        self.latest = (index, frame)

    def close(self):
        for pool in (self.images, self.frames, self.notes):
            pool.shutdown(wait=True)
        self.events.close()
        self.steps.close()
        if self.encoder:
            try:
                self.encoder.stdin.close()
            finally:
                code = self.encoder.wait(timeout=60)
                self.stderr.close()
            if code:
                raise RuntimeError("Cannot encode camera.mp4")
            self.latest[1].save(self.root / "final.png")
        for future in (*self.pending, *self.pending_notes, *self.pending_images):
            future.result()
