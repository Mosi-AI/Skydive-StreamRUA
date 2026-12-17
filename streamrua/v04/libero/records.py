"""Append-only evidence, retained for both accepted and cancelled model generations."""

from __future__ import annotations

import json
import queue
import tarfile
import threading
from time import monotonic_ns as now

from rua_harness.runtime.records import _plain

from .services import ROOT, save


class Records:
    def __init__(self, root):
        self.root = root
        self.display = None
        self.files = {}
        self.pending = queue.Queue(maxsize=1024)
        self.fault = None
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.writer.start()

    def _write(self):
        while (item := self.pending.get()) is not None:
            try:
                path, value = item
                if callable(value):
                    value(path)
                else:
                    if path not in self.files:
                        self.files[path] = path.open("x", encoding="utf-8")
                    f = self.files[path]
                    f.write(
                        json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    f.flush()
            except Exception as exc:  # noqa: BLE001 - re-raised on close and subsequent submissions
                self.fault = exc
        for f in self.files.values():
            f.close()

    def submit(self, path, value):
        if self.fault is not None:
            raise RuntimeError("Evidence writer failed") from self.fault
        self.pending.put((self.root / path, value))

    def event(self, event):
        row = {"ns": now(), **_plain(event)}
        self.submit("events.jsonl", row)
        if self.display is not None:
            self.display.event(row)

    def step(self, row):
        self.submit("steps.jsonl", row)
        if self.display is not None:
            self.display.step(row)

    def cell(self, row):
        self.submit("cells.jsonl", _plain(row))

    def request(self, seq, body):
        def write(path):
            path.mkdir()
            save(path / "input.json", body)

        self.submit(f"q{seq:03}", write)

    def response(self, packet):
        def write(path):
            save(path / "reply.json", packet)
            (path / "output.txt").write_text(packet["raw"], encoding="utf-8")
            (path / "prompt.txt").write_text(packet["prompt"], encoding="utf-8")

        self.submit(f"q{packet['seq']:03}", write)

    def close(self):
        self.pending.put(None)
        self.writer.join()
        if self.fault is not None:
            raise RuntimeError("Evidence writer failed") from self.fault


def snapshot(root):
    """Freeze the project-side runtime for an isolated rerun.

    This is a host-only archive. The Python sandbox has access to its own
    workspace, never this archive, its audio inventory or the evaluation logs.
    No external source trees, private input recordings or weights are included.
    """
    patterns = (
        "run.sh",
        "streamrua/**/*.py",
        "streamrua/bench/manifests/*.json",
        "streamrua/bench/live.html",
        "streamrua/bench/*.js",
        "tools/v04.sh",
        "tools/v04/*.sh",
        "tools/v04/*.py",
        "tools/v04/*.json",
        "tools/v04_libero*.sh",
        "tools/v04_libero*.py",
        "tools/v04_libero*.mjs",
        "tools/browser/launch.mjs",
        "tools/browser/package*.json",
        "tools/env.sh",
        "tools/setup.sh",
        "requirements/v04-libero*.txt",
        "requirements/model.txt",
        "requirements/sim.txt",
        "requirements/voice.txt",
        "requirements/weights.json",
    )
    sources = {p for pattern in patterns for p in ROOT.glob(pattern)}
    # Shipped public test recordings only. Live microphone input remains in
    # that episode's private speech folder and is never used by another run.
    for lang in ("zh", "en"):
        for clip in ("juice", "milk-first", "milk", "juice-edit", "recall"):
            sources.add(ROOT / "docs/v04/speech" / lang / f"{clip}.wav")
    with tarfile.open(root / "source.tar.gz", "x:gz") as out:
        for path in sorted(sources):
            if (
                path.is_file()
                and not path.is_symlink()
                and ROOT in path.resolve().parents
            ):
                out.add(path, str(path.relative_to(ROOT)), recursive=False)
