"""Sensor snapshots and one-way archival sinks. No scoring state reaches the controller."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ..bench.recorder import hashfile, save

now = time.monotonic_ns


@dataclass(frozen=True)
class Picture:
    step: int
    ns: int
    sensors: str
    encoders: str
    rgb: str
    path: Path
    ready: object


def _png(image, path, digest):
    began = now()
    with path.open("xb") as out:
        image.save(out, format="PNG", compress_level=1)
    save(
        path.with_suffix(".json"),
        {
            "encoded_ns": now() - began,
            "size": list(image.size),
            "rgb": digest,
            "sha256": hashfile(path),
        },
    )
    return path


class Camera:
    """Pin the first observation. Hash exact RGB, but measure depth at every new step."""

    def __init__(self, folder):
        self.folder = folder / "sensors"
        self.folder.mkdir()
        self.worker = ThreadPoolExecutor(2, "encode")
        self.first = self.last = None
        self.recent = OrderedDict()
        self.pending = []

    def sense(self, env):
        if self.last is not None and self.last.step == env.step:
            return self.last
        image = env.image().convert("RGB").copy()
        ns = now()
        rgb = hashlib.sha256(image.tobytes()).hexdigest()
        key = image.size, rgb
        if key in self.recent:
            path, ready = self.recent[key]
            self.recent.move_to_end(key)
        else:
            path = self.folder / f"{env.step:06d}.png"
            ready = self.worker.submit(_png, image, path, rgb)
            self.pending.append(ready)
            self.recent[key] = path, ready
            if len(self.recent) > 5:
                self.recent.popitem(last=False)
        sensors, encoders = env.observe(), env.proprioception()
        if not isinstance(sensors, str) or not isinstance(encoders, str):
            raise TypeError("Expected explicit RGB-D and encoder readouts")
        self.last = Picture(env.step, ns, sensors, encoders, rgb, path, ready)
        if self.first is None:
            self.first = self.last
        return self.last

    def close(self):
        self.worker.shutdown(wait=True)
        for job in self.pending:
            job.result()


def materialize(picture, path):
    """Keep an independent reference in the request, never touch historical recordings."""
    import shutil

    source = picture.ready.result()
    try:
        os.link(source, path)
    except OSError:
        with path.open("xb") as out, source.open("rb") as inp:
            shutil.copyfileobj(inp, out)


class Log:
    """Bounded writer. Exhaustion blocks callers instead of dropping states."""

    def __init__(self, root):
        self.root = root
        (root / "queries").mkdir()
        (root / "frames").mkdir()
        self.sink = queue.Queue(80)
        self.fault = None
        self.last_frame = -1
        self.worker = threading.Thread(target=self._write, name="evidence")
        self.worker.start()

    def _write(self):
        from contextlib import ExitStack

        try:
            with ExitStack() as stack:
                files = {
                    key: stack.enter_context(
                        (self.root / (key + ".jsonl")).open("x", encoding="utf8")
                    )
                    for key in ("states", "events", "frames")
                }
                while True:
                    item = self.sink.get()
                    if item is None:
                        return
                    key, doc, image = item
                    if image is not None:
                        path = self.root / doc["path"]
                        with path.open("xb") as f:
                            image.save(f, format="PNG", compress_level=1)
                        doc.update(size=list(image.size), sha256=hashfile(path))
                    row = json.dumps(
                        doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                    )
                    files[key].write(row + "\n")
                    if key == "events" and doc["event"] in (
                        "final",
                        "start",
                        "interrupt",
                        "error",
                    ):
                        for dest in files.values():
                            dest.flush()
        except BaseException as exc:  # noqa: BLE001 - propagate to owner, including shutdown
            self.fault = exc

    def _post(self, item):
        while True:
            if self.fault:
                raise self.fault
            try:
                self.sink.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def event(self, event, *, step, version, **fields):
        row = {"event": event, "step": step, "version": version, "ns": now(), **fields}
        self._post(("events", row, None))

    def record(self, state, **control):
        self._post(("states", {**control, "state": state}, None))

    def capture(self, env, *, final=False):
        if env.info.get("offline_film") or self.last_frame == env.step:
            return
        if (
            self.last_frame >= 0
            and not final
            and not getattr(env, "film_due", lambda: True)()
        ):
            return
        image = env.film().convert("RGB").copy()
        self.last_frame = env.step
        self._post(
            (
                "frames",
                {
                    "step": env.step,
                    "ns": now(),
                    "path": f"frames/{env.step:06d}.png",
                },
                image,
            )
        )

    def close(self):
        self._post(None)
        self.worker.join()
        if self.fault:
            raise self.fault
