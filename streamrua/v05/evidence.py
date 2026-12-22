"""Sensor snapshots and one-way archival sinks. No scoring state reaches the controller."""

from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import png

now = time.monotonic_ns


@dataclass(frozen=True)
class Picture:
    step: int
    ns: int
    sensors: str
    encoders: str
    rgb: str
    ready: object


@dataclass(frozen=True)
class Payload:
    data: bytes
    encode_ns: int

    def read_bytes(self):
        return self.data


def _png(size, pixels):
    began = now()
    data = png.encode(size, pixels)
    return Payload(data, now() - began)


class Camera:
    """Pin the first observation. Hash exact RGB, but measure depth at every new step."""

    def __init__(self, folder):
        self.worker = ThreadPoolExecutor(2, "encode")
        self.first = self.last = self.frame = None
        self.resolution = None
        self.recent = OrderedDict()

    @property
    def latest_step(self):
        return self.last.step if self.last else -1

    def pump(self, env):
        self.frame = self.sense(env)

    def sense(self, env):
        if self.last is not None and self.last.step == env.step:
            return self.last
        image = env.image().convert("RGB")
        ns = now()
        if self.resolution is not None and self.resolution != image.size:
            raise ValueError("Camera resolution changed within the session")
        self.resolution = image.size
        pixels = image.tobytes()
        rgb = hashlib.sha256(pixels).hexdigest()
        key = image.size, rgb
        if key in self.recent:
            ready = self.recent[key]
            self.recent.move_to_end(key)
        else:
            ready = self.worker.submit(_png, image.size, pixels)
            self.recent[key] = ready
            if len(self.recent) > 5:
                _, retired = self.recent.popitem(last=False)
                retired.result()
        sensors, encoders = env.observe(), env.proprioception()
        if not isinstance(sensors, str) or not isinstance(encoders, str):
            raise TypeError("Expected explicit RGB-D and encoder readouts")
        self.last = Picture(env.step, ns, sensors, encoders, rgb, ready)
        if self.first is None:
            self.first = self.last
        return self.last

    def close(self):
        self.worker.shutdown(wait=True)
        for job in self.recent.values():
            job.result()


def materialize(picture, path):
    """Persist the same immutable bytes passed to the provider."""
    payload = picture.ready.result()
    with path.open("xb") as out:
        out.write(payload.data)
    return payload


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
                        data = _png(image.size, image.tobytes()).data
                        with path.open("xb") as f:
                            if f.write(data) != len(data):
                                raise OSError("Short spectator frame write")
                        doc.update(
                            size=list(image.size),
                            sha256=hashlib.sha256(data).hexdigest(),
                        )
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
        image = env.film().convert("RGB")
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
