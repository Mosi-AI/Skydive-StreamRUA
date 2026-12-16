"""Keep rendering, encoding and disk writes outside the control tick.

The main thread only detaches a scene. Futures bind a specific physical step
to its camera exposure, model request, live display and lossless archive.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
import queue
import threading
from PIL import Image

from ..evidence import Movie, RENDERERS, encode, now, pixels_sha, render
from ..physics import HZ
from .sensors import observation


class Views:
    def __init__(self, plant, reference):
        self.plant = plant
        self.jobs = queue.SimpleQueue()
        self.free = queue.SimpleQueue()
        self.threads = []
        ready = []
        try:
            for i in range(RENDERERS):
                model, snapshot = plant.render_args()
                done = Future()
                ready.append(done)
                t = threading.Thread(
                    target=render,
                    args=(model, snapshot, self.jobs, self.free, done, now),
                    name=f"rgb-{i}",
                    daemon=True,
                )
                t.start()
                self.threads.append(t)
            if any(f.result(60) != reference for f in ready):
                raise ValueError("Detached rendering changed the exposure")
        except BaseException:
            self.close()
            raise

    def capture(self):
        reuse = self.free.get_nowait() if not self.free.empty() else None
        _, scene = self.plant.render_args(reuse)
        image = Future()
        self.jobs.put((scene, image))
        return image

    def close(self):
        for _ in self.threads:
            self.jobs.put(None)
        for thread in self.threads:
            thread.join()


def pixels(source):
    if isinstance(source, Future):
        return source.result()
    return source, None


def snapshot(source, details):
    image, rendered = pixels(source)
    pic = observation(image, details)
    buf = BytesIO()
    pic.save(buf, format="PNG", compress_level=1)
    return dict(
        png=buf.getvalue(), rgb=pixels_sha(pic), rendered=rendered, prepared=now()
    )


def publish(web, state, source):
    frame, _ = pixels(source)
    with BytesIO() as buffer:
        frame.save(buffer, format="JPEG", quality=90)
        return web.publish_camera(state, buffer.getvalue())


class Log:
    def __init__(self, path):
        Image.new("RGB", (1, 1)).save(BytesIO(), "PNG", compress_level=1)
        self.root = path
        self._events = (path / "events.jsonl").open("x", encoding="utf8", buffering=1)
        self.steps = (path / "steps.jsonl").open("x", encoding="utf8", buffering=65536)
        self.lock = threading.Lock()
        self.raw = Movie(path / "camera.mkv", raw=True)
        self.io = ThreadPoolExecutor(1, thread_name_prefix="steps")
        self.view = ThreadPoolExecutor(1, thread_name_prefix="display")
        self.events = ThreadPoolExecutor(1, thread_name_prefix="event")
        self.preparation = ThreadPoolExecutor(2, thread_name_prefix="prompt")
        self.jobs = []

    def event(self, event, **fields):
        with self.lock:
            packet = dict(event=event, ts=now(), **fields)
            self.jobs.append(self.events.submit(self._write, packet))

    def _write(self, event):
        if event["event"] == "dispatch":
            image = event.pop("exposure").result()
            event["rgb"] = image["rgb"]
            event["prepared_ns"] = image["prepared"]
            with (self.root / f"input-{event['seq']:03d}.png").open("xb") as f:
                f.write(image["png"])
        print(encode(event), file=self._events)

    def prepare(self, source, details):
        return self.preparation.submit(snapshot, source, details)

    def capture(self, source, row):
        self.jobs.append(self.io.submit(self._archive, source, row))

    def _archive(self, source, row):
        frame, stamp = pixels(source)
        self.raw.push(frame, round(row["step"] * 1e9 / HZ))
        print(
            encode(
                dict(
                    **row,
                    rgb=pixels_sha(frame),
                    render_ns=stamp or row.get("captured_ns", row["begin_ns"]),
                )
            ),
            file=self.steps,
        )
        if row["step"] % 20 == 0:
            self.steps.flush()

    def display(self, web, state, source):
        self.jobs.append(self.view.submit(publish, web, state, source))

    def close(self):
        for pool in (self.preparation, self.events, self.io, self.view):
            pool.shutdown(wait=True)
        self.steps.close()
        self._events.close()
        self.raw.close()
        for job in self.jobs:
            job.result()
