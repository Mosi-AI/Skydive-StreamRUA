"""Separate the physics clock from camera, storage and presentation clocks."""

from __future__ import annotations

import hashlib
import io
import json
import queue
import threading
import time
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from PIL import Image

from .display import DISPLAY_MS, publication_ns
from .physics import HEIGHT, HZ, SETTLE, WIDTH

RENDERERS = 3
now = time.monotonic_ns


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def pixels_sha(img):
    return hashlib.sha256(img.tobytes()).hexdigest()


def inputs(scene, proposals):
    return [scene] + [
        scene.crop(p["crop_xyxy"]).resize((128, 192), Image.Resampling.BICUBIC)
        for p in proposals
    ]


@dataclass
class Frame:
    row: dict
    proposals: list
    image: Future


class Ledger:
    def __init__(self, folder):
        # Importing PngImagePlugin alone still leaves Pillow's format registry
        # lazy. A first save on the writer can delay a concurrent physics tick.
        # Exercise the exact archive encoder before any active control step.
        Image.new("RGB", (1, 1)).save(io.BytesIO(), format="PNG", compress_level=1)
        self.folder = folder
        self.events = []
        self.recent = None
        self.log = (folder / "events.jsonl").open("x", encoding="utf8", buffering=65536)
        self.archive_file = zipfile.ZipFile(folder / "inference.zip", "x")
        self.disk = ThreadPoolExecutor(1, thread_name_prefix="events")
        self.lock = threading.Lock()
        self.tasks = []

    def event(self, event, **fields):
        with self.lock:
            data = dict(event=event, at_ns=now(), **fields)
            self.events.append(data)
            self.tasks.append(self.disk.submit(self.write, data))
            return data

    def write(self, data):
        self.log.write(encode(data) + "\n")
        if data["event"] in ("command", "handover", "phase", "failure", "closed"):
            self.log.flush()

    def archive(self, seq, images, req, output):
        prefix = f"{seq:05}/"
        keep = self.recent is not None and req["kind"] == "command"
        pngs = [] if keep else None
        for i, img in enumerate(images):
            buf = io.BytesIO()
            img.save(buf, format="PNG", compress_level=1)
            data = buf.getvalue()
            self.archive_file.writestr(
                prefix + (f"crop-{i}.png" if i else "scene.png"), data
            )
            if keep:
                pngs.append(data)
        self.archive_file.writestr(prefix + "input.json", encode(req))
        self.archive_file.writestr(prefix + "output.json", encode(output))
        if keep:
            self.recent.add(req, output, tuple(pngs))

    def close(self):
        self.disk.shutdown()
        self.log.close()
        self.archive_file.close()
        for f in self.tasks:
            f.result()


def render(model, warmup, jobs, free_scenes, ready, clock):
    """One private GL context per thread. Jobs contain only detached MjvScene instances."""
    import mujoco

    gl = ctx = None
    try:
        gl = mujoco.GLContext(WIDTH, HEIGHT)
        gl.make_current()
        ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
        rect = mujoco.MjrRect(0, 0, WIDTH, HEIGHT)
        buf = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)

        def camera(scene):
            mujoco.mjr_render(rect, scene, ctx)
            mujoco.mjr_readPixels(buf, None, rect, ctx)
            return Image.fromarray(np.ascontiguousarray(buf[::-1]))

        ready.set_result(pixels_sha(camera(warmup)))
        del warmup
        while (job := jobs.get()) is not None:
            scene, result = job
            try:
                result.set_result((camera(scene), clock()))
            except Exception as exc:  # noqa: BLE001 - propagate errors to the consumer
                result.set_exception(exc)
            finally:
                free_scenes.put(scene)
    except Exception as exc:
        if not ready.done():
            ready.set_exception(exc)
        else:
            raise
    finally:
        if ctx is not None:
            ctx.free()
        if gl is not None:
            gl.free()


class Movie:
    def __init__(self, path, *, raw=False, size=(WIDTH, HEIGHT)):
        import av

        self.container = av.open(
            str(path), "w", options={} if raw else {"movflags": "+faststart"}
        )
        self.stream = self.container.add_stream(
            "libx264rgb" if raw else "libx264", rate=HZ
        )
        self.stream.width, self.stream.height = size
        self.stream.pix_fmt = "rgb24" if raw else "yuv420p"
        self.time = Fraction(1, 1000)
        self.stream.time_base = self.time
        self.stream.codec_context.time_base = self.time
        self.stream.options = {
            "preset": "ultrafast" if raw else "veryfast",
            "crf": "0" if raw else "16",
            "threads": "2",
            "bf": "0",
        }
        self.first = None

    def push(self, image, t):
        import av

        if self.first is None:
            self.first = t
        frame = av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")
        frame.pts = round((t - self.first) / 1e6)
        frame.time_base = self.time
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self):
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()


class Recorder:
    """Workers render detached scenes. Only ordered consumers ever wait for a frame."""

    def __init__(self, world, ledger, display=None, *, display_ms=DISPLAY_MS):
        self.ledger = ledger
        self.display = display
        self.display_ms = display_ms
        self.jobs = queue.SimpleQueue()
        self.free = queue.SimpleQueue()
        self.threads = []
        self.futures = []
        self.last = None
        self.peak = 0
        self.written = 0
        self.io = ThreadPoolExecutor(1, thread_name_prefix="movie")
        self.view = ThreadPoolExecutor(1, thread_name_prefix="display")
        self.steps = (ledger.folder / "steps.jsonl").open("x", encoding="utf-8")
        self.raw = Movie(ledger.folder / "frames.mkv", raw=True)
        self.live = Movie(ledger.folder / "realtime.mp4")
        try:
            reference = pixels_sha(world.camera())
            checks = [Future() for _ in range(RENDERERS)]
            for i, f in enumerate(checks):
                t = threading.Thread(
                    target=render,
                    args=(
                        world.sim.model._model,
                        world.scene(),
                        self.jobs,
                        self.free,
                        f,
                        now,
                    ),
                    name=f"camera-{i}",
                    daemon=True,
                )
                self.threads.append(t)
                t.start()
            if not all(f.result(60) == reference for f in checks):
                raise RuntimeError("Parallel render does not match the live camera")
            ledger.event("camera_ready", workers=RENDERERS, sha256=reference)
        except BaseException:
            self.close()
            raise

    def capture(self, world, row):
        # Reuse only a finished scene. A delayed disk or GL job cannot block a tick.
        scene = world.scene(self.free.get_nowait() if not self.free.empty() else None)
        frame = Frame(row, world.candidates(), Future())
        row["scene_ns"] = now()
        row["backlog"] = row["step"] + 1 - self.written
        self.peak = max(self.peak, row["backlog"])
        self.jobs.put((scene, frame.image))
        display = self.view.submit(self.publish, frame) if self.display else None
        self.futures.append(self.io.submit(self.write, frame, display))
        return frame

    def write(self, frame, display):
        row = frame.row
        image, stamp = frame.image.result()
        self.raw.push(image, row["step"] * 50_000_000)
        if row["step"] > SETTLE:
            self.live.push(image, row["begin_ns"])
        line = dict(
            **row,
            rgb_sha256=pixels_sha(image),
            render_ns=stamp,
            display_ns=display.result() if display else None,
        )
        self.steps.write(encode(line) + "\n")
        self.written += 1
        if self.written % 20 == 0:
            self.steps.flush()

    def publish(self, frame):
        image, _ = frame.image.result()
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=92)
        row = frame.row
        if row["step"] > SETTLE:
            due = publication_ns(row["begin_ns"], self.last, self.display_ms)
            time.sleep(max(0, (due - now()) / 1e9))
            self.last = now()
        return self.display(row, out.getvalue())

    def close(self):
        for _ in self.threads:
            self.jobs.put(None)
        for t in self.threads:
            t.join()
        self.view.shutdown()
        self.io.shutdown()
        self.steps.close()
        self.raw.close()
        self.live.close()
        for f in self.futures:
            f.result()
        self.ledger.event("cameras_closed", frames=self.written, peak_backlog=self.peak)
