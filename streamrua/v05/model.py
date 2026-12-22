"""Ephemeral visual model sessions. Speculation and foreground never queue behind each other."""

from __future__ import annotations

import copy
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from ..bench.recorder import save
from ..shared.backends import Conversation
from .evidence import Picture, materialize

now = time.monotonic_ns
MODEL = "gpt-6.3-astra"


class Cancellation(threading.Event):
    """Wake an idle decoder once. The caller never writes to the RPC pipe."""

    def __init__(self, wake=None):
        super().__init__()
        self._once = threading.Lock()
        self._wake = wake
        self.signal_ns = None

    def set(self):
        with self._once:
            if self.is_set():
                return
            self.signal_ns = now()
            super().set()
            if self._wake is not None:
                self._wake()


@dataclass
class Request:
    seq: int
    version: int
    kind: str
    prompt: str
    picture: Picture
    lane: int
    folder: Path
    step: int
    previous: int | None = None
    reuse_image: bool = False
    first: Picture | None = None
    cancel: Cancellation = field(default_factory=Cancellation)
    created: int = field(default_factory=now)
    text: str = ""
    ended: bool = False
    resume: bool = False

    @property
    def trusted(self):
        return self.ended and self.resume and not self.cancel.is_set()


@dataclass(frozen=True)
class Reply:
    request: Request
    ns: int
    event: str
    data: dict


def worker_fields(reply, *, stale):
    """Keep transport receipts identical during execution and after cancellation."""
    return dict(
        version=reply.request.version,
        seq=reply.request.seq,
        received=reply.ns,
        kind=reply.event,
        stale=stale,
        **reply.data,
    )


class CameraThread(Conversation):
    """Restore an original view as well as text if a cancelled turn lost its context."""

    # Bound the resident context by actual usage as well as completed replies.
    # A missing usage receipt forces an explicit fresh history on the next turn.
    max_turns = 16
    max_prefix_tokens = 24_576
    first_image = None

    def wake(self):
        # The transport filters out packets without a matching thread or RPC id.
        # Wake its blocking queue.get immediately without racing a stdin writer.
        # A pending turn/start must still yield an id before it can be interrupted.
        self._queue.put_nowait({})

    def _send(self, obj):
        super()._send(obj)
        if obj.get("method") == "turn/interrupt":
            self.turn["interrupt_sent_ns"] = now()

    def _inputs(self, prompt, image):
        values = super()._inputs(prompt, image)
        if self.first_image is not None:
            values.insert(1, super()._inputs("", self.first_image)[-1])
        return values


class Lane:
    def __init__(self, actor, output):
        self.actor = actor
        self.output = output
        self.latest = None
        self.wire_seq = 0
        self.pool = ThreadPoolExecutor(1, "vision-policy")
        self.archiver = ThreadPoolExecutor(1, "model-evidence")
        self.writes = deque()
        self.write_error = None
        self.futures = deque()

    def submit(self, q):
        last = self.latest
        if last and not last.ended and not last.cancel.is_set():
            raise ValueError("Lane busy")
        if q.previous is not None and not (
            last and last.trusted and last.seq == q.previous
        ):
            raise ValueError("Unverified predecessor")
        self.latest = q
        self.futures.append(self.pool.submit(self._run, q))

    @staticmethod
    def _persist(q):
        encoded = materialize(q.picture, q.folder / "image.png")
        if q.first is not None:
            materialize(q.first, q.folder / "first.png")
        save(
            q.folder / "input.json",
            {
                "seq": q.seq,
                "version": q.version,
                "kind": q.kind,
                "step": q.step,
                "image_step": q.picture.step,
                "captured_ns": q.picture.ns,
                "sensors": q.picture.sensors,
                "encoders": q.picture.encoders,
                "rgb": q.picture.rgb,
                "encode_ns": encoded.encode_ns,
                "wire_image": not q.reuse_image,
                "first_rgb": q.first.rgb if q.first is not None else None,
                "previous": q.previous,
                "created_ns": q.created,
                "lane": q.lane,
                "prompt": q.prompt,
            },
        )

    def _archive(self, fn, *args):
        # Two requests worth of outstanding evidence at most. A slow disk
        # applies backpressure. Do not silently lose an input or partial reply.
        while self.writes and (len(self.writes) >= 4 or self.writes[0].done()):
            self._completed(self.writes.popleft())
        job = self.archiver.submit(fn, *args)
        job.add_done_callback(self._completed)
        self.writes.append(job)

    def _completed(self, job):
        error = job.exception()
        if error is not None and self.write_error is None:
            self.write_error = error

    def check(self):
        while self.futures and self.futures[0].done():
            self.futures.popleft().result()
        if self.write_error is not None:
            raise RuntimeError("Failed to record model evidence") from self.write_error

    @staticmethod
    def _raw(folder, text):
        with (folder / "raw.txt").open("x", encoding="utf-8") as out:
            out.write(text)

    def _run(self, q):
        values = []

        def emit(event, **data):
            self.output.put(Reply(q, now(), event, data))

        try:
            self._archive(self._persist, q)
            if q.cancel.is_set():
                emit(
                    "finish", cancelled=True, resume=False, signal_ns=q.cancel.signal_ns
                )
                return
            self.wire_seq += 1
            self.actor.prepare_request(
                self.wire_seq, self.wire_seq - 1 if q.previous else None
            )
            self.actor.first_image = (
                q.first.ready.result() if q.first is not None else None
            )
            image = None if q.reuse_image else q.picture.ready.result()
            if q.cancel.is_set():
                emit(
                    "finish", cancelled=True, resume=False, signal_ns=q.cancel.signal_ns
                )
                return
            emit("begin")
            for delta in self.actor.stream(q.prompt, image, q.cancel):
                if not delta:
                    continue
                if not isinstance(delta, str):
                    raise TypeError("Non-text delta")
                values.append(delta)
                emit("delta", text=delta)
                if sum(map(len, values)) > 8192:
                    raise ValueError("Model output too long")
            meta = {
                k: v for k, v in self.actor.turn.items() if k not in {"id", "thread"}
            }
            emit(
                "finish",
                cancelled=q.cancel.is_set(),
                signal_ns=q.cancel.signal_ns,
                **copy.deepcopy(meta),
            )
        except Exception as error:  # noqa: BLE001 - owner decides whether a failed request was stale
            emit("fault", error=f"{type(error).__name__}: {str(error)[:420]}")
        finally:
            self._archive(self._raw, q.folder, "".join(values))

    def close(self):
        if self.latest is not None and not self.latest.ended:
            self.latest.cancel.set()
        self.pool.shutdown(wait=True)
        self.archiver.shutdown(wait=True)
        self.actor.close()
        self.check()
        for future in self.futures:
            future.result()


class Inference:
    """One foreground stream, one replaceable stream. Each has its own app-server process."""

    def __init__(self, root, factory=CameraThread, *, model=MODEL):
        self.root = Path(root)
        self.lanes = []
        self.inbox = queue.SimpleQueue()
        self.sequence = 0
        try:
            for _ in range(2):
                actor = factory(model=model, reuse=True, steer=True, timeout=75)
                self.lanes.append(Lane(actor, self.inbox))
            save(
                self.root / "provider.json",
                [lane.actor.metadata for lane in self.lanes],
            )
        except BaseException:
            self.close()
            raise

    def submit(
        self, *, lane, previous, version, kind, prompt, picture, step, first=None
    ):
        self.sequence += 1
        folder = self.root / "queries" / f"{self.sequence:04d}"
        folder.mkdir()
        req = Request(
            self.sequence,
            version,
            kind,
            prompt,
            picture,
            lane,
            folder,
            step,
            cancel=Cancellation(getattr(self.lanes[lane].actor, "wake", None)),
            previous=previous.seq if previous else None,
            reuse_image=bool(previous and previous.picture.rgb == picture.rgb),
            first=first,
        )
        self.lanes[lane].submit(req)
        return req

    def poll(self):
        for lane in self.lanes:
            lane.check()
        while True:
            try:
                msg = self.inbox.get_nowait()
            except queue.Empty:
                return
            job = msg.request
            if job.ended:
                raise RuntimeError("Model produced data after stream closure")
            if msg.event == "delta":
                job.text += msg.data["text"]
            if msg.event in ("finish", "fault"):
                job.ended = True
                job.resume = (
                    msg.event == "finish"
                    and bool(msg.data.get("resume"))
                    and not msg.data.get("cancelled")
                )
            yield msg

    def close(self):
        with ExitStack() as stack:
            for lane in self.lanes:
                stack.callback(lane.close)
                if lane.latest and not lane.latest.ended:
                    lane.latest.cancel.set()
