"""A pool of prewarmed workers. All device selection happens in the parent."""

from __future__ import annotations

import json
import os
import select
import subprocess
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .devices import allocate
from .evidence import Frame, encode, inputs, now, pixels_sha
from .motion import held_object
from .integrity import verify_weights
from .arm import Stream
from .program import measure, prefix_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class Worker:
    timeout = 180

    def __init__(self, card):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=card["uuid"],
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
        )
        env.pop("PYTHONPATH", None)
        self.launch(
            [env["STREAMRUA_MODEL_PY"], "-Bu", str(ROOT / "streamrua/model.py")], env
        )

    def launch(self, command, env):
        self.p = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        self.buffer = bytearray()

    def read(self, kind):
        # A single OS read can contain several program lines. Do not wait
        # for another byte when a complete reply is already buffered.
        while b"\n" not in self.buffer:
            if not select.select([self.p.stdout], [], [], self.timeout)[0]:
                raise TimeoutError(f"Fast-RUA timed out waiting for {kind}")
            chunk = os.read(self.p.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("Fast-RUA worker exited unexpectedly")
            self.buffer.extend(chunk)
            if len(self.buffer) > 2**20:
                raise ValueError("Oversized inference reply")
        line, _, self.buffer = self.buffer.partition(b"\n")
        reply = json.loads(line)
        if reply["kind"] not in ((kind,) if isinstance(kind, str) else kind):
            raise ValueError("Out-of-order reply")
        return reply

    def infer(self, request, images, on_start=None, *, latest=None):
        q = {
            **request,
            "image_sizes": [im.size for im in images],
            "notify": on_start is not None,
            "check_version": latest is not None,
        }
        if latest is not None and "measurements" not in request:
            raise ValueError("Only arm requests can check the version before decoding")
        self.p.stdin.write((encode(q) + "\n").encode())
        for im in images:
            self.p.stdin.write(im.tobytes())
        self.p.stdin.flush()
        if on_start:
            msg = self.read("started")
            if msg["seq"] != request["seq"]:
                raise RuntimeError("Start sequence mismatch")
            on_start(msg["forward_start_ns"])
        # The parent can hash its own snapshots during the forward. Validate
        # the worker's independently decoded pixels before any call is visible.
        expected = [pixels_sha(im) for im in images]
        result, returned = self.read_decision(request, latest)
        if any(result[k] != request[k] for k in ("seq", "version", "instruction")):
            raise RuntimeError("Decision identity mismatch")
        if result["rgb_sha256"] != expected:
            raise RuntimeError("Model input mismatch")
        return result, returned

    def read_decision(self, request, latest):
        cancelled = partial = None
        tokens = 0
        check = self.read("before_motion" if latest is not None else "decision")
        while check["kind"] != "decision":
            if any(check[k] != request[k] for k in ("seq", "version")):
                raise RuntimeError("Wrong request at motion boundary")
            if check["kind"] == "motion_prefix":
                count = check.get("tokens")
                if not prefix_checkpoint(count) or count <= tokens:
                    raise RuntimeError("Invalid motion prefix length")
                tokens = count
            current = latest()
            if type(current) is not int or current < request["version"]:
                raise ValueError("Request version moved backwards")
            if current > request["version"]:
                if tokens:
                    partial = current
                else:
                    cancelled = current
            status = dict(seq=request["seq"], requested=current)
            self.p.stdin.write((encode(status) + "\n").encode())
            self.p.stdin.flush()
            allowed = (
                ("motion_prefix", "decision")
                if current == request["version"]
                else "decision"
            )
            check = self.read(allowed)
        result = check
        returned = now()
        if result.get("cancelled_by") != cancelled or (
            cancelled is not None and ("arm_first" in result or "program" in result)
        ):
            raise RuntimeError("Motion cancellation mismatch")
        program = result.get("program") or {}
        if (
            program.get("prefix_cancelled_by") != partial
            or (program.get("stop_reason") == "superseded_prefix")
            != (partial is not None)
            or (
                partial is not None
                and (
                    "arm_first" in result
                    or program.get("lines") != []
                    or len(program["ids"]) != tokens
                )
            )
        ):
            raise RuntimeError("Motion prefix cancellation mismatch")
        return result, returned

    def ack(self, seq, superseded):
        self.p.stdin.write(
            (encode(dict(ack=seq, superseded=superseded)) + "\n").encode()
        )
        self.p.stdin.flush()

    def close(self):
        try:
            self.p.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.p.wait(12)
        except subprocess.TimeoutExpired:
            self.p.terminate()
            try:
                self.p.wait(8)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.p.stdout.close()
        return self.p.returncode


class Replicas:
    def __init__(self, count, policy="arm"):
        if count not in (1, 4):
            raise ValueError("Use one or four replicas")
        if policy not in ("tools", "arm"):
            raise ValueError("Unknown control policy")
        self.policy = policy
        self.start_ns = now()
        self.sha256 = verify_weights(os.environ["STREAMRUA_WEIGHTS"])
        self.check_ms = (now() - self.start_ns) / 1e6
        self.cards, self.samples = allocate(count)
        self.workers = []
        self.meta = []
        self.cold = []
        try:
            for c in self.cards:
                self.workers.append(Worker(c))
        except BaseException:
            self.close()
            raise

    def binding(self, index):
        return self.cards[index]["uuid"]

    def warm(self, frame):
        im, _ = frame.image.result()
        images = inputs(im, frame.proposals)

        def prepare(item):
            i, w = item
            meta = w.read("ready")
            if meta["weights_sha256"] != self.sha256:
                raise RuntimeError("Unexpected checkpoint")
            if meta["device"] != self.binding(i):
                raise RuntimeError("Worker binding")
            q = dict(seq=0, version=0, instruction="有哪些可选的饮料？")
            if self.policy == "arm" and (len(self.workers) == 1 or i >= 2):
                q["warm_program"] = True
            calls = []
            for _ in range(2):
                result, stamp = w.infer(q, images)
                calls.append(dict(**result, returned_ns=stamp))
            return dict(logical=i, **meta, warmup=calls)

        with ThreadPoolExecutor(len(self.workers)) as executor:
            self.meta = list(executor.map(prepare, enumerate(self.workers)))
        self.ready_ns = now()

    def close(self):
        with ThreadPoolExecutor(4) as executor:
            return list(executor.map(lambda w: w.close(), self.workers))


@dataclass
class Job:
    seq: int
    version: int
    kind: str
    frame: Frame
    text: str
    previous: str
    paused: bool
    queued_ns: int = field(default_factory=now)
    assigned_ns: int = 0
    returned_ns: int = 0
    received_ns: int = 0
    worker: int = -1
    reply: dict | None = None
    stream: Stream | None = None

    @property
    def step(self):
        return self.frame.row["step"]

    def info(self):
        return dict(
            seq=self.seq, version=self.version, kind=self.kind, input_step=self.step
        )


class Dispatch:
    """One pending slot per priority. The receipt fault never occupies a worker."""

    def __init__(self, gate, replicas):
        self.gate = gate
        self.cv = gate.cv
        self.log = gate.log
        self.fg = self.bg = None
        self.closed = False
        self.count = len(replicas.workers)
        self.threads = []
        self.next_observer = 0
        for i, w in enumerate(replicas.workers):
            t = threading.Thread(
                target=self.serve, args=(i, w), name=f"dispatch-{i}", daemon=True
            )
            self.threads.append(t)
            t.start()

    def offer(self, job):
        attr = "fg" if job.kind == "command" else "bg"
        old = getattr(self, attr)
        if old:
            self.log.event("coalesced", **old.info(), replacement=job.seq)
        self.log.event("queued", **job.info(), queued_ns=job.queued_ns)
        setattr(self, attr, job)
        self.cv.notify_all()

    def cancel_pending(self):
        for j in (self.fg, self.bg):
            if j:
                self.log.event("coalesced", **j.info(), replacement=None)
        self.fg = self.bg = None

    def take(self, i):
        with self.cv:
            while not self.closed:
                if self.fg and (self.count == 1 or i >= 2):
                    # Prefer the command lane. A busy command lane frees its sibling.
                    if i == 3 and not self.front_busy:
                        self.cv.wait(0.005)
                        continue
                    job, self.fg = self.fg, None
                    if i == 2:
                        self.front_busy = True
                elif self.bg and (self.count == 1 or i == self.next_observer):
                    job, self.bg = self.bg, None
                    self.next_observer = 1 - i
                else:
                    self.cv.wait()
                    continue
                job.assigned_ns, job.worker = now(), i
                self.log.event(
                    "assigned", **job.info(), worker=i, assigned_ns=job.assigned_ns
                )
                return job
        return None

    front_busy = False

    def push(self, job, fields):
        with self.cv:
            job.stream.push(fields)
            self.log.event(
                "arm_call",
                **job.info(),
                **fields,
                step=self.gate.step,
                active=self.gate.active,
                requested=self.gate.requested,
            )

    def drain(self, worker, job):
        while True:
            msg = worker.read(("arm_call", "arm_end"))
            if msg["seq"] != job.seq:
                raise ValueError("Mixed program streams")
            if msg["kind"] == "arm_call":
                self.push(job, msg["fields"])
                continue
            program = msg["program"]
            if program["lines"] != job.stream.lines:
                raise ValueError("Stream and completed program disagree")
            with self.cv:
                job.reply["program"] = program
                job.stream.error = program["error"]
                self.log.event(
                    "arm_end",
                    **job.info(),
                    step=self.gate.step,
                    backend=program["backend"],
                    error=program["error"],
                    tokens=len(program["ids"]),
                    superseded=program["stop_reason"] == "superseded",
                )
            return

    def forward_allowed(self, job, worker_index):
        """Skip obsolete work without making a fresh image wait for env.step.

        The version only increases and closed never reverts. A concurrent
        edit may still make this computation obsolete, just as it can during
        inference. Only deliver() and handover() may grant control, both
        under the commit lock and with fresh version checks.
        """
        if job.version == self.gate.requested and not self.closed:
            return True
        with self.cv:
            self.log.event("dropped_before_forward", **job.info())
            if worker_index == 2:
                self.front_busy = False
            self.cv.notify_all()
        return False

    def serve(self, i, w):
        try:
            while (j := self.take(i)) is not None:
                frame = j.frame
                scene, render_ns = frame.image.result(timeout=10)
                images = inputs(scene, frame.proposals)
                held = held_object(frame.row)
                index = next(
                    (k for k, p in enumerate(frame.proposals, 1) if p["body"] == held),
                    None,
                )
                q = dict(
                    version=j.version,
                    seq=j.seq,
                    instruction=j.text,
                    previous=j.previous,
                    held=index if j.kind == "command" else None,
                    grip_check=j.kind == "observe" and bool(held),
                    paused=j.paused,
                )
                if self.gate.policy == "arm" and j.kind == "command":
                    q["measurements"] = measure(
                        frame.row, frame.proposals, self.gate.motion.base
                    )
                req = dict(
                    **q,
                    kind=j.kind,
                    step=j.step,
                    worker=i,
                    proposals=frame.proposals,
                    state_sha256=frame.row["state_sha256"],
                    render_ns=render_ns,
                    phase=frame.row["phase"],
                    queued_ns=j.queued_ns,
                    assigned_ns=j.assigned_ns,
                )
                if not self.forward_allowed(j, i):
                    continue

                def start(ts):
                    self.log.event(
                        "forward_started", **j.info(), forward_start_ns=ts, worker=i
                    )
                    if j.kind == "command":
                        self.gate.on_start(j.version)

                if self.gate.interactive and "measurements" in q:
                    j.reply, j.returned_ns = w.infer(
                        q, images, start, latest=lambda: self.gate.requested
                    )
                else:
                    j.reply, j.returned_ns = w.infer(q, images, start)
                if "arm_first" in j.reply:
                    j.stream = Stream(j.seq)
                    self.push(j, j.reply["arm_first"])
                self.log.event(
                    "worker_return",
                    **j.info(),
                    worker=i,
                    returned_ns=j.returned_ns,
                    render_ns=render_ns,
                    forward_start_ns=j.reply["forward_start_ns"],
                    forward_end_ns=j.reply["forward_end_ns"],
                    selected=j.reply["selected"],
                    margin=j.reply["margin"],
                    cancelled_by=j.reply.get("cancelled_by"),
                    prefix_cancelled_by=(j.reply.get("program") or {}).get(
                        "prefix_cancelled_by"
                    ),
                    prefix_length=len((j.reply.get("program") or {}).get("ids", [])),
                )
                with self.cv:
                    if i == 2 and j.stream is None:
                        self.front_busy = False
                    if self.closed:
                        self.log.event("discard", **j.info(), reason="closing")
                    else:
                        self.gate.receive(j)
                    outdated = j.version < self.gate.requested
                    self.cv.notify_all()
                if j.stream is not None:
                    w.ack(j.seq, outdated)
                    self.drain(w, j)
                    if i == 2:
                        with self.cv:
                            self.front_busy = False
                            self.cv.notify_all()
                self.log.tasks.append(
                    self.log.disk.submit(self.log.archive, j.seq, images, req, j.reply)
                )
        except BaseException:
            with self.cv:
                self.gate.error = traceback.format_exc()
                self.cv.notify_all()

    def close(self):
        with self.cv:
            self.closed = True
            self.cancel_pending()
            self.cv.notify_all()
        for t in self.threads:
            t.join()
