"""Single-owner execution boundary for the RGB-D agent.

A step-clock recording is useful for CPU functional tests. Its model calls
block simulation and it never supplies real-time performance numbers. The
wall-clock executor polls workers between steps of the active trajectory.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from queue import Empty
import threading
import time

from PIL import Image

from ..evidence import now, save
from ..physics import SETTLE, HZ
from .sensors import catalog, regions
from .control import Drive, Refused, parse
from .policy import validate_goal


@dataclass
class Reply:
    seq: int
    version: int
    task: str
    hand: str | None
    goal: str | None = None
    transfer: str | None = None
    awaiting: bool = False
    lines: list = field(default_factory=list)
    finished: bool = False
    error: str | None = None
    frozen: int | None = None

    def append(self, line, book):
        """Authorize a streamed prefix. Never write or substitute a model call."""
        call = parse(line, book)
        if self.lines and self.lines[-1] == "END":
            raise Refused("Unexpected output after END")
        if not self.goal or self.goal == "Q":
            raise Refused("No visual decision for this action")
        item, destination = self.goal.split()
        if call.loc and call.loc not in (item, destination, self.hand):
            raise Refused("Move outside the model's visual decision")
        # A model once moved the held carton directly over its replacement.
        # Reject that line as soon as it arrives, before the physical force
        # check would fire. A proposed OPEN still needs actual support at
        # execution. Nothing here decides the replacement, height or path.
        if self.hand and self.hand != item and "OPEN" not in self.lines:
            if call.op == "MOVE" and call.loc != self.hand:
                raise Refused("Holding another item during transfer")
            if call.op in ("CLOSE", "END"):
                raise Refused("The previous item has not been released")
        self.lines.append(line)

    def line(self, index):
        limit = self.frozen if self.frozen is not None else len(self.lines)
        if index >= limit:
            raise Refused(self.error or "No authorized line ready")
        return self.lines[index]


class Inbox:
    """Single version sequence shared by browser, microphone and experiments."""

    def __init__(self, log, clock):
        self.log = log
        self.lock = threading.RLock()
        self.cv = threading.Condition(self.lock)
        self.input = deque()
        self.seen = set()
        self.spoken = self.error = None
        self.subtitle = ""
        self.inputs = {}
        self.requested = 0
        self.paused = False
        self.state = dict(
            phase="ready", step=SETTLE, active=0, clock=clock, workers={}, messages=[]
        )
        self.closed = False

    def public(self):
        with self.lock:
            return dict(
                deepcopy(self.state),
                requested=self.requested,
                paused=self.paused,
                closed=self.closed,
                recording=bool(self.spoken),
                subtitle=self.subtitle,
                asr_failed=bool(self.error),
            )

    @property
    def step(self):
        return self.state["step"]

    def remember(self, req, exposure, step, version):
        with self.lock:
            if len(self.inputs) >= 8:
                self.inputs.pop(next(iter(self.inputs)))
            self.inputs[req["seq"]] = (
                exposure,
                dict(**req, step=step, version=version, answers=[]),
            )

    def recent(self):
        with self.lock:
            return [
                dict(
                    seq=seq,
                    step=q["step"],
                    version=q["version"],
                    task=q["task"],
                    count=len(q["answers"]),
                )
                for seq, (_, q) in self.inputs.items()
            ]

    def lookup(self, seq):
        with self.lock:
            if seq not in self.inputs:
                return None
            exposure, meta = self.inputs[seq]
            data = deepcopy(meta)
        image = exposure.result()
        data["rgb"] = image["rgb"]
        return image["png"], data

    def begin_audio(self, uid, expected=None):
        with self.cv:
            if (
                self.closed
                or self.state["phase"] in ("finished", "failed")
                or self.error
                or self.spoken
                or not uid
                or len(uid) > 80
                or uid in self.seen
                or expected is not None
                and expected != self.requested
            ):
                raise ValueError("Unavailable voice input")
            self.seen.add(uid)
            self.spoken = uid, self.requested
            self.subtitle = ""
            self.log.event(
                "voice_start", utterance=uid, version=self.requested, step=self.step
            )

    def transcript(self, uid, text, final):
        with self.cv:
            if not self.spoken or self.spoken[0] != uid:
                self.log.event(
                    "voice_discard", utterance=uid, reason="duplicate_or_unknown"
                )
                return
            version = self.spoken[1]
            if final:
                self.spoken = None
            if version != self.requested or self.closed:
                self.log.event("voice_discard", utterance=uid, reason="superseded")
                return
            self.subtitle = text
            self.log.event(
                "voice_final" if final else "voice_partial",
                utterance=uid,
                version=version,
                step=self.step,
                text=text,
            )
            if final and text.strip():
                try:
                    return self.submit(text, "asr", expected=version)
                except ValueError:
                    self.log.event("voice_discard", utterance=uid, reason="invalid")

    def submit(self, text, source="web", expected=None, pause=False):
        with self.lock:
            if (
                self.closed
                or self.state["phase"] in ("finished", "failed")
                or (expected is not None and expected != self.requested)
                or not isinstance(text, str)
                or not 1 <= len(text.strip()) <= 160
                or "<|" in text
                or "|>" in text
            ):
                raise ValueError("Stale, empty or invalid instruction")
            if pause:
                self.paused = not self.paused
                self.log.event(
                    "pause", source=source, step=self.state["step"], paused=self.paused
                )
                return self.requested
            self.requested += 1
            if source != "asr":
                self.subtitle = ""
            stamp = now()
            self.state["latest"] = text.strip()
            self.input.append((self.requested, text.strip(), stamp))
            self.log.event(
                "request",
                version=self.requested,
                step=self.state["step"],
                text=text.strip(),
                source=source,
                received_ns=stamp,
            )
            return self.requested


class Session:
    def __init__(
        self,
        plant,
        workers,
        inbox,
        shuffle,
        strategy="direct",
        capture="arrival",
        preempt=False,
        early_text=False,
    ):
        self.plant = plant
        self.pool = workers
        self.strategy = strategy
        self.capture = capture
        self.preempt = preempt
        self.early_text = early_text
        self.gate = inbox
        self.scope = now()
        self.log = inbox.log
        shot = plant.expose()
        self.pic = Image.fromarray(shot.color)
        self.book = regions(shot, shuffle)
        self.details = catalog(self.pic, self.book)
        shot.save(self.log.root / "initial.npz")
        self.details.save(self.log.root / "catalog.png")
        save(
            self.log.root / "regions.json",
            dict(camera=shot.metadata(), shuffle=shuffle, book=self.book),
        )
        self.drive = Drive(self.book)
        self.jobs = {}
        self.messages = []
        self.due = None
        self.prepared = None
        self.version = 0
        self.active = None
        self.proposed = None
        self.disagreement = False
        self.web = None
        self.views = None
        self.clock = inbox.state["clock"]
        self.last_check = -1
        self.checked_seq = 0
        self.log.capture(
            self.pic,
            dict(**plant.reading, version=0, requested=0, control=None, begin_ns=now()),
        )
        self.gate.state["models"] = [
            dict(role=m["role"], model=m["model"], device=m["device"])
            for m in workers.meta
        ]
        self.log.event("scene", count=len(self.book), step=plant.step)
        self.status("ready")

    def status(self, phase):
        with self.gate.lock:
            self.gate.state.update(
                step=self.plant.step,
                phase=phase,
                active=self.drive.owner,
                messages=self.messages[-8:],
                hand=self.drive.hand(),
                width=self.plant.reading["width"],
                current=self.drive.call.text if self.drive.call else None,
                goal=self.active.goal if self.active else None,
                disagreement=self.disagreement,
            )

    def requests(self):
        with self.gate.lock:
            while self.gate.input:
                version, msg, stamp = self.gate.input.popleft()
                self.messages.append(msg)
                if self.active and self.active.frozen is None:
                    self.active.frozen = len(self.active.lines)
                self.version = version
                self.proposed = None
                self.due = version
                self.prepared = None
                self.disagreement = False
                self.log.event(
                    "pending",
                    version=version,
                    owner=self.drive.owner,
                    received_ns=stamp,
                    step=self.plant.step,
                )
        if self.due is not None:
            # Bind the colour exposure to the edit immediately. Its rendering
            # can overlap a review that still occupies the only worker.
            if self.capture == "arrival" and (
                not self.prepared or self.prepared[1] != self.drive.hand()
            ):
                self.prepared = (
                    self.plant.step,
                    self.drive.hand(),
                    self.log.prepare(self.pic, self.details),
                )
            index = self.pool.free("plan")
            if index is not None:
                self.proposed = self.dispatch(index, "plan", self.prepared)
                self.due = None
                self.prepared = None

    def dispatch(self, index, task, prepared=None):
        seq = len(self.jobs) + 1
        source, hand, exposure = prepared or (
            self.plant.step,
            self.drive.hand(),
            self.log.prepare(self.pic, self.details),
        )
        req = dict(
            seq=seq,
            task=task,
            messages=list(self.messages),
            hand=hand,
            letters=list(self.book),
        )
        job = Reply(seq, self.version, task, hand)
        self.jobs[seq] = job
        self.log.event(
            "dispatch",
            step=source,
            worker_step=self.plant.step,
            worker=index,
            version=self.version,
            exposure=exposure,
            **req,
        )
        with self.gate.lock:
            self.gate.remember(req, exposure, source, self.version)
            self.gate.state["workers"][index] = dict(
                seq=seq,
                version=self.version,
                kind=task,
                step=source,
                lines=[],
                goal=None,
                done=False,
            )
        task = "decide" if self.pool.split and task == "plan" else task
        # Text resolution consumes no pixels. Pair the image with this exact
        # request when the model finishes resolving it, even across a revision.
        early = (
            self.early_text
            and self.strategy in ("planned", "resolved")
            and len(req["messages"]) > 1
        )
        self.pool.submit(
            index,
            dict(
                req,
                task=task,
                strategy=self.strategy,
                early_text=early,
                scope=[self.scope, self.version],
            ),
            exposure,
            obsolete=self.cancel(job.version),
        )
        return job

    def cancel(self, version):
        if not self.preempt:
            return None
        return lambda: self.gate.requested > version

    def send_motion(self):
        job = self.proposed
        if not job or not job.awaiting or job.version != self.version:
            return
        index = self.pool.free("act")
        if index is None:
            return
        job.awaiting = False
        req = dict(
            seq=job.seq, hand=job.hand, goal=job.goal, task="act", transfer=job.transfer
        )
        self.log.event(
            "actor", version=job.version, worker=index, step=self.plant.step, **req
        )
        with self.gate.lock:
            self.gate.state["workers"][index] = dict(
                seq=job.seq,
                version=job.version,
                kind="act",
                step=self.plant.step,
                lines=[],
                goal=job.goal,
                plan=job.transfer,
                done=False,
            )
        self.pool.submit(index, req, obsolete=self.cancel(job.version))

    def arrival(self, event):
        job = self.jobs[event["seq"]]
        kind = event["kind"]
        late = job.version != self.gate.requested
        split = job.task == "plan" and self.pool.roles[event["worker"]] == "decide"
        if split and kind == "complete":
            event = dict(event, kind="decided")
        self.log.event(
            "reply", step=self.plant.step, late=late, version=job.version, **event
        )
        item = self.gate.inputs.get(job.seq)
        if item and "prompt" in event:
            item[1]["answers"].append(
                {k: event[k] for k in ("kind", "prompt", "text", "ids", "worker")}
            )
        label = self.gate.state["workers"][event["worker"]]
        if kind in ("resolve", "plan"):
            label[kind] = event["text"]
            if kind == "plan":
                job.transfer = event["text"].strip()
        if kind == "vision":
            label["goal"] = event["text"]
            try:
                job.goal = validate_goal(event["text"], self.book)
            except ValueError as e:
                job.error = str(e)
        if kind == "call":
            line = event["line"]
            try:
                if not job.error:
                    job.append(line, self.book)
            except Refused as e:
                job.error = str(e)
            label["lines"].append(line)
        if (event.get("cut") or event.get("stopped")) and not (late and self.preempt):
            raise Refused("Invalid preemption of the latest request")
        if kind == "motion" and not job.error and not event.get("cut"):
            expected = [s.strip() for s in event["text"].splitlines() if s.strip()]
            if not expected or expected[-1] != "END" or expected != job.lines:
                job.error = "Incomplete or inconsistent motion stream"
        if kind == "complete":
            job.error = job.error or event.get("error")
            job.finished = not split or late or bool(job.error) or job.goal == "Q"
            job.awaiting = not job.finished
            label.update(done=True, error=job.error, late=late)
            if late:
                self.log.event(
                    "discard", step=self.plant.step, seq=job.seq, version=job.version
                )
            elif job.task == "check" and self.active:
                # Parallel reviews may finish in the opposite order from their
                # captures. An older image cannot overrule the newer reading.
                ignored = job.seq <= self.checked_seq
                conflict = bool(job.error or job.goal != self.active.goal)
                if not ignored:
                    self.checked_seq = job.seq
                    self.disagreement = conflict
                self.log.event(
                    "check",
                    seq=job.seq,
                    step=self.plant.step,
                    goal=job.goal,
                    expected=self.active.goal,
                    agree=not conflict,
                    ignored=ignored,
                )
        if not late and job.task == "plan" and job.error:
            raise Refused(job.error)

    def collect(self, block=False):
        while True:
            try:
                event = self.pool.collect(block, interruptible=self.web is not None)
            except Empty:
                if block and self.web is None:
                    raise TimeoutError("No worker response") from None
                return
            with self.gate.lock:
                self.arrival(event)
            block = False

    def handover(self):
        new = self.proposed
        if not new or new.version != self.version:
            return
        if new.goal == "Q":
            raise Refused("Model requested clarification")
        if new.finished and not new.lines:
            raise Refused("Model did not send a waypoint")
        if not new.lines:
            return
        if new.hand != self.drive.hand():
            raise Refused("Grip changed during inference")
        if self.drive.call and self.drive.call.op != "MOVE":
            return
        join = self.drive.handover(new.version, new.line(0), self.plant.reading)
        self.active = new
        self.proposed = None
        self.log.event(
            "commit",
            version=self.version,
            seq=new.seq,
            after_step=self.plant.step,
            first=new.lines[0],
            join=join,
            stream_open=not new.finished,
        )

    def advance(self):
        ctrl = self.drive
        pending = self.version != ctrl.owner
        recording = self.gate.spoken is not None and self.gate.spoken[1] == self.version
        if ctrl.call is None:
            line = self.active.line(ctrl.index + 1)
            if line == "END" and (pending or recording):
                raise Refused("Pending request at end of reversible movement")
            if (pending or self.disagreement or recording) and line in (
                "CLOSE",
                "OPEN",
            ):
                raise Refused("Unconfirmed gripper transition")
            ctrl.accept(line, self.plant.reading)
            if not ctrl.call:
                self.log.event("end", step=self.plant.step, version=ctrl.owner)
                return False
        begin = now()
        cmd = ctrl.command(self.plant.reading, pending)
        row = self.plant.apply(cmd["action"])
        after = now()
        try:
            reached = ctrl.observe(row)
        finally:
            self.pic = self.views.capture() if self.views else self.plant.color()
            record = dict(
                **row,
                version=ctrl.owner,
                requested=self.version,
                control=cmd,
                begin_ns=begin,
                after_ns=after,
                captured_ns=now(),
                seq=self.active.seq,
            )
            self.log.capture(self.pic, record)
        if reached:
            self.log.event(
                "reached",
                step=row["step"],
                hand=ctrl.hand(),
                supported=ctrl.supported,
                version=ctrl.owner,
                index=ctrl.index,
            )
        self.status("running")
        return True

    def publish(self):
        if self.web is not None:
            self.log.display(self.web, self.gate.public(), self.pic)

    def run(
        self, turns, checks=(), budget=800, review_every=0, idle=900, *, playback=None
    ):
        self.publish()
        scheduled = deque(turns)
        audio = dict(playback or {})
        wanted = set(checks)
        stamp = now()
        start = None
        while self.plant.step < budget:
            step = self.plant.step
            if step in audio:
                voice, path, digest = audio.pop(step)
                voice.play(path, expected=digest)
            while scheduled and scheduled[0][0] <= step:
                self.gate.submit(scheduled.popleft()[1], "script")
            self.requests()
            self.send_motion()
            if (
                self.active
                and self.active.version == self.version
                and self.last_check != step
                and (
                    step in wanted
                    or review_every
                    and step - self.last_check >= review_every
                )
            ):
                index = self.pool.free("check")
                if index is not None:
                    wanted.discard(step)
                    self.dispatch(index, "check")
                    self.last_check = step
            # Real-time control never blocks on a new generation mid-trajectory.
            # Synchronous mode is for reproducible functional tests on slow CPUs.
            wait = bool(
                self.pool.busy and (self.clock == "step" or self.active is None)
            )
            if wait:
                self.status("paused" if self.gate.paused else "thinking")
            self.collect(wait)
            if self.due or self.gate.input:
                self.requests()
            self.send_motion()
            if self.clock == "step" and (
                self.pool.busy or (self.proposed and self.proposed.awaiting)
            ):
                continue
            with self.gate.lock:
                if self.gate.input or self.due:
                    if self.clock == "step" or self.gate.input:
                        continue
                if self.gate.paused:
                    self.status("paused")
                    start = None
                else:
                    self.handover()
                    if self.active:
                        if start is None:
                            start = now()
                        if not self.advance():
                            if scheduled or wanted or audio:
                                raise Refused(
                                    "Episode ended before all requested events"
                                )
                            self.status("finished")
                            break
                    else:
                        self.status("thinking" if self.proposed else "ready")
            if not self.active or self.gate.paused:
                if now() - stamp > idle * 1e9:
                    raise TimeoutError("Input deadline expired")
                time.sleep(0.01)
                continue
            stamp = now()
            self.publish()
            if self.clock == "wall":
                target = start + round(1e9 / HZ)
                wait_s = (target - now()) / 1e9
                if wait_s > 0:
                    time.sleep(wait_s)
                start = max(target, now() - int(0.002e9))
        else:
            raise Refused("Control step budget exhausted")
        while self.pool.busy:
            self.collect(True)
        if self.disagreement:
            raise Refused("Visual check did not confirm the goal")
        return self.plant.step
