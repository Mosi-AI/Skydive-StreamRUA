"""Single-writer numeric control with preemptible, versioned inference."""

from __future__ import annotations

import math
import queue
import time
from collections import deque
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass, replace

from ..actions.base import Move, Program
from ..bench.live import Live
from .perception import Views, format_prompt
from .stimulus import Proprioception, Speaker
from .voice import Voice

now = time.monotonic_ns


@dataclass
class Generation:
    seq: int
    version: int
    dispatched: int
    program: Program
    ended: bool = False
    invalid: bool = False


@dataclass(frozen=True)
class Command:
    seq: int
    version: int
    index: int
    line: str
    move: Move


class Session:
    """Only this thread reads or writes the simulator.

    Keep the last model setpoint under pressure between moves, including ASR
    and decoding. An edit can replace an active segment at a tick boundary.
    Queue entries are never carried over to a new version.
    """

    def __init__(self, env, model, writer, opts):
        self.env, self.model, self.log, self.opts = env, model, writer, opts
        self.views = Views(writer.root)
        self.version = self.owner = self.view = self.quiet = 0
        self.incoming = queue.Queue(24)
        self.speech = self.live = self.current = self.active = self.speaker = None
        self.pending = deque()
        self.jobs = {}
        self.history = []
        self.locked = False
        self.done = True
        self.error = ""
        self.timing = {}
        self.due = 0
        self.period = round(1e9 / env.info["hz"])
        self.output = {}
        self.resumable = self.camera_sent = None
        self.suspended_onset = None
        self.last_activity = now()

    def event(self, kind, **fields):
        self.log.event(kind, step=self.env.step, **fields)

    def discard(self, reason):
        for cmd in self.pending:
            self.event(
                "discard",
                seq=cmd.seq,
                index=cmd.index,
                version=cmd.version,
                line=cmd.line,
                reason=reason,
            )
        self.pending.clear()

    def cancel(self, reason):
        job = self.current
        if job and not job.ended and not job.invalid:
            self.model.send("cancel", id=job.seq)
            self.event("cancel", seq=job.seq, version=job.version, reason=reason)
        self.discard(reason)

    def request(self, text, source, queued, onset=None):
        if not text.strip() or len(text) > 400 or not text.isprintable():
            raise ValueError("Invalid transcript")
        t = now()
        self.cancel("superseded")
        self.version += 1
        self.history.append({"version": self.version, "text": text, "started": []})
        self.view = self.quiet = 0
        self.last_activity = t
        self.error = ""
        self.timing = {"received": t}
        self.event(
            "request",
            version=self.version,
            received=t,
            queued=queued,
            source=source,
            speech_start=onset,
            text=text,
            owner=self.owner,
        )
        print(f"step {self.env.step}  v{self.version}  {text}", flush=True)
        self.dispatch()

    def motion(self):
        if not self.active:
            return "No motion has started."
        if self.done:
            return "Last command completed. Holding its final drive setpoints."
        return (
            f"Currently executing v{self.owner}: {self.active.line}. "
            "It continues during inference. Your first new MOVE takes over from "
            "the measured pose when available, even if the old motion is unfinished."
        )

    def dispatch(self):
        self.view += 1
        if self.view > self.opts.max_views:
            raise RuntimeError("Observation budget exhausted")
        info = self.env.info
        seq = len(self.jobs) + 1
        begin = now()
        restore = self.resumable != seq - 1 or self.opts.context == "explicit"
        steer = (
            not restore
            and self.opts.context == "steer"
            and self.view == 1
            and self.version > 1
        )
        age = getattr(self.opts, "anchor_age", None)
        if steer and self.opts.anchor:
            snapshot, image_step = self.views.edit(
                self.env, begin, max_age=age if age is not None else 6
            )
        else:
            snapshot = self.views.sense(self.env)
            image_step = snapshot.step
        anchored = image_step != snapshot.step
        elapsed = begin - snapshot.captured if anchored and age is not None else None
        reuse = (
            anchored
            and self.opts.reuse_frame
            and self.camera_sent == (seq - 1, image_step)
        )
        self.camera_sent = None
        first = (
            self.views.first
            if restore and snapshot.step != self.views.first.step
            else None
        )
        # Wire encoding must leave both the historical and current sensor
        # records intact. A fresh thread always starts with a full observation.
        encode = getattr(self.env, "encode_observation", None)
        if encode is not None:
            snapshot = replace(
                snapshot, sensors=encode(snapshot.sensors, restore=restore)
            )
        text = format_prompt(
            hz=info["hz"],
            limits=info["limits"],
            protocol=info["sensor_protocol"],
            syntax=info.get("move_syntax"),
            conversation=self.history,
            current=snapshot,
            first=first,
            motion=self.motion(),
            error=self.error,
            compact=not restore,
            steer=steer,
            anchor=image_step if anchored else None,
            age_ns=elapsed,
            reuse=reuse,
        )
        self.error = ""
        doc = {
            "seq": seq,
            "version": self.version,
            "view": self.view,
            "step": snapshot.step,
            "image_step": image_step,
            "anchor": anchored,
            "observation": snapshot.sensors,
            "prompt": text,
            "resume_seq": None if restore else self.resumable,
        }
        if age is not None:
            doc["anchor_age"] = age
            if elapsed is not None:
                doc["anchor_elapsed_ns"] = elapsed
        if reuse:
            doc.update(reuse_image_seq=seq - 1, wire_image=None)
        elif not first and not steer:
            self.camera_sent = seq, image_step
        image = self.views.write(doc, history=bool(first), reduce=steer and not reuse)
        sent = now()
        self.jobs[seq] = self.current = Generation(
            seq,
            self.version,
            sent,
            getattr(self.env, "program", Program)(
                info["limits"],
                allow_observed_end=bool(self.history[-1]["started"] and self.done),
            ),
        )
        self.output[seq] = []
        self.event(
            "dispatch",
            seq=seq,
            version=self.version,
            view=self.view,
            started=begin,
            captured=snapshot.captured,
            submitted=sent,
        )
        self.model.submit(seq, text, image, resume_seq=doc["resume_seq"])

    def reject(self, job, why):
        self.cancel("rejected")
        job.invalid = True
        # A provider may mark a turn resumable before the last line or IK fails.
        self.resumable = self.camera_sent = None
        self.error = str(why)[:360]
        self.event("rejected", version=job.version, seq=job.seq, reason=self.error)

    def collect(self):
        for msg in self.model.poll():
            job = self.jobs[msg["id"]]
            kind = msg["event"]
            stale = (
                job is not self.current or job.version != self.version or job.invalid
            )
            self.event("worker", version=job.version, stale=stale, **msg)
            if job.ended or kind not in ("begin", "delta", "finish", "fault"):
                raise RuntimeError("Invalid provider lifecycle")
            if kind == "delta":
                self.output[job.seq].append(msg["text"])
            job.ended = kind in ("finish", "fault")
            if stale or kind == "begin":
                continue
            if kind == "fault" or msg.get("cancelled"):
                raise RuntimeError(msg.get("error", "Unexpected cancellation"))
            if kind == "finish" and msg.get("turn", {}).get("resume"):
                self.resumable = job.seq
            if kind == "delta":
                self.timing.setdefault("first_delta", msg["received"])
            try:
                for line, move in job.program.feed(
                    msg.get("text", ""), final=job.ended
                ):
                    index = len(job.program.lines) - 1
                    self.event(
                        "line",
                        version=job.version,
                        seq=job.seq,
                        index=index,
                        line=line,
                        move=asdict(move) if move else None,
                        received=msg["received"],
                    )
                    if move is not None:
                        self.timing.setdefault("first_line", msg["received"])
                        self.pending.append(
                            Command(job.seq, job.version, index, line, move)
                        )
            except ValueError as exc:
                self.reject(job, exc)
        job = self.current
        if job and not job.ended and now() - job.dispatched > self.opts.timeout * 1e9:
            raise TimeoutError("Inference timed out")

    def inputs(self):
        while not self.incoming.empty():
            text, source, queued, version = self.incoming.get_nowait()
            if text == "/stop":
                raise InterruptedError("Operator stopped the session")
            if version != self.version:
                self.event("rejected_input", reason="obsolete", version=version)
                continue
            self.request(text, source, queued)
        if self.opts.cancel_at == "onset" and self.speech.listening:
            onset = self.speech.speech_onset_ns
            if onset is not None and onset != self.suspended_onset:
                self.suspended_onset = onset
                job = self.current
                if job and not job.ended and not job.invalid:
                    self.event(
                        "voice_activity",
                        seq=job.seq,
                        version=self.version,
                        onset_ns=onset,
                    )
                    self.cancel("voice_activity")
                    job.invalid = True
                    self.error = "Voice activity interrupted generation. Reassess the current observation."
        result = self.speech.poll()
        if result:
            rec = self.speech.records[-1]
            self.request(
                result[0],
                "fixture" if rec["clip"] else "microphone",
                result[1],
                rec["start"],
            )
        if self.speaker and not self.speech.listening:
            sample = Proprioception(*self.state["eef"], self.state["opening_mm"])
            if hasattr(self.env, "second_proprioception"):
                sample = (sample, self.env.second_proprioception())
            clip = self.speaker.next_clip(sample, self.version, self.quiet)
            if clip:
                self.speech.play(clip)
                self.event(
                    "speech",
                    version=self.version + 1,
                    started=self.speech.active["start"],
                )

    def advance(self):
        if self.pending and self.pending[0].version != self.version:
            raise RuntimeError("Obsolete command at the control boundary")
        can_start = self.pending and (self.done or self.owner != self.version)
        if self.opts.mode == "serial" and not self.current.ended:
            can_start = False
        if can_start and not self.speech.listening:
            cmd = self.pending[0]
            interrupted = not self.done
            try:
                self.env.start(cmd.move)
            except ValueError as exc:
                self.reject(self.current, f"{cmd.line} rejected: {exc}")
                return
            self.pending.popleft()
            self.event(
                "start",
                seq=cmd.seq,
                version=cmd.version,
                index=cmd.index,
                line=cmd.line,
                previous=self.owner,
                interrupted=interrupted,
            )
            self.owner = cmd.version
            self.active = cmd
            self.history[-1]["started"].append(cmd.line)
            self.done = False
        hold = self.done
        cmd = self.active
        begin = now()
        if hold:
            self.env.hold()
        else:
            if self.owner == self.version:
                self.timing.setdefault("control", begin)
            self.done = self.env.tick()
        end = now()
        self.due = begin + self.period
        self.state = self.log.capture(
            self.env,
            requested=self.version,
            owner=self.owner,
            hold=hold,
            line=cmd.line if cmd else None,
            seq=cmd.seq if cmd else None,
            index=cmd.index if cmd else None,
            done=self.done,
            begin=begin,
            end=end,
        )
        if self.state["step"] != self.env.step or self.env.step + 1 != self.log.count:
            raise RuntimeError("Discontinuous simulation")
        job = self.current
        self.quiet = (
            self.quiet + 1
            if (hold and job.ended and job.program.stop == "END" and not self.pending)
            else 0
        )

    def encoders(self):
        """Expose tool pose and measured jaw gap, never actor or contact state."""

        def arm(prefix):
            return {
                "xyz_m": self.state[prefix + "eef"],
                "opening_mm": self.state[prefix + "opening_mm"],
            }

        if "eef" not in self.state or "opening_mm" not in self.state:
            return None
        sample = {**arm(""), "quiet_ticks": self.quiet}
        if "right_eef" in self.state:
            sample["right"] = arm("right_")
        return sample

    def live_state(self, status=None):
        active = self.active
        text = "".join(self.output[self.current.seq]) if self.current else ""
        info = self.env.info
        return {
            "scene": self.opts.scene,
            "model": self.opts.model,
            "backend": info["backend"],
            "native": True,
            "continuous": True,
            "voice_language": self.opts.lang,
            "waiting_for_user": bool(self.quiet or not self.version),
            "handoff": self.owner != self.version and not self.done,
            "task": info["task"],
            "choices": [],
            "step": self.env.step,
            "encoders": self.encoders(),
            "version": self.version,
            "owner": self.owner,
            "locked": self.locked,
            "staged": False,
            "message": self.history[-1]["text"] if self.history else "",
            "previous_messages": [r["text"] for r in self.history[-3:-1]],
            "action": active.line if active and not self.done else "",
            "lines": text.splitlines(),
            "output": text,
            "frame": getattr(self.log, "latest", [-1])[0],
            "paused": self.done,
            "voice": True,
            "listening": self.speech.listening,
            "subtitle": self.speech.subtitle,
            "timing": {
                k: round((v - self.timing["received"]) / 1e6)
                for k, v in self.timing.items()
                if k != "received"
            },
            "status": status
            or (
                "ready"
                if not self.version
                else "thinking"
                if not self.current.ended
                else "holding"
                if self.done
                else "moving"
            ),
        }

    def loop(self):
        while True:
            self.inputs()
            self.collect()
            if self.live:
                self.live.update()
            if self.state.get("terminal"):
                raise RuntimeError("Unexpected physical termination")
            if self.env.step >= self.opts.budget:
                raise TimeoutError("Control budget exhausted")
            if not self.version:
                if now() - self.last_activity > self.opts.idle * 1e9:
                    raise TimeoutError("No starting input")
                time.sleep(0.004)
                continue
            job = self.current
            if not self.speech.listening and self.done and not self.pending:
                if job.invalid or job.ended and job.program.stop == "OBSERVE":
                    self.dispatch()
                elif job.ended and self.quiet >= max(
                    6, math.ceil(0.6 * self.env.info["hz"])
                ):
                    if self.speaker:
                        if self.version != len(self.speaker.sounds):
                            raise RuntimeError(
                                "Motion ended without reaching the next speech cue"
                            )
                        return
                    if self.quiet / self.env.info["hz"] > self.opts.idle:
                        return
            delay = (self.due - now()) / 1e9
            if delay > 0:
                time.sleep(min(delay, 0.004))
                continue
            self.advance()

    def run(self):
        with ExitStack() as stack:
            stack.callback(self.views.close)
            self.speech = stack.enter_context(
                Voice(self.log.root, self.opts.lang, session=self)
            )
            t = now()
            self.state = self.log.capture(
                self.env,
                requested=0,
                owner=0,
                hold=False,
                line=None,
                seq=None,
                index=None,
                done=True,
                begin=t,
                end=t,
            )
            self.views.sense(self.env)
            self.event("reset")
            self.last_activity = now()
            if self.opts.command == "live":
                self.live = stack.enter_context(closing(Live(self.opts.port, self)))
            else:
                self.speaker = getattr(self.env, "speaker", Speaker)(
                    self.opts.scene,
                    self.opts.reverse,
                    self.opts.carry,
                    self.opts.brief,
                    self.opts.gentle,
                    **{
                        key: True
                        for key in (
                            "team",
                            "natural",
                            "clear_release",
                            "box",
                            "dojo_brief",
                        )
                        if getattr(self.opts, key, False)
                    },
                )
            try:
                self.loop()
            finally:
                self.locked = True
                self.cancel("session_end")
                if self.live:
                    self.live.finish()
