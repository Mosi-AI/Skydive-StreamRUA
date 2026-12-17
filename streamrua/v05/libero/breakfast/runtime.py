"""Single writer, real-time speech, buffered motion and a single decision stream."""

from __future__ import annotations

import time
import math
from statistics import median
from contextlib import ExitStack, closing
from dataclasses import asdict, replace

from ....bench.recorder import save
from ... import png
from ...evidence import Log
from ...hearing import Listener
from ...ledger import SOUNDS
from ...model import Inference
from ...protocol import Action
from ...session import Session, now
from ..adapter import Adapter
from ..flow import FlowCamera
from ..forecast import recent
from . import COUNT, TASK
from .cues import Cues, Feedback
from .hear import DuplexASR
from .policy import Program, Relative, prompt, as_move


class Breakfast(Session):
    def __init__(self, *args):
        super().__init__(*args)
        self.cues = Cues()
        self.waiting = self.paused = False
        self.terminal = self.hint = None
        self.frames = {}
        self.origins = {}
        self.after = self.last_speech = 0
        self.verified_seq = None
        self.first_moves_s = []
        self.drain_seq = None

    def planning_window(self):
        # A voice can start anywhere in a segment. Include spoken duration
        # as well as time to the first executable line, not just the first token.
        if not self.first_moves_s:
            return 6.5
        return max(5.5, median(self.first_moves_s[-4:]) + 2.4)

    def runway(self):
        """Lower bound from the active samples and known absolute endpoints."""
        control = self.env.motion
        count = max(0, len(control.path) - 1 - control.index) if self.driving else 0
        seconds = count / self.hz
        p = self.last.move if self.driving else None
        for cmd in self.pending:
            m = cmd.move
            if not p or isinstance(m, Relative):
                break
            seconds += math.dist((p.x, p.y, p.z), (m.x, m.y, m.z)) / m.speed
            p = m
        return seconds

    def _play(self):
        self.listening = self.version + 1
        self.onset = None
        self.mic.play(self.listening, SOUNDS / TASK / f"{self.listening}.wav")
        self.last_speech = self.env.step

    def _interrupt(self, version, onset):
        # The microphone is not a semantic decision. Interlock new pressure
        # changes until the visual policy has decided. Leave transit running.
        self.onset = onset
        self.waiting = True
        self.event("onset", version=version, onset_ns=onset)
        self.quiet = 0

    def _request(self, reason):
        if reason == "speech":
            self.waiting = True
        if reason == "observe" and self.last:
            self.verified_seq = self.last.seq
        if self.current and not self.current.ended:
            self._cancel(self.current, "new speech")
            # Completed lines remain available. Unseen suffixes cannot count
            # as a finished program if the user confirms the ongoing plan.
            self.terminal = "OBSERVE"
        self.replies += 1
        if self.replies > 9:
            raise RuntimeError("Repeated unsuccessful decisions")
        prev = (
            self.current
            if self.current and self.current.trusted and not self.invalid
            else None
        )
        lane = prev.lane if prev else (1 - self.current.lane if self.current else 0)
        image = self.camera.sense(self.env)
        query = prompt(self, image, reason=reason, restored=prev is None)
        original = self.camera.first if not prev and image.step else None
        q = self.current = self.model.submit(
            lane=lane,
            previous=prev,
            version=self.version,
            kind=reason,
            prompt=query,
            picture=image,
            step=self.env.step,
            first=original,
        )
        self.frames[q.seq] = self.camera.tracks.surfaces
        self.parser = Program()
        self.invalid = False
        self.confirmed = None
        self.memory.problem = ""
        self.event(
            "dispatch",
            seq=q.seq,
            image_step=image.step,
            lane=lane,
            kind=reason,
            previous=q.previous,
            reused=q.reuse_image,
            captured_ns=image.ns,
            sent_ns=q.created,
            origins=[s.origin for s in self.frames[q.seq]],
        )

    def _stop(self, why):
        self._discard(why)
        if self.driving:
            self.env.interrupt()
            self.driving = False
            self.event(
                "interrupt",
                prior=self.last.version,
                seq=self.last.seq,
                index=self.last.index,
                line=self.last.line,
                reason=why,
            )
        self.hint = None
        self.memory.status = "Motion interrupted. Holding measured pose and drive."
        self.after = self.env.step

    def _reject(self, err):
        self._stop("invalid")
        self.reject(str(err))
        self.terminal = "OBSERVE"
        self.parser = None

    def _line(self, index, line, move, received):
        q = self.current
        mode = self.parser.mode
        if index == -1:
            self.event("decision", seq=q.seq, mode=mode, received=received)
            print("Decision", self.version, self.env.step, mode, flush=True)
            if mode == "HOLD":
                self._stop("model hold")
                self.paused = True
                self.terminal = "HOLD"
                self.memory.status = (
                    "Paused by policy. Jaw drive retained. Previous queue revoked."
                )
            elif mode == "OBSERVE":
                self.terminal = "OBSERVE"
            elif mode == "KEEP" and (
                q.kind == "observe" or self.terminal not in ("HOLD", "NEXT", "OBSERVE")
            ):
                self.terminal = "END"
            if mode in ("KEEP", "HOLD", "APPEND"):
                self.waiting = False
                if mode == "APPEND":
                    self.paused = False
            return
        if move is None:
            self.terminal = line
            self.event("stop", seq=q.seq, reason=line)
            return
        if index == 0:
            self.first_moves_s.append((received - q.created) / 1e9)
            if mode == "REPLACE":
                self._stop("policy replacement")
            self.waiting = self.paused = False
            self.terminal = None
        self.event(
            "line",
            seq=q.seq,
            index=index,
            line=line,
            move=asdict(move),
            received=received,
        )
        self.pending.append(Action(q.version, q.seq, index, line, move))

    def collect(self):
        for msg in self.model.poll():
            q = msg.request
            stale = q is not self.current or q.cancel.is_set() or self.invalid
            self.event(
                "worker",
                version=q.version,
                seq=q.seq,
                received=msg.ns,
                kind=msg.event,
                stale=stale,
                **msg.data,
            )
            if stale or msg.event == "begin":
                continue
            if msg.event == "fault" or msg.data.get("cancelled"):
                if q.kind == "prefill":
                    raise RuntimeError(msg.data.get("error", "Prefill failed"))
                self._reject(msg.data.get("error", "unexpected cancellation"))
                continue
            if q.kind == "prefill":
                continue
            try:
                for row in self.parser.feed(
                    msg.data.get("text", ""), final=msg.event == "finish"
                ):
                    self._line(*row, msg.ns)
            except ValueError as err:
                self._reject(err)
        if self.confirmed:
            # A complete terminal can precede its transport receipt by a few
            # milliseconds. Preserve the prefix in this one case. Never wait
            # for more content, and keep servicing the arm and the microphone.
            q = self.current
            tail = q.text.strip().splitlines() if q else []
            if (
                q
                and not q.ended
                and not q.cancel.is_set()
                and tail
                and tail[-1].strip() in ("OBSERVE", "NEXT", "END", "KEEP", "HOLD")
                and now() - self.confirmed.ns < 220_000_000
            ):
                if self.drain_seq != q.seq:
                    self.drain_seq = q.seq
                    self.event("terminal_pending", seq=q.seq)
                return
            self._request("speech")
        if not self.version or self.listening or self.paused:
            return
        done = self.current.ended or self.invalid
        if not done or not recent(self.camera.frame, self.env.step, now()):
            return
        if self.terminal == "NEXT":
            if self.pending and not self.driving:
                return
            remaining = self.runway()
            if remaining > self.planning_window():
                return
            self.event(
                "lookahead",
                seq=self.current.seq,
                remaining_s=remaining,
                lead_s=self.planning_window(),
            )
            self.terminal = "OBSERVE"
            self._request("next")
        elif (
            self.terminal == "OBSERVE"
            and not self.pending
            and not self.driving
            and self.camera.frame.step >= self.after
        ):
            self._request("observe")

    def _resolve(self, cmd):
        m = cmd.move
        if not isinstance(m, Relative):
            return cmd
        key = (cmd.seq, m.surface)
        if key not in self.origins:
            candidates = self.frames[cmd.seq]
            if not 1 <= m.surface <= len(candidates):
                raise ValueError("No such numbered surface in your image")
            origin = candidates[m.surface - 1].origin
            if not recent(self.camera.frame, self.env.step, now()):
                raise ValueError("Latest exposure too old to bind LOCAL")
            hits = [s for s in self.camera.tracks.surfaces if s.origin == origin]
            if len(hits) != 1:
                raise ValueError(
                    "Requested surface lost or occluded. Choose new commands from current RGB-D."
                )
            p = hits[0]
            self.origins[key] = (p.x, p.y)
            self.event(
                "bind",
                seq=cmd.seq,
                index=cmd.index,
                surface=m.surface,
                origin=origin,
                step_seen=self.camera.frame.step,
                xy=self.origins[key],
            )
        return replace(cmd, move=m.resolve(self.origins[key]))

    def _admitted(self, cmd):
        if self.paused:
            return False
        if not (self.waiting or self.listening):
            return True
        if cmd.line.startswith("GUARD "):
            return False
        grip = cmd.move.args[-1] if isinstance(cmd.move, Relative) else cmd.move.grip
        return abs(self.drive() - grip) < 1e-5

    def drive(self):
        return float(50 * (1 - self.env.motion.robot.level()))

    def _start(self):
        if not self.driving and self.pending and self._admitted(self.pending[0]):
            before = now()
            try:
                cmd = self._resolve(self.pending[0])
                self.env.start(cmd.move)
            except ValueError as err:
                self._reject(err)
                return
            self.pending.popleft()
            self.driving = True
            self.last = cmd
            self.hint = None
            self.memory.started(cmd)
            self.event(
                "start",
                version=cmd.version,
                seq=cmd.seq,
                index=cmd.index,
                line=cmd.line,
                absolute=as_move(cmd.move),
                pose=asdict(cmd.move),
                preflight_ns=now() - before,
            )
            print("Drive", self.env.step, cmd.seq, cmd.line, flush=True)
        if self.driving:
            following = self.pending[0] if self.pending else None
            if following and (
                not self._admitted(following) or isinstance(following.move, Relative)
            ):
                following = None
            if following != self.hint:
                self.hint = following
                joined = self.env.motion.preview(following.move if following else None)
                self.event(
                    "blend",
                    seq=self.last.seq,
                    index=self.last.index,
                    successor_seq=following.seq if following else None,
                    successor=following.index if following else None,
                    accepted=joined,
                )

    def _advance(self):
        self._start()
        hold = not self.driving
        begin = now()
        if hold:
            self.env.hold()
        else:
            self.driving = not self.env.tick()
        end = now()
        self.due = begin + self.period
        if not hold and not self.driving:
            self.after = self.env.step
            self.memory.status = (
                "Most recent command: "
                + as_move(self.last.move)
                + ". "
                + self.env.motion.status
            )
            if not self.env.motion.status.startswith("segment finished"):
                self._reject(self.memory.status)
        self._record(hold, begin, end)
        self.camera.pump(self.env)
        done = bool(
            self.current.ended
            and self.terminal == "END"
            and not self.pending
            and not self.driving
            and not self.waiting
            and not self.listening
            and not self.invalid
        )
        self.quiet = self.quiet + 1 if done else 0
        f = Feedback(
            self.env.step,
            self.version,
            self.last.version if self.last else 0,
            tuple(self.env.sim.tcp()[:3, 3] * 1000),
            self.env.sim.finger_width() * 1000,
            self.drive(),
            self.driving,
            self.paused,
            done,
        )
        ready = self.cues.ready(f)
        if (
            0 < self.version < COUNT
            and not self.listening
            and not self.mic.task.is_alive()
            and ready
        ):
            self._play()
        elif (
            self.quiet >= 4
            and self.last
            and self.verified_seq != self.last.seq
            and self.camera.frame.step >= self.after
        ):
            self.quiet = 0
            self._request("observe")
        if self.env.step - self.last_speech > 2400:
            raise TimeoutError("No progress to the next speech cue in 120 s")
        if self.version < COUNT and self.quiet > 30:
            raise RuntimeError(
                "Program ended before reaching the next physical speech cue"
            )

    def loop(self):
        start = now()
        self._record(True, start, start)
        self.event("reset")
        self.camera.pump(self.env)
        self._request("prefill")
        while not self.current.ended:
            self.collect()
            time.sleep(0.003)
        self.event("ready", preload_ns=now() - start)
        self._play()
        self.due = now() + self.period
        while True:
            self.inputs()
            self.collect()
            if self.quiet >= self.settle and self.version == COUNT:
                self.event("settled")
                return
            delay = (self.due - now()) / 1e9
            if delay > 0:
                time.sleep(min(delay, 0.003))
            else:
                self._advance()


def record(root):
    with ExitStack() as stack:
        log = stack.enter_context(closing(Log(root)))
        camera = stack.enter_context(closing(FlowCamera(root)))
        mic = stack.enter_context(closing(Listener(root, factory=DuplexASR)))
        model = stack.enter_context(closing(Inference(root)))
        env = stack.enter_context(
            closing(Adapter(root, continuous=True, breakfast=True))
        )
        save(
            root / "meta.json",
            dict(
                scene="libero", mode="stream", info=env.info, png=png.backend.__name__
            ),
        )
        Breakfast(root, "libero", env, model, mic, log, camera).loop()
