"""One physics owner, appendable model streams and measured lookahead.

Only the policy can authorize motion. Microphone onset locks sensitive queued
lines. A replacement takes effect on the first complete, parsed new action.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict
from statistics import median

from .model import worker_fields
from .protocol import Action, Program
from .session import Session, now
from .steering import prompt


class Pipeline(Session):
    def __init__(self, *args, clips=(), max_replies=None):
        super().__init__(*args)
        self.max_replies = max_replies
        self.clips = tuple(clips)
        self.count = len(self.clips)
        self.periods = deque(maxlen=24)
        self.last_tick = None
        self.waiting = self.paused = False
        self.terminal = self.hint = None
        self.after = self.last_speech = 0
        self.verified_seq = None
        self.first_moves_s = []
        self.drain_seq = None

    def scale(self):
        """Wall seconds per simulated second, measured at the physics owner."""
        return max(1.0, median(self.periods) / self.period) if self.periods else 1.0

    def runway(self):
        if not self.driving:
            return 0.0
        total = self.env.remaining()
        prior = self.last.move
        for cmd in self.pending:
            total += self.env.duration(prior, cmd.move)
            prior = cmd.move
        return total * self.scale()

    def _prompt(self, picture, **options):
        return prompt(self, picture, **options)

    def _program(self):
        return Program(lambda line: self.env.parse(line.removeprefix("GUARD ")))

    def _snapshot(self, q):
        return {}

    def _fresh(self, minimum=0):
        tick = self.camera.latest_step
        return tick >= minimum and self.env.step - tick <= max(2, int(self.hz * 0.5))

    def _admitted(self, cmd):
        if self.paused:
            return False
        if self.waiting or self.listening:
            return not cmd.line.startswith("GUARD ") and self.env.compatible(cmd.move)
        return True

    def _previewable(self, cmd):
        return self._admitted(cmd)

    def _preview(self, move):
        return self.env.preview(move)

    def _resolve(self, cmd):
        return cmd

    def _absolute(self, cmd):
        return cmd.line.removeprefix("GUARD ")

    def _arrived(self):
        self.memory.status = self.env.status()
        if getattr(self.env, "failed", lambda: False)():
            self._reject(self.memory.status)

    def _cue(self, done):
        if self.listening or not 0 < self.version < self.count:
            return False
        active = self.driving and self.last.version == self.version
        return not self.waiting and self.env.cue(self.version, self.quiet, active)

    def planning_window(self):
        # A voice can start anywhere in a segment. Include spoken duration
        # as well as time to the first executable line, not just the first token.
        if not self.first_moves_s:
            return 6.5
        return max(5.5, median(self.first_moves_s[-4:]) + 2.4)

    def _play(self):
        self.listening = self.version + 1
        self.onset = None
        self.mic.play(self.listening, self.clips[self.listening - 1])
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
        if self.max_replies is not None and self.replies > self.max_replies:
            raise RuntimeError("Repeated unsuccessful decisions")
        prev = (
            self.current
            if self.current and self.current.trusted and not self.invalid
            else None
        )
        lane = prev.lane if prev else (1 - self.current.lane if self.current else 0)
        image = self.camera.sense(self.env)
        query = self._prompt(image, reason=reason, restored=prev is None)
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
        self.parser = self._program()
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
            **self._snapshot(q),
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
        self.memory.status = (
            "Motion interrupted. Holding the last control target and drive."
        )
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
            self.event(
                "decision", seq=q.seq, version=q.version, mode=mode, received=received
            )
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
                self.paused = False
                self.after = self.env.step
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
            self.event("stop", seq=q.seq, version=q.version, reason=line)
            return
        if index == 0:
            self.first_moves_s.append((received - q.created) / 1e9)
            del self.first_moves_s[:-24]
            if mode == "REPLACE":
                self._stop("policy replacement")
            self.waiting = self.paused = False
            self.terminal = None
        self.event(
            "line",
            version=q.version,
            seq=q.seq,
            index=index,
            line=line,
            move=asdict(move),
            received=received,
        )
        self.pending.append(Action(q.version, q.seq, index, line, move))

    def _consume(self, text, final, received):
        for row in self.parser.feed(text, final=final):
            self._line(*row, received)

    def collect(self):
        for msg in self.model.poll():
            q = msg.request
            stale = q is not self.current or q.cancel.is_set() or self.invalid
            if not stale and q.version < self.version:
                # Final ASR can arrive while the owner is in an expensive tick.
                # Never let unconsumed lines clear a newer speech interlock.
                stale = True
                self.terminal = "OBSERVE"
                q.resume = False
                self._cancel(q, "new speech")
            self.event("worker", **worker_fields(msg, stale=stale))
            if stale or msg.event == "begin":
                continue
            if msg.event == "fault" or msg.data.get("cancelled"):
                if q.kind == "prefill":
                    raise RuntimeError(msg.data.get("error", "Prefill failed"))
                self._reject(msg.data.get("error", "unexpected cancellation"))
                continue
            if q.kind == "prefill":
                if msg.event == "finish" and q.text.strip() != "READY":
                    raise RuntimeError("Unexpected prefill response")
                continue
            try:
                self._consume(msg.data.get("text", ""), msg.event == "finish", msg.ns)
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
        if not done or not self._fresh():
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
            and (self.waiting or (not self.pending and not self.driving))
            and self._fresh(self.after)
        ):
            self._request("observe")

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
                absolute=self._absolute(cmd),
                pose=asdict(cmd.move),
                preflight_ns=now() - before,
            )
            print("Drive", self.env.step, cmd.seq, cmd.line, flush=True)
        if self.driving:
            following = self.pending[0] if self.pending else None
            if following and not self._previewable(following):
                following = None
            if following != self.hint:
                self.hint = following
                joined = self._preview(following.move if following else None)
                self.event(
                    "blend",
                    seq=self.last.seq,
                    index=self.last.index,
                    successor_seq=following.seq if following else None,
                    successor=following.index if following else None,
                    accepted=joined,
                )

    def _more_speech(self):
        return self.version < self.count

    def _advance(self):
        self._start()
        hold = not self.driving
        begin = now()
        if self.last_tick:
            self.periods.append(begin - self.last_tick)
        self.last_tick = begin
        if hold:
            self.env.hold()
        else:
            self.driving = not self.env.tick()
        end = now()
        self.due = begin + self.period
        if not hold and not self.driving:
            self.after = self.env.step
            self._arrived()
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
        self._after_control(done)

    def _scheduled_input(self, done):
        """Advance finite recordings only in scripted experiments."""
        if (
            self.version
            and self._more_speech()
            and not self.listening
            and self._cue(done)
            and not self.mic.task.is_alive()
        ):
            self._play()
            return True
        if self.env.step - self.last_speech > 120 * self.hz:
            raise TimeoutError("No progress to the next speech cue in 120 s")
        if self._more_speech() and self.quiet > 2 * self.hz:
            raise RuntimeError(
                "Program ended before reaching the next physical speech cue"
            )
        return False

    def _after_control(self, done):
        if (
            not self._scheduled_input(done)
            and self.quiet >= 4
            and self.last
            and self.verified_seq != self.last.seq
            and self._fresh(self.after)
        ):
            self.quiet = 0
            self._request("observe")

    def _check_running(self):
        """Optional owner-thread cancellation and timeout checks."""

    def _ready(self):
        self._play()

    def _settled(self):
        return self.quiet >= self.settle and not self._more_speech()

    def loop(self):
        start = now()
        self._record(True, start, start)
        self.event("reset")
        self.camera.pump(self.env)
        self._request("prefill")
        while not self.current.ended:
            self._check_running()
            self.collect()
            time.sleep(0.003)
        self.event("ready", preload_ns=now() - start)
        self._ready()
        self.due = now() + self.period
        while True:
            self._check_running()
            self.inputs()
            self.collect()
            if self._settled():
                self.log.capture(self.env, final=True)
                self.event("settled")
                return
            delay = (self.due - now()) / 1e9
            if delay > 0:
                time.sleep(min(delay, 0.003))
            else:
                self._advance()
