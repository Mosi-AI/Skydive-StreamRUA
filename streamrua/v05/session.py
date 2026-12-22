"""One writer owns physics. Microphone events invalidate work even during a blocking tick."""

from __future__ import annotations

import math
import time
from collections import deque
from contextlib import ExitStack, closing
from dataclasses import asdict

from ..bench.recorder import save
from . import TURNS, png
from .evidence import Camera, Log
from .hearing import Listener
from .model import Inference
from .protocol import Action, Lines, Memory

now = time.monotonic_ns


class Session:
    def __init__(self, root, scene, env, model, mic, log, camera, *, mode="stream"):
        if mode not in ("stream", "serial"):
            raise ValueError("Unknown control mode")
        self.root = root
        self.scene = scene
        self.env = env
        self.model = model
        self.mic = mic
        self.log = log
        self.camera = camera
        self.stream = mode == "stream"
        self.hz = env.info["hz"]
        self.period = round(1e9 / self.hz)
        self.version = self.listening = self.quiet = self.replies = 0
        self.memory = Memory()
        self.max_replies = None
        self.pending = deque()
        self.current = self.last = self.prefill = self.parser = None
        self.driving = False
        self.invalid = False
        self.onset = None
        self.waiting_view = False
        self.due = 0
        self.previous_step = -1
        self.confirmed = None
        self.settle = math.ceil(0.7 * self.hz)

    def event(self, name, *, version=None, **fields):
        self.log.event(
            name,
            step=self.env.step,
            version=self.version if version is None else version,
            **fields,
        )

    def _cancel(self, q, reason):
        if q and not q.cancel.is_set() and not q.ended:
            q.cancel.set()
            self.event("cancel", version=q.version, seq=q.seq, reason=reason)

    def _discard(self, why):
        while self.pending:
            cmd = self.pending.popleft()
            self.event(
                "discard",
                version=cmd.version,
                line=cmd.line,
                index=cmd.index,
                seq=cmd.seq,
                reason=why,
            )

    def _interrupt(self, version, onset):
        self.onset = onset
        self.event("onset", version=version, onset_ns=onset)
        if not self.stream:
            return
        self._brake(version)
        # A completed conversation already carries the scene history. Do not
        # duplicate that prefill while a usable, measured prefix is available.
        self.waiting_view = version > 1 and not (
            self.current and self.current.trusted and not self.invalid
        )

    def _brake(self, version):
        if self.current and getattr(self.mic, "signal_ns", None) is not None:
            self.event(
                "cancel",
                version=self.current.version,
                seq=self.current.seq,
                reason="speech",
                signal_ns=self.mic.signal_ns,
            )
        else:
            self._cancel(self.current, "speech")
        self._discard("speech")
        if self.driving:
            self.env.interrupt()
            self.driving = False
            self.memory.status = (
                f"INTERRUPTED while running {self.last.line}. Its endpoint was NOT reached. "
                "All subsequent lines discarded. Holding last drive, including jaw pressure."
            )
            self.event(
                "interrupt",
                version=version,
                prior=self.last.version,
                seq=self.last.seq,
                line=self.last.line,
                index=self.last.index,
            )
        self.quiet = 0

    def _send(self, kind, lane, previous, version):
        picture = self.camera.sense(self.env)
        first = (
            self.camera.first
            if not previous and self.camera.first.step != picture.step
            else None
        )
        text = self.memory.utterances[-1] if kind == "action" else ""
        prompt = self.memory.prompt(
            instructions=self.env.instructions,
            picture=picture,
            original=first,
            previous=previous,
            warm=kind != "action",
        )
        q = self.model.submit(
            lane=lane,
            previous=previous,
            version=version,
            kind=kind,
            prompt=prompt,
            picture=picture,
            step=self.env.step,
            first=first,
        )
        self.event(
            "dispatch",
            version=version,
            seq=q.seq,
            image_step=picture.step,
            lane=lane,
            draft=kind != "action",
            text=text,
            previous=q.previous,
            reused=q.reuse_image,
            captured_ns=picture.ns,
            sent_ns=q.created,
        )
        # A sensor request can expose a new spectator frame between idle
        # heartbeats. Retain it before the following physics tick replaces it.
        self.log.capture(self.env)
        return q

    def _prefill(self, version):
        # The second worker reads current geometry while the first remains resumable.
        # It never receives a pending transcript, an answer key or a motion channel.
        lane = 1 - self.current.lane if self.current else 0
        self.prefill = self._send("prefill", lane, None, version)

    def _request(self):
        self.replies += 1
        if self.max_replies is not None and self.replies > self.max_replies:
            raise RuntimeError("Observation budget exhausted for the current utterance")
        prior = self.current
        warm = self.prefill
        self.prefill = None
        if warm and warm.trusted and warm.text.strip() == "READY":
            prev, lane = warm, warm.lane
        else:
            self._cancel(warm, "final")
            if prior and prior.trusted and not self.invalid:
                prev, lane = prior, prior.lane
            else:
                prev = None
                lane = 1 - warm.lane if warm else (1 - prior.lane if prior else 0)
        self.parser = Lines(self.env.parse)
        self.current = self._send("action", lane, prev, self.version)
        self.memory.problem = ""
        self.invalid = False
        self.confirmed = None
        self.quiet = 0

    def _play(self):
        from .ledger import SOUNDS

        self.listening = self.version + 1
        self.onset = None
        token = None
        if self.stream and self.current and not self.current.ended:
            token = self.current.cancel
        self.mic.play(
            self.listening, SOUNDS / self.scene / f"{self.listening}.wav", cancel=token
        )

    def inputs(self):
        for packet in self.mic.poll():
            if packet.version != self.listening or packet.version != self.version + 1:
                raise RuntimeError("Out-of-order speech")
            if packet.kind == "speech":
                self.event(
                    "speech",
                    version=packet.version,
                    clip=packet.version,
                    start_ns=packet.ns,
                )
            elif packet.kind == "onset":
                self._interrupt(packet.version, packet.ns)
            elif packet.kind == "partial":
                self.event(
                    "partial",
                    version=packet.version,
                    text=packet.text,
                    ready_ns=packet.ns,
                    samples=packet.samples,
                )
            elif packet.kind == "final":
                if packet.onset != self.onset:
                    raise RuntimeError("Missing speech onset")
                if not self.stream:
                    self._brake(packet.version)
                self.version = packet.version
                self.waiting_view = False
                self.listening = 0
                self.replies = 0
                self.memory.hear(self.version, packet.text)
                self.event(
                    "final", text=packet.text, final_ns=packet.ns, onset_ns=packet.onset
                )
                print("ASR", self.version, self.env.step, packet.text, flush=True)
                self.confirmed = packet
            else:
                raise ValueError("Unknown speech event")

    def reject(self, why):
        self._cancel(self.current, "rejected")
        self._discard("rejected")
        self.invalid = True
        self.memory.problem = str(why)[:520]
        self.event("rejected", seq=self.current.seq, reason=self.memory.problem)
        print("Rejected", self.current.seq, self.memory.problem, flush=True)

    def _active(self, q):
        return q is self.prefill or q is self.current

    def collect(self):
        for msg in self.model.poll():
            q, kind, data = msg.request, msg.event, msg.data
            stale = (
                q.cancel.is_set()
                or not self._active(q)
                or (
                    q is self.current
                    and (
                        self.invalid
                        or q.version != self.version
                        or (self.stream and self.listening and self.onset)
                    )
                )
            )
            self.event(
                "worker",
                version=q.version,
                seq=q.seq,
                received=msg.ns,
                kind=kind,
                stale=bool(stale),
                **data,
            )
            if stale or q.kind != "action" or kind == "begin":
                continue
            if kind == "fault" or data.get("cancelled"):
                raise RuntimeError(data.get("error", "Unexpected model cancellation"))
            try:
                for index, line, move in self.parser.feed(
                    data.get("text", ""), final=kind == "finish"
                ):
                    if move is None:
                        self.event("stop", seq=q.seq, reason=line)
                    else:
                        self.event(
                            "line",
                            seq=q.seq,
                            index=index,
                            line=line,
                            move=asdict(move),
                            received=msg.ns,
                        )
                        self.pending.append(Action(q.version, q.seq, index, line, move))
            except ValueError as err:
                self.reject(err)
        if self.confirmed:
            self._request()

    def _owner(self, cmd):
        return self.current

    def _start(self):
        if self.driving or not self.pending or self.listening:
            return
        if not self.stream and not self.current.ended:
            return
        cmd = self.pending[0]
        owner = self._owner(cmd)
        if cmd.version != self.version or owner.seq != cmd.seq or owner.cancel.is_set():
            raise RuntimeError("Obsolete action at control boundary")
        before = now()
        try:
            self.env.start(cmd.move)
        except ValueError as err:
            self.reject(f"{cmd.line}: {err}")
            return
        self.last = self.pending.popleft()
        self.driving = True
        interrupted = self.memory.status.startswith("INTERRUPTED")
        self.memory.started(cmd)
        self.event(
            "start",
            seq=cmd.seq,
            index=cmd.index,
            line=cmd.line,
            interrupted=interrupted,
            preflight_ns=now() - before,
        )
        print("Drive", self.env.step, cmd.seq, cmd.line, flush=True)

    def _state(self):
        return self.env.state()

    def _record(self, hold, begin, end):
        if self.env.step != self.previous_step + 1:
            raise RuntimeError("Lost control sample")
        self.previous_step = self.env.step
        cmd = self.last
        state = self._state()
        self.log.record(
            state,
            step=self.env.step,
            version=self.version,
            owner=cmd.version if cmd else 0,
            begin=begin,
            end=end,
            seq=cmd.seq if cmd else None,
            index=cmd.index if cmd else None,
            line=cmd.line if cmd else None,
            hold=hold,
            done=not self.driving,
        )
        if state.get("terminal"):
            raise RuntimeError("Unexpected native termination")
        self.log.capture(self.env)

    def _advance(self):
        self._start()
        # Speech may have reached the ASR thread during a model or camera call.
        if self.stream and self.listening and self.mic.onset and not self.onset:
            return
        hold = not self.driving
        begin = now()
        if hold:
            self.env.hold()
        else:
            self.driving = not self.env.tick()
        end = now()
        self.due = begin + self.period
        if not hold and not self.driving:
            self.memory.status = (
                f"Finished driving {self.last.line}. Check actual measured result."
            )
        self._record(hold, begin, end)
        if self.waiting_view:
            self.waiting_view = False
            self._prefill(self.listening)
        settled = (
            self.current
            and self.current.ended
            and not self.invalid
            and self.parser.stop == "END"
            and not self.driving
            and not self.pending
            and not self.listening
        )
        self.quiet = self.quiet + 1 if hold and settled else 0
        if (
            not self.listening
            and 0 < self.version < TURNS[self.scene]
            and self.env.cue(self.version, self.quiet, self.driving)
        ):
            self._play()

    def loop(self):
        start = now()
        self._record(True, start, start)
        self.event("reset")
        if self.stream:
            # A fixed, measured connection and image prefill. No user instruction yet.
            self._prefill(1)
            while not self.prefill.ended and now() - start < 25_000_000_000:
                self.collect()
                time.sleep(0.004)
            self.event("ready", preload_ns=now() - start)
        self._play()
        self.due = now() + self.period
        while True:
            self.inputs()
            self.collect()
            if (
                not self.listening
                and not self.driving
                and not self.pending
                and self.current
                and (
                    self.invalid
                    or (self.current.ended and self.parser.stop == "OBSERVE")
                )
            ):
                self._request()
            if self.quiet >= self.settle:
                if self.version != TURNS[self.scene]:
                    raise RuntimeError(
                        "Program ended before reaching a remaining speech cue"
                    )
                self.event("settled")
                return
            if now() - start > 1_800_000_000_000:
                raise TimeoutError("Episode exceeded 30 wall minutes")
            delay = (self.due - now()) / 1e9
            if delay > 0:
                time.sleep(min(0.003, delay))
                continue
            self._advance()


def run(root, scene, adapter, *, mode, session_type=Session, camera_type=Camera):
    with ExitStack() as stack:
        log = stack.enter_context(closing(Log(root)))
        camera = stack.enter_context(closing(camera_type(root)))
        mic = stack.enter_context(closing(Listener(root)))
        model = stack.enter_context(closing(Inference(root)))
        env = stack.enter_context(closing(adapter.create(root)))
        save(
            root / "meta.json",
            {
                "scene": scene,
                "mode": mode,
                "info": env.info,
                "png": png.backend.__name__,
            },
        )
        session = session_type(root, scene, env, model, mic, log, camera, mode=mode)
        session.max_replies = 16  # Fixed comparison protocol.
        try:
            session.loop()
        finally:
            log.capture(env, final=True)
