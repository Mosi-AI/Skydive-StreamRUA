"""Compose a live Runtime with a finite recorded input stream and a one-way trace."""

from __future__ import annotations

import hashlib
import math
from contextlib import ExitStack, closing
from dataclasses import asdict
from functools import partial
from tempfile import TemporaryDirectory

from ...actions.speech import read_pcm
from ...bench.recorder import save
from ..evidence import Log
from ..hearing import Listener
from ..ledger import attempt
from ..model import MODEL, CameraThread, Inference, worker_fields
from ..runtime import jev
from ..runtime.config import LUNA, UNLIMITED
from ..runtime.controller import Runtime
from ..runtime.dialogue import Dialogue, ReplyModel, opportunity
from ..runtime.monitor import Luna, Monitor
from ..runtime.semantic import SemanticWatch
from ..runtime.speech import Speaker, Synth
from ..session import now
from .cases import CASES, PLANNER_EFFORTS, adapter, prepare


class Trial(Runtime):
    """Input events use public feedback only. No command, target or scoring hook."""

    def __init__(self, *args, case, clips, duration, platform, **kwargs):
        if (
            len(clips) != len(CASES[case].turns)
            or not math.isfinite(duration)
            or duration <= 0
        ):
            raise ValueError("Invalid experimental inputs")
        super().__init__(*args, **kwargs)
        self.case = case
        self.cues = CASES[case].turns
        self.clips = clips
        self.duration = duration
        self.deadline = self.transcript = None
        self.inject = getattr(platform, "disturb", None)
        if hasattr(platform, "window_type"):
            self.window_type = platform.window_type(case)
        self._previous = None

    def _state(self):
        # The journal is write-only from the controller's perspective.
        return {**self.env.state(), "physical": asdict(self.hand.state)}

    def _ready(self):
        self.deadline = now() + round(self.duration * 1e9)
        self._play("ready")

    def _play(self, trigger):
        self.listening = self.turn_id + 1
        self._input_ns = now()
        self.onset = None
        self.quiet = 0
        self.event("cue", trigger=trigger, turn_id=self.listening)
        self.mic.play(
            self.listening,
            self.clips[self.turn_id],
            cancel=getattr(self.speaker, "stop", None),
        )
        self.last_speech = self.env.step
        self.persistent = self.listening < len(self.clips)

    def _before_control(self):
        if self.inject:
            active = bool(self.driving and self.last.version == self.version)
            self.inject(
                self.case, self.env, self.log, self.version, active, self.hand.state
            )
        self._previous = self.hand.state

    def _final(self, packet):
        super()._final(packet)
        self.transcript = packet.ns

    def _trigger(self, cue, stamp):
        def due(epoch, delay):
            return epoch is not None and stamp >= epoch + round(delay * 1e9)

        if cue.event == "transcript":
            return due(self.transcript, cue.delay)
        if cue.event == "settled":
            return self._idle
        if cue.event == "voiced":
            voiced = self.speaker.voicing if self.speaker else None
            return bool(
                voiced and voiced[0] == self.turn_id and due(voiced[2], cue.delay)
            )
        hands = self.hand.state.parts()
        if cue.event == "carrying":
            return not self.waiting and any(
                p.contact == "carrying" for p in hands.values()
            )
        old = self._previous.parts()
        moving = any(
            math.dist(p.tcp_mm, old[k].tcp_mm) >= 0.2 for k, p in hands.items()
        )
        if cue.event == "motion":
            return moving and self.last is not None
        if cue.event == "moving_loaded_pair":
            return moving and sum(p.contact == "carrying" for p in hands.values()) >= 2
        raise ValueError("Unknown input trigger")

    def _after_control(self, done):
        if (
            self.listening
            or self.turn_id >= len(self.clips)
            or self.mic.task.is_alive()
        ):
            return
        cue = self.cues[self.turn_id]
        if self._trigger(cue, now()):
            self._play(cue.event)
        elif cue.fallback is not None and now() >= self.transcript + round(
            cue.fallback * 1e9
        ):
            self._play("deadline")
        elif self._idle and cue.event in {"motion", "moving_loaded_pair", "carrying"}:
            self.event("cue_missed", trigger=cue.event, turn_id=self.turn_id + 1)
            raise RuntimeError("Input condition not reached by the end of motion")

    def _check_running(self):
        super()._check_running()
        if self.deadline and now() > self.deadline:
            raise TimeoutError("Study wall time exhausted")
        if (
            self.paused
            and not self.listening
            and self.transcript
            and now() - self.transcript > self.timeouts.speech * 1e9
        ):
            raise TimeoutError("Waiting for additional input")


def _close_planner(planner, env, log):
    """Join workers before sealing. Late receipts can never authorize motion."""
    planner.close()
    for reply in planner.poll():
        log.event("worker", step=env.step, **worker_fields(reply, stale=True))


def record(
    registry,
    case,
    *,
    duration=480,
    limits=UNLIMITED,
    monitor="active",
    fast=True,
    planner_effort="low",
):
    """One attempt per explicit invocation. Never loop over cases or retry on failure."""
    spec, platform = CASES[case], adapter(case)
    if (
        monitor not in ("off", "shadow", "active")
        or planner_effort not in PLANNER_EFFORTS
        or not math.isfinite(duration)
        or duration <= 0
    ):
        raise ValueError("Invalid experiment settings")
    with TemporaryDirectory() as tmp, closing(Synth()) as synth:
        clips = prepare(case, tmp, synth)
        settings = {
            "study_case": case,
            "protocol": 1,
            "inputs": asdict(spec),
            "pcm_sha256": [hashlib.sha256(read_pcm(p)).hexdigest() for p in clips],
            "tts": synth.files,
            "duration": duration,
            "limits": asdict(limits),
            "mode": "stream",
            "commit_policy": "line",
            "model": MODEL,
            "planner_effort": planner_effort,
            "intent_model": jev.MODEL,
            "jev": "active",
            "monitor": monitor,
            "semantic": monitor,
            "supervisor": LUNA if monitor != "off" else None,
            "result_authority": "astra",
            "reply_model": LUNA,
            "voice_locale": synth.locale,
            "reply_gate": "jev",
            "service_tier": "priority" if fast else None,
            "audio": "record",
        }
        with attempt(registry, spec.platform, settings) as root, ExitStack() as stack:

            def own(resource):
                return stack.enter_context(closing(resource))

            env, camera, hand = platform.bind(case, root, spec.seed, stack)
            save(
                root / "meta.json",
                {"scene": spec.platform, "mode": "stream", "info": env.info},
            )
            log = own(Log(root))
            mic = own(Listener(root))
            speaker = own(Speaker(root, log, synth, "record"))
            arbiter = own(jev.Arbiter("active", partial(jev.predict, contextual=True)))
            factory = partial(CameraThread, effort=planner_effort)
            planner = Inference(root, factory=factory)
            stack.callback(_close_planner, planner, env, log)
            dialogue = own(
                Dialogue(
                    lambda: ReplyModel(fast, voice_locale=synth.locale),
                    limits=limits,
                    gate=opportunity,
                    visual_questions=True,
                )
            )
            dialogue.prewarm()
            observer = watch = None
            if monitor != "off":
                observer = own(Monitor(root, Luna(fast=fast), limits=limits))
                local = own(
                    Monitor(root, jev.VisualReviewer(), local=True, limits=limits)
                )
                watch = SemanticWatch(monitor, local)
            Trial(
                root,
                spec.platform,
                env,
                planner,
                mic,
                log,
                camera,
                hand=hand,
                arbiter=arbiter,
                speaker=speaker,
                dialogue=dialogue,
                monitor=observer,
                watch=watch,
                mode=monitor,
                limits=limits,
                case=case,
                clips=clips,
                duration=duration,
                platform=platform,
            ).loop()
    return root
