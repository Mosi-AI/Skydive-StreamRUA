"""One finite experiment: cues, perturbation, calibration and resource admission."""

from __future__ import annotations

from contextlib import ExitStack, closing
from tempfile import TemporaryDirectory

from ....bench.recorder import hashfile, save
from ...evidence import Log
from ...hearing import Listener
from ...ledger import attempt
from ...model import MODEL, Inference
from ...runtime.config import Limits
from ...runtime.controller import Runtime
from ...runtime.dialogue import Dialogue, ReplyModel, opportunity
from ...runtime.jev import MODEL as JEV_MODEL
from ...runtime.jev import Arbiter, VisualReviewer
from ...runtime.monitor import Luna, Monitor
from ...runtime.parallel import ParallelJaw
from ...runtime.semantic import SemanticWatch
from ...runtime.speech import Speaker, Synth
from ...session import now
from .. import showcase
from ..review import PairedWindow
from . import (
    EFFORT,
    KEY,
    LUNA,
    PATROL_LIMIT,
    PLANNER_LIMIT,
    REPAIR_LIMIT,
    REPLY_LIMIT,
    REVIEW_LIMIT,
)
from .speech import fixtures

EDIT_DELAY_NS = 1_100_000_000
SHIFT_MM = -64


class Table(showcase.Conversation):
    """The disturbance injector alone accesses a free joint. No hint goes to policy."""

    shifted = False
    anchor = None

    def perturb(self, log, version, active):
        if version != 2 or not active or self.shifted:
            return
        sim = self.sim
        tcp = sim.tcp()[:3, 3]
        if self.anchor is None:
            self.anchor = tcp.copy()
        if self.anchor[1] - tcp[1] < 0.018 or tcp[2] < 0.175 or sim.finger_width() < 0.070:
            return
        import mujoco

        joint = sim.model.joint("milk_1_joint0").id
        address = sim.model.jnt_qposadr[joint]
        if sim.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise RuntimeError("Expected a free carton")
        sim.data.qpos[address] += SHIFT_MM / 1000
        mujoco.mj_forward(sim.model, sim.data)
        self.shifted = True
        log.event("perturb", step=self.step, version=version, dx_mm=SHIFT_MM)


def limits(uncapped):
    if uncapped:
        return Limits()
    return Limits(
        planner=PLANNER_LIMIT,
        repairs=REPAIR_LIMIT,
        reviews=REVIEW_LIMIT,
        patrols=PATROL_LIMIT,
        replies=REPLY_LIMIT,
        reserve_reviews=3,
    )


class Handoff(Runtime):
    """Inject the scripted source and the platform's safety profile."""

    window_type = PairedWindow

    def __init__(self, *args, clips, uncapped=False, arbiter=None, **kwargs):
        super().__init__(
            *args,
            hand=ParallelJaw(),
            limits=limits(uncapped),
            arbiter=arbiter,
            persistent=False,
            **kwargs,
        )
        self.clips = tuple(clips)
        self.count = len(self.clips)
        self.next_cue = None

    def _state(self):
        # Only the experiment recording sink needs replay/score fields.
        return self.env.state()

    def _ready(self):
        self._play()

    def _after_control(self, done):
        self._scheduled_input(done)

    def _more_speech(self):
        return self.turn_id < self.count

    def _play(self):
        self.listening = self.turn_id + 1
        self.onset = None
        self.mic.play(self.listening, self.clips[self.turn_id])
        self.last_speech = self.env.step

    def _cue(self, done):
        if self.listening or not self._more_speech():
            return False
        if self.turn_id == 1:
            return self.hand.state.contact == "carrying" and not self.waiting
        return self.next_cue is not None and now() >= self.next_cue

    def _final(self, packet):
        super()._final(packet)
        if self.turn_id == 2:
            self.next_cue = packet.ns + EDIT_DELAY_NS

    def _before_control(self):
        hand = self.hand.state
        self.env.perturb(
            self.log,
            self.version,
            self.driving
            and self.last.version == self.version
            and hand.contact == "free"
            and hand.last_release is not None
            and hand.last_release.item != self.target,
        )

    def _request(self, reason):
        # In the bounded experiment, use the last available observation for
        # adjudication. The outcome, object and motion remain entirely open.
        if (
            reason == "observe"
            and self.max_replies - self.requests == 1
            and self.terminal == "OBSERVE"
            and self.current
            and self.current.ended
            and self.last
            and self.last.version == self.version
            and not (self.waiting or self.listening or self.driving or self.pending or self.invalid)
            and self.mode == "active"
            and self.monitor
        ):
            self.terminal = "VERIFY"
            self.verified_seq = self.last.seq
            self.event(
                "result_pending", seq=self.last.seq, terminal=self.terminal, planner_remaining=1
            )
            return
        super()._request(reason)


def record(
    registry,
    *,
    commit,
    monitor,
    audio,
    luna_fast=False,
    jev="active",
    semantic="active",
    reply="luna",
    reply_gate="jev",
    uncapped=False,
):
    with TemporaryDirectory() as tmp, closing(Synth()) as synth:
        clips = fixtures(tmp, synth)
        settings = {
            "task": KEY,
            "showcase": True,
            "mode": "stream",
            "model": MODEL,
            "commit_policy": commit,
            "monitor": monitor,
            "supervisor": LUNA,
            "effort": EFFORT,
            "service_tier": "priority" if luna_fast else None,
            "jev": jev,
            "jev_model": JEV_MODEL,
            "intent_model": JEV_MODEL,
            "reply_model": LUNA if reply == "luna" else None,
            "reply_gate": reply_gate if reply == "luna" else "off",
            "uncapped": uncapped,
            "reply_limit": 0 if reply != "luna" else None if uncapped else REPLY_LIMIT,
            "supervision_version": 3,
            "release_checks": True,
            "result_authority": "astra",
            "semantic": semantic,
            "final_reserve": 1 if monitor == "active" and not uncapped else 0,
            "audio": audio,
            "tts": synth.files,
            "voices": [hashfile(p) for p in clips],
            "planner_limit": None if uncapped else PLANNER_LIMIT,
            "review_limit": None if uncapped else REVIEW_LIMIT,
            "repair_limit": None if uncapped else REPAIR_LIMIT,
            "shift_mm": SHIFT_MM,
            "edit_delay_ns": EDIT_DELAY_NS,
        }
        with attempt(registry, "libero", settings) as root, ExitStack() as stack:
            log = stack.enter_context(closing(Log(root)))
            speaker = (
                stack.enter_context(closing(Speaker(root, log, synth, audio)))
                if reply == "luna"
                else None
            )
            mic = stack.enter_context(closing(Listener(root)))
            planner = stack.enter_context(closing(Inference(root)))
            arbiter = stack.enter_context(closing(Arbiter(jev)))
            dialogue = (
                stack.enter_context(
                    closing(
                        Dialogue(
                            lambda: ReplyModel(luna_fast, voice_locale=synth.locale),
                            limits=limits(uncapped),
                            gate=opportunity if reply_gate == "jev" else None,
                        )
                    )
                )
                if reply == "luna"
                else None
            )
            if dialogue:
                dialogue.prewarm()
            observer = None
            if monitor != "off":
                observer = stack.enter_context(
                    closing(Monitor(root, Luna(fast=luna_fast), limits=limits(uncapped)))
                )
            watch = None
            if semantic != "off" and (observer or jev != "off"):
                local = (
                    stack.enter_context(closing(Monitor(root, VisualReviewer(), local=True)))
                    if jev != "off"
                    else None
                )
                watch = SemanticWatch(semantic, local)
            env = stack.enter_context(closing(Table(root)))
            view = stack.enter_context(closing(showcase.camera(root)))
            save(
                root / "meta.json",
                {"scene": "libero", "mode": "stream", "info": dict(env.info, task_id=KEY)},
            )
            Handoff(
                root,
                "libero",
                env,
                planner,
                mic,
                log,
                view,
                clips=clips,
                speaker=speaker,
                monitor=observer,
                arbiter=arbiter,
                dialogue=dialogue,
                watch=watch,
                mode=monitor,
                commit=commit,
                uncapped=uncapped,
            ).loop()
    return root
