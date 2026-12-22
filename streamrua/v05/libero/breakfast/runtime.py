"""Single writer, real-time speech, buffered motion and a single decision stream."""

from __future__ import annotations

import math
from contextlib import ExitStack, closing
from dataclasses import replace

from ....bench.recorder import save
from ... import png
from ...evidence import Log
from ...hearing import Listener
from ...ledger import SOUNDS
from ...model import Inference
from ...pipeline import Pipeline
from ...session import now
from ..adapter import Adapter
from ..flow import FlowCamera
from ..forecast import recent
from . import COUNT, TASK
from .cues import Cues, Feedback
from .hear import DuplexASR
from .policy import Program, Relative, as_move, prompt


class Breakfast(Pipeline):
    def __init__(self, *args):
        clips = [SOUNDS / TASK / f"{i}.wav" for i in range(1, COUNT + 1)]
        super().__init__(*args, clips=clips, max_replies=9)
        self.cues = Cues()
        self.frames = {}
        self.origins = {}

    def _prompt(self, picture, **options):
        return prompt(self, picture, **options)

    def _program(self):
        return Program()

    def _snapshot(self, q):
        self.frames[q.seq] = self.camera.tracks.surfaces
        return {"origins": [s.origin for s in self.frames[q.seq]]}

    def _fresh(self, minimum=0):
        frame = self.camera.frame
        return recent(frame, self.env.step, now()) and frame.step >= minimum

    def _previewable(self, cmd):
        return self._admitted(cmd) and not isinstance(cmd.move, Relative)

    def _preview(self, move):
        return self.env.motion.preview(move)

    def _absolute(self, cmd):
        return as_move(cmd.move)

    def _arrived(self):
        self.memory.status = (
            "Most recent command: "
            + as_move(self.last.move)
            + ". "
            + self.env.motion.status
        )
        if not self.env.motion.status.startswith("segment finished"):
            self._reject(self.memory.status)

    def _cue(self, done):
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
        return self.cues.ready(f)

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
            {
                "scene": "libero",
                "mode": "stream",
                "info": env.info,
                "png": png.backend.__name__,
            },
        )
        Breakfast(root, "libero", env, model, mic, log, camera).loop()
