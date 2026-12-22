"""Optional full-pose commands for the numeric simulation adapters.

No inverse kinematics, object identity or environment state is available here.
The adapter checks reachability separately before accepting a command.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ..actions.base import Program

SYNTAX = "MOVE6 x y z roll pitch yaw grip ticks"
ORIENTATION = (
    "Roll, pitch, yaw are absolute angles in degrees, each in [-180,180]. "
    "R = Rz(yaw) Ry(pitch) Rx(roll) R_down(0) in right-handed world axes. "
    "R_down(0) points the tool down with the closing axis along +X. "
    "Positive yaw turns +X toward +Y. All three angles are required."
)

_NUMBER = re.compile(r"[+-]?(?:[0-9]{1,5}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})")
_TICKS = re.compile(r"[0-9]{1,3}")


@dataclass(frozen=True)
class PoseMove:
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    grip: float
    ticks: int

    @classmethod
    def parse(cls, line, limits):
        if not isinstance(line, str) or "\n" in line or "\r" in line:
            raise ValueError("Expected a single pose line")
        words = re.split(r"[ \t]+", line.strip(" \t"))
        if len(words) != 9 or words[0] != "MOVE6":
            raise ValueError(f"Expected {SYNTAX}")
        if not _TICKS.fullmatch(words[-1]) or not all(
            _NUMBER.fullmatch(w) for w in words[1:-1]
        ):
            raise ValueError("Malformed pose or duration")
        move = cls(*map(float, words[1:-1]), int(words[-1]))
        move.validate(limits)
        return move

    def validate(self, limits):
        if type(self.ticks) is not int or not 1 <= self.ticks <= 120:
            raise ValueError("Expected 1..120 integer ticks")
        if not isinstance(limits, (list, tuple)) or len(limits) != 3:
            raise ValueError("Expected XYZ limits")
        for key, bounds in zip(
            ("x", "y", "z", "roll", "pitch", "yaw", "grip"),
            (*limits, (-180, 180), (-180, 180), (-180, 180), (0, 100)),
            strict=True,
        ):
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError("Invalid pose limits")
            value = getattr(self, key)
            lo, hi = bounds
            if (
                not all(
                    type(n) in (int, float) and math.isfinite(n)
                    for n in (lo, hi, value)
                )
                or not lo <= value <= hi
            ):
                raise ValueError(f"{key} outside [{lo}, {hi}]")


class PoseProgram(Program):
    """An incomplete line cannot update any subset of the goal pose."""

    move_type = PoseMove

    def feed(self, delta="", *, final=False):
        if not isinstance(delta, str) or len(self.text) + len(delta) > 2048:
            raise ValueError("Invalid model stream")
        self.text += delta
        rows = (self.partial + delta).split("\n")
        self.partial = "" if final else rows.pop()
        for raw in rows:
            row = raw.strip(" \t\r")
            if not row:
                continue
            if self.stop:
                raise ValueError("Commands after termination")
            if row in ("END", "OBSERVE"):
                if row == "END" and not self.lines and not self.allow_observed_end:
                    raise ValueError("No numeric action")
                self.stop = row
                move = None
            else:
                if len(self.lines) >= 24:
                    raise ValueError("Too many moves")
                move = self.move_type.parse(row, self.limits)
            self.lines.append(row)
            yield row, move
        if final and not self.stop:
            raise ValueError("Model program truncated before OBSERVE or END")


def types_for(config, info):
    """Bind recorded configuration, simulator and parser before any motion."""
    if config.get("pose6d") is not True or config.get("scene") not in (
        "robotwin",
        "dojo",
    ):
        raise ValueError("Expected a numeric full-pose recording")
    syntax, move, program = SYNTAX, PoseMove, PoseProgram
    if config.get("dual_arm"):
        if config["scene"] != "robotwin":
            raise ValueError("Two arms require RoboTwin")
        from .robotwin import dual_pose

        syntax, move, program = (
            dual_pose.SYNTAX,
            dual_pose.DualPoseMove,
            dual_pose.DualPoseProgram,
        )
    if info.get("move_syntax") != syntax:
        raise ValueError("Simulator and selected pose protocol disagree")
    return move, program
