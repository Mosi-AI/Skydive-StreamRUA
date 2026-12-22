"""One literal X5 motion per command. No scene or object input."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...actions.base import Move
from .isaac_motion import _LIMITS, _drive, _segment
from .kinematics import OPEN

HZ = 25
SYNTAX = "MOVE x y z yaw grip ticks"
PROMPT = (
    "Right X5, one absolute line per motion: " + SYNTAX + ". "
    "Table XYZ in mm, Z up, yaw is the closing axis in degrees from +X toward +Y. "
    "Opening in percent (0 to 100), duration in ticks (1 to 120) at 25 Hz. "
    "Joint increments are limited to 0.30 rad per tick. "
    "Choose each motion from the current observations."
)


def command(line):
    if isinstance(line, str):
        return Move.parse(line, _LIMITS)
    if not isinstance(line, Move):
        raise TypeError("Expected a numeric X5 command")
    line.validate(_LIMITS)
    return line


@dataclass
class Motion:
    """Convert native normalized drives to MuJoCo slide lengths in metres."""

    line: str
    targets: np.ndarray
    age: int = 0

    @classmethod
    def plan(cls, line, link, measured, opening):
        move = command(line)
        if not 0 <= opening <= OPEN:
            raise ValueError("Invalid X5 slide drive")
        q, drives = _segment(move, link, measured, _drive(opening / OPEN * 100), 0)
        widths = (drives - _drive(0)) * OPEN / (_drive(100) - _drive(0))
        widths = np.clip(widths, 0, OPEN)
        text = (
            line
            if isinstance(line, str)
            else "MOVE " + " ".join(map(str, vars(move).values()))
        )
        return cls(text, np.column_stack((q, widths, widths)))

    @property
    def done(self):
        return self.age >= len(self.targets)

    def advance(self):
        if self.done:
            raise RuntimeError("Action finished, use hold() or start()")
        self.age += 1
        return self.targets[self.age - 1]
