"""Explicit two-Panda six-axis poses. Missing orientation fields are rejected."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..pose6 import PoseMove, PoseProgram
from .dual_program import audit_drives as audit_selected_drives

SYNTAX = """MOVE6 L x y z roll pitch yaw grip ticks
MOVE6 R x y z roll pitch yaw grip ticks
MOVE6 LR xL yL zL rollL pitchL yawL gripL xR yR zR rollR pitchR yawR gripR ticks"""


@dataclass(frozen=True)
class DualPoseMove:
    left: PoseMove | None
    right: PoseMove | None
    ticks: int

    @classmethod
    def parse(cls, line, limits):
        if not isinstance(line, str) or "\n" in line or "\r" in line:
            raise ValueError("Expected a single two-arm pose line")
        words = re.split(r"[ \t]+", line.strip(" \t"))
        if len(words) < 2 or words[0] != "MOVE6" or words[1] not in ("L", "R", "LR"):
            raise ValueError("Expected MOVE6 and an explicit selector L, R or LR")
        selector = words[1]
        if len(words) != 3 + 7 * len(selector):
            raise ValueError("Expected seven values per selected arm and one duration")
        arms = {}
        for index, side in enumerate(selector):
            offset = 2 + 7 * index
            fields = ["MOVE6", *words[offset : offset + 7], words[-1]]
            arms[side] = PoseMove.parse(" ".join(fields), limits)
        move = cls(arms.get("L"), arms.get("R"), int(words[-1]))
        move.validate(limits)
        return move

    def validate(self, limits):
        if type(self.ticks) is not int or not (self.left or self.right):
            raise ValueError("No selected arm or duration")
        for move in (self.left, self.right):
            if move is not None:
                if not isinstance(move, PoseMove) or move.ticks != self.ticks:
                    raise ValueError("Invalid pose or shared duration")
                move.validate(limits)


class DualPoseProgram(PoseProgram):
    move_type = DualPoseMove


def audit_drives(steps, limits):
    return audit_selected_drives(steps, limits, command_type=DualPoseMove)
