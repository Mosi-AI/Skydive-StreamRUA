"""Opt-in, data-only commands for two simulated Panda arms."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ...actions.base import Move, Program
from ..stimulus import Speaker

SYNTAX = """MOVE L x y z yaw grip ticks
MOVE R x y z yaw grip ticks
MOVE LR xL yL zL yawL gripL xR yR zR yawR gripR ticks"""


@dataclass(frozen=True)
class DualMove:
    left: Move | None
    right: Move | None
    ticks: int

    @classmethod
    def parse(cls, line, limits):
        fields = line.split()
        if len(fields) < 2 or fields[0] != "MOVE":
            raise ValueError("Expected MOVE and an explicit arm selector L, R or LR")
        arm = fields[1]
        if arm not in ("L", "R", "LR") or len(fields) != 3 + 5 * len(arm):
            raise ValueError("Expected five values per selected arm then one duration")

        def parse(offset):
            values = " ".join([*fields[offset : offset + 5], fields[-1]])
            return Move.parse("MOVE " + values, limits)

        left = parse(2) if "L" in arm else None
        right = parse(7 if arm == "LR" else 2) if "R" in arm else None
        result = cls(left, right, int(fields[-1]))
        result.validate(limits)
        return result

    def validate(self, limits):
        if type(self.ticks) is not int or not (self.left or self.right):
            raise ValueError("No valid arm or duration")
        for part in (self.left, self.right):
            if part is not None:
                if not isinstance(part, Move) or part.ticks != self.ticks:
                    raise ValueError("Arm duration differs from the shared duration")
                part.validate(limits)


class DualProgram(Program):
    """Keep the original response text, including the arm selectors, for audit."""

    def feed(self, delta="", *, final=False):
        if not isinstance(delta, str) or len(self.text) + len(delta) > 2048:
            raise ValueError("Invalid model stream")
        self.text += delta
        rows = (self.partial + delta).split("\n")
        self.partial = "" if final else rows.pop()
        for row in rows:
            row = row.strip(" \t\r")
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
                move = DualMove.parse(row, self.limits)
            self.lines.append(row)
            yield row, move
        if final and not self.stop:
            raise ValueError("Model program truncated before OBSERVE or END")


def audit_drives(steps, limits, *, command_type=DualMove):
    """Validate both arm selectors and jaw trajectories, including interrupted lines."""
    if not steps:
        raise ValueError("No controls")
    counts = {"L": 0, "R": 0, "LR": 0}
    command = None
    previous = steps[0]["state"]
    source = None
    for step in steps[1:]:
        state = step["state"]
        key = (step["seq"], step["index"])
        if not step["hold"] and key != source:
            command = command_type.parse(step["line"], limits)
            source = key
            origin = previous
            age = 0
            counts[step["line"].split()[1]] += 1
        if not step["hold"]:
            if command is None or key != source:
                raise ValueError("Missing dual-arm command")
            age += 1
            if age > command.ticks or step["done"] != (age == command.ticks):
                raise ValueError("Changed duration")
            u = age / command.ticks
            fraction = u * u * (3 - 2 * u)
        for side, prefix in (("left", ""), ("right", "right_")):
            move = None if step["hold"] else getattr(command, side)
            drive = state["action"][side]
            if drive["hold"] is not (move is None):
                raise ValueError("Uncommanded arm motion")
            position = drive["q_target"]
            if len(position) != 7 or len(drive["gripper_ramp"]) != 25:
                raise ValueError("Missing dense commands")
            for start, target, speed in zip(
                drive["q_start"], position, drive["qd_target"], strict=True
            ):
                if not math.isclose(speed, (target - start) * 10, abs_tol=1e-10):
                    raise ValueError("Changed joint velocity")
            field = prefix + "drive_percent"
            if move is None:
                last = previous["action"]
                if (
                    position != drive["q_start"]
                    or any(x != drive["gripper_target"] for x in drive["gripper_ramp"])
                    or last
                    and (
                        position != last[side]["q_target"]
                        or drive["gripper_target"] != last[side]["gripper_target"]
                    )
                ):
                    raise ValueError("Changed hold setpoint")
                expected = previous[field]
            else:
                expected = origin[field] + fraction * (move.grip - origin[field])
            if not math.isclose(expected, state[field], rel_tol=0, abs_tol=1e-8):
                raise ValueError("Changed jaw command")
        previous = state
    return counts


class DualSpeaker:
    """Listen to two sets of encoders. No load, object or contact access."""

    def __init__(self, scene, reverse, carry, brief, gentle, *, team=False):
        self.cues = [Speaker(scene, reverse, carry, brief, gentle) for _ in range(2)]
        self.sounds = self.cues[0].sounds + (("dual-next",) if team else ())
        self.sent = 0
        self.carrier = None

    def next_clip(self, poses, version, quiet_ticks):
        if version != self.sent or version >= len(self.sounds):
            return None
        if version < 2:
            clips = [
                cue.next_clip(pose, version, quiet_ticks)
                for cue, pose in zip(self.cues, poses, strict=True)
            ]
            if not any(clips):
                return None
            if version == 1:
                self.carrier = next(i for i, clip in enumerate(clips) if clip)
        elif quiet_ticks < 5 or poses[self.carrier].gap < 62:
            return None
        self.sent += 1
        return self.sounds[version]
