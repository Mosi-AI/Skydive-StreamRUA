"""A minimal interpreter for model-selected image locations and heights.

There are no object names, pick macros or fallbacks to simulator poses. A
loaded vertical descent is force-limited using the wrist force sensor. No
force reading can cause a finger transition on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from copy import copy
import re
import numpy as np

from ..physics import servo_action
from ..motion import limited, Join


class Refused(ValueError):
    """Plan cannot run from the observed arm state."""


@dataclass(frozen=True)
class Call:
    text: str
    op: str
    loc: str | None = None
    height: int | None = None


def parse(line, book):
    line = line.strip()
    if line in ("CLOSE", "OPEN", "END"):
        return Call(line, line)
    match = re.fullmatch(r"MOVE +([A-Z]) +([0-9]{2,3})", line)
    if not match:
        raise Refused("Expected MOVE, CLOSE, OPEN or END")
    loc, z = match.groups()
    if loc not in book or not 85 <= int(z) <= 325:
        raise Refused("Unknown patch or height outside workspace")
    return Call(line, "MOVE", loc, int(z))


def target(book, call):
    """The only path from a depth measurement to actuator coordinates."""
    x, y = book[call.loc]["center"][:2]
    point = np.array([x, y, call.height], float) * 0.001
    if not np.isfinite(point).all() or np.max(np.abs(point[:2])) > 0.35:
        raise Refused("Point outside arm workspace")
    return point


def gap(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


class Drive:
    def __init__(self, book):
        self.book = book
        self.owner = 0
        self.call = None
        self.index = -1
        self.grip = -1
        self.load = None
        self.prev = None
        self.join = None
        self.goal = None
        self.supported = False
        self.age = self.stable = 0

    def hand(self):
        # "load" refers to the last visual address at which a closing motion
        # left a gap in the gripper. It is a fallible estimate, never a body ID.
        return self.load

    def handover(self, version, line, row):
        if version <= self.owner:
            raise Refused("Stale command")
        if self.call and self.call.op != "MOVE":
            raise Refused("Gripper transition still in progress")
        draft = copy(self)
        draft.prev = None
        draft.index = -1
        draft.call = None
        draft.join = None
        draft.accept(line, row)
        if draft.call is None or draft.call.op != "MOVE":
            raise Refused("First call must be MOVE")
        if self.call and self.call == draft.call:
            draft.join = self.join
            draft.age, draft.stable = self.age, self.stable
        elif self.call:
            draft.join = Join(row, draft.goal, 0.032)
        draft.owner = version
        self.__dict__.update(vars(draft))
        return self.join.meta if self.join else None

    def accept(self, line, row):
        if self.call:
            raise Refused("An action is still being tracked")
        cmd = parse(line, self.book)
        if self.index >= 31:
            raise Refused("Motion exceeds call limit")
        if cmd.op == "END":
            if self.grip > 0 or row["eef"][2] < 0.2 or self.prev is None:
                raise Refused("Expected an empty hand above the table")
            self.index += 1
            return
        if cmd.op == "MOVE":
            p = target(self.book, cmd)
            if min(row["eef"][2], p[2]) < 0.20 and gap(row["eef"][:2], p[:2]) > 0.015:
                raise Refused("Insufficient clearance for a lateral move")
            self.goal = p
            self.supported = False
        else:
            if (
                self.prev is None
                or self.prev.op != "MOVE"
                or gap(self.goal, row["eef"]) > 0.008
            ):
                raise Refused("Gripper requires a reached waypoint")
            if cmd.op == "CLOSE":
                if self.grip > 0 or self.goal[2] > 0.16:
                    raise Refused("Close out of range")
                self.grip = 1
            else:
                if self.grip < 0 or not self.supported or self.goal[2] > 0.16:
                    raise Refused("No wrist force confirming support")
                self.grip = -1
        self.index += 1
        self.call = cmd
        self.age = self.stable = 0

    def command(self, row, pending=False):
        if not self.call:
            raise Refused("No model command")
        ee = np.asarray(row["eef"])
        error = self.goal - ee
        if self.call.op != "MOVE" and pending and self.age == 0:
            raise Refused("Pending revision before finger motion")
        if pending and self.call.op == "MOVE" and ee[2] < 0.2 and error[2] < 0:
            raise Refused("Pending revision at clearance boundary")
        if (
            self.load
            and self.grip > 0
            and self.call.op == "MOVE"
            and row["width"] < 0.005
        ):
            raise Refused("Fingers closed completely during transport")
        limit = 0.023 if min(ee[2], self.goal[2]) < 0.21 else 0.032
        if self.join:
            delta = self.join.delta(ee, limit)
            if self.join.i >= self.join.n:
                self.join = None
        else:
            if self.load and self.grip > 0 and self.goal[2] < 0.18 and error[2] > -0.03:
                limit = 0.011
            delta = limited(error * 1.35, limit)
        action = servo_action(np.asarray(row["rotation"]), delta, self.grip)
        return dict(
            version=self.owner,
            index=self.index,
            line=self.call.text,
            setpoint=self.goal.tolist(),
            action=action,
        )

    def observe(self, row):
        """Feedback ends a call, never selects the next one."""
        self.age += 1
        cmd = self.call
        err = gap(self.goal, row["eef"])
        if cmd.op == "MOVE":
            if (
                self.grip > 0
                and self.load
                and self.goal[2] < 0.18
                and row["wrench"][2] > 2.5
            ):
                if err > 0.023:
                    raise Refused("Unexpected force away from requested height")
                self.supported = True
                self.goal = np.asarray(row["eef"]).copy()
                done = True
            else:
                self.stable = self.stable + 1 if err < 0.004 else 0
                done = (
                    self.stable >= (4 if self.goal[2] < 0.20 else 2)
                    and self.join is None
                )
        else:
            done = self.age >= 14
            if done and cmd.op == "CLOSE":
                if not 0.005 < row["width"] < 0.075:
                    raise Refused("No load detected by the fingers")
                self.load = self.prev.loc
            elif done and cmd.op == "OPEN":
                if row["width"] < 0.07:
                    raise Refused("Fingers did not open")
                self.load = None
                self.supported = False
        if done:
            self.prev, self.call = cmd, None
        elif self.age >= 140:
            raise Refused("Waypoint timed out")
        return done
