"""One model-authored absolute pose per segment, on the native Panda OSC."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

SYNTAX = "MOVE x y z pitch yaw roll speed grip"
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


@dataclass(frozen=True)
class Move:
    x: float
    y: float
    z: float
    pitch: float
    yaw: float
    roll: float
    speed: float
    grip: float

    def __post_init__(self):
        for name, low, high in (
            ("x", 50, 880),
            ("y", -650, 650),
            ("z", 10, 720),
            ("pitch", -180, 180),
            ("yaw", -180, 180),
            ("roll", -180, 180),
            ("speed", 10, 250),
            ("grip", 0, 100),
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
        if self.grip % 10:
            raise ValueError("Native Panda finger drive uses multiples of 10 percent")


def parse(line: str) -> Move:
    parts = line.split()
    if (
        len(parts) != 9
        or parts[0] != "MOVE"
        or "\n" in line
        or "\r" in line
        or not all(_NUMBER.fullmatch(s) for s in parts[1:])
    ):
        raise ValueError("Supply one complete absolute command " + SYNTAX)
    return Move(*map(float, parts[1:]))


def _path(robot, move, *, origin=None):
    """FK and the arm Jacobian only. The IK result gates a request, never rewrites it."""
    from rua_harness.benches.arm import PANDA_SITE_TO_TOOL, hand_path, reach
    from rua_harness.benches.pose import rotation_of

    goal = np.eye(4)
    goal[:3, 3] = np.array([move.x, move.y, move.z]) / 1000
    tool = rotation_of(move.pitch, move.yaw, move.roll)
    goal[:3, :3] = tool @ PANDA_SITE_TO_TOOL.T
    check = reach(robot.sim, goal)
    if not check["ok"]:
        raise ValueError(
            f"IK outside reach. Residual {1000 * check['err_m']:.1f} mm, "
            f"{check['err_deg']:.1f} deg. No motion applied"
        )
    base, start = robot.site_now()
    if origin is not None:
        start = origin
    end = np.linalg.inv(base) @ goal
    poses = hand_path(start, end, room=robot.elbow.room, speed=move.speed / 1000)
    return [start, *(poses or [end])]


class Motion:
    """Drive at most one 20 Hz sample. Caller alone advances the physical clock."""

    smooth = False

    def __init__(self, sim):
        from rua_harness.benches.libero.control import Robot

        self.robot = Robot(sim)
        self.path = []
        self.index = 0
        self.extra = 0
        self.status = "ready"
        self._clear()

    def _clear(self):
        self._move = self._hint = self._link = self._ready = self._entry = None

    def preview(self, move: Move | None) -> bool:
        """Stage a same-authority successor. Only start() can execute its first tick.

        The caller owns version checks and withdraws a revoked hint with None.
        Repeating a hint costs no new IK solve. Refusal here only disables
        blending. Normal start() still validates every newly authorized line.
        """
        from .smoothing import join

        if not self.smooth or not self.path or move is None:
            self._hint = self._link = self._ready = None
            return False
        if self._hint == move:
            return self._link is not None
        self._hint, self._link = move, None
        current = self._move
        if (
            not isinstance(move, Move)
            or current is None
            or current.grip != move.grip
            or abs(self.robot.level() - self.robot.grip_goal) > 1e-6
            or (current.pitch, current.yaw, current.roll)
            != (move.pitch, move.yaw, move.roll)
            or self.index >= len(self.path) - 1
        ):
            return False
        rotation = self.path[0][:3, :3].T @ self.path[-1][:3, :3]
        if np.trace(rotation) < 1 + 2 * math.cos(math.radians(5)):
            return False
        try:
            following = _path(self.robot, move, origin=self.path[-1])
        except ValueError:
            return False
        # Keep the native elbow slowdown untouched near extension.
        if any(
            self.robot.elbow.room(pose) < math.radians(50)
            for group in (self.path, following)
            for pose in group
        ):
            return False
        plan = join(
            self.path,
            self.index,
            current.speed / 1000,
            self._entry,
            following,
            move.speed / 1000,
        )
        if plan is None:
            return False
        self.path, future, boundary = plan
        self._link = move, future, boundary
        return True

    def start(self, move: Move) -> None:
        path = _path(self.robot, move)
        # Complete validation before replacing a motion already in flight.
        ready = getattr(self, "_ready", None)
        self._clear()
        if self.smooth and ready is not None and move == ready[0]:
            _, future, boundary = ready
            if np.allclose(path[-1], future[-1], atol=1e-9, rtol=0):
                path = future
                self._entry = boundary
        self._move = move
        self.path, self.index, self.extra = path, 0, 0
        self.robot.integral[:] = 0
        self.robot.set_grip(move.grip / 100)
        self.status = "driving"

    def interrupt(self, reason="interrupted") -> None:
        """Brake at measured pose. No further finger increments or retreat."""
        self._clear()
        self.path = []
        self.robot.integral[:] = 0.0
        _, self.robot.hold = self.robot.site_now()
        self.robot.grip_goal = self.robot.level()
        self.status = reason

    def command(self, *, hold: bool):
        if hold and self.path:
            raise RuntimeError("Cannot hold until in-flight authority has been revoked")
        if not hold and not self.path:
            raise RuntimeError("No active command")
        if hold:
            self._ready = None
        if hold or self.index == len(self.path) - 1:
            before = goal = after = self.robot.hold
            if not hold:
                self.extra += 1
        else:
            before = self.path[self.index]
            self.index += 1
            goal = self.path[self.index]
            after = self.path[min(self.index + 1, len(self.path) - 1)]
            if self.smooth and self._link and self.index == len(self.path) - 1:
                # The native OSC takes a central-difference stencil. Continue
                # ONLY this segment's incoming tangent for derivative estimation.
                # The setpoint is the exact vertex, never the successor's sample.
                after = goal.copy()
                after[:3, 3] += goal[:3, 3] - before[:3, 3]
            self.robot.hold = goal
        arm6 = self.robot.arm_command(before, goal, after)
        return self.robot.action(arm6, self.robot._grip_sign())

    def after_tick(self) -> bool:
        if not self.path:
            raise RuntimeError("No active command")
        robot = self.robot
        if robot.straining():
            self.interrupt("torque limit, segment stopped")
            return True
        if self.index < len(self.path) - 1:
            return False
        if abs(robot.level() - robot.grip_goal) > 1e-6:
            return False
        if self.smooth and self._link:
            pos_err, angle_err = robot._lag(self.path[-1])
            if pos_err <= 0.006 and angle_err <= math.radians(2):
                self._ready = self._link
                self._link = self._hint = None
                self.path = []
                self.status = "segment finished at continuous boundary"
                return True
            self._link = None
        # Keep the commanded pressure even when contact blocks the fingers.
        if not robot.resting() and self.extra < 5:
            return False
        translation, rotation = robot._lag(self.path[-1])
        self.status = (
            f"segment finished, residual {1000 * translation:.1f} mm "
            f"{math.degrees(rotation):.1f} deg"
        )
        self.path = []
        return True


def proprioception(sim, motion) -> str:
    from rua_harness.benches.pose import angles_of

    tcp = sim.tcp()
    xyz = " ".join(f"{x:.1f}" for x in tcp[:3, 3] * 1000)
    angles = " ".join(f"{a:.1f}" for a in angles_of(tcp[:3, :3]))
    joints = " ".join(f"{q:.3f}" for q in sim.arm_joints())
    return (
        f"TCP xyz {xyz} mm, pitch yaw roll {angles} deg. "
        f"Finger gap {sim.finger_width() * 1000:.1f} mm, "
        f"drive {50 * (1 - motion.robot.level()):.0f}%. "
        f"Joints rad {joints}. Controller {motion.status}."
    )


def edit_due(version, active, home, now):
    """The audio cue consumes Cartesian encoder readings only."""
    return bool(version == 1 and active and np.linalg.norm(now - home) >= 0.018)
