"""Two explicit 6D segment types. This module never receives task state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...shared.dojo import pose
from ...shared.pose6 import PoseMove


@dataclass(frozen=True)
class JointMove(PoseMove):
    """The model requested a joint-space path to an absolute tool pose."""


def parse(line: str) -> PoseMove:
    if isinstance(line, str) and line.split()[:1] == ["MOVEJ6"]:
        # Share one strict numeric grammar. Preserve the type and raw line.
        return JointMove.parse(line.replace("MOVEJ6", "MOVE6", 1), pose.LIMITS_XYZ)
    return PoseMove.parse(line, pose.LIMITS_XYZ)


def joint_segment(move: JointMove, measured, drive, bias, *, native_drive=False):
    """Bounded joint blend to the exact commanded XYZ/RPY configuration.

    Axis six has a physical stop. At the endpoint, center the periodic wrist
    search on zero to select a legal winding. Interpolation starts from the
    live measurement and may traverse the long way around the wrist.
    """
    if type(move) is not JointMove:
        raise ValueError("Expected MOVEJ6 with all eight fields")
    move.validate(pose.LIMITS_XYZ)
    start = np.asarray(measured, dtype=float)
    if (
        start.shape != (6,)
        or not np.isfinite(start).all()
        or not np.isfinite(drive)
        or not 0 <= drive <= 1
    ):
        raise ValueError("Invalid joint encoder or jaw drive")
    reference = start.copy()
    reference[-1] = 0.0
    goal = pose.inverse(
        np.array([move.x, move.y, move.z]) * 0.001,
        pose.orientation(move.roll, move.pitch, move.yaw),
        reference,
        bias,
    )
    t = np.arange(1, move.ticks + 1, dtype=float) / move.ticks
    blend = t * t * (3 - 2 * t)
    path = start + blend[:, None] * (goal - start)
    path[-1] = goal
    if np.any(np.abs(path) > pose.LIMITS):
        raise ValueError("MOVEJ6 joint or wrist outside limits")
    jump = np.max(np.abs(np.diff(path, axis=0, prepend=start[None, :])))
    if jump > pose.MAX_TICK_JOINT_RAD:
        raise ValueError(f"MOVEJ6 peak joint step {jump:.4f} exceeds 0.5 rad per tick")
    opening = pose.opening_percent(move.grip, native_drive=native_drive)
    jaw = drive + blend * (opening - drive)
    jaw[-1] = opening
    return path, jaw
