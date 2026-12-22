"""One model-specified X5 segment, shared by native and CPU controllers."""

from __future__ import annotations

import math

import numpy as np

from ...actions.base import Move
from .x5 import TCP, ik

_TABLE = np.array([0.0, 0.0, 0.765])
_LIMITS = ((-200, 700), (-400, 60), (0, 350))


def _tool(link):
    """Measured link6 XYZ WXYZ -> pad midpoint (table metres) and local X/Y axes."""
    p = np.asarray(link, dtype=float)
    if (
        p.shape != (7,)
        or not np.isfinite(p).all()
        or abs(np.linalg.norm(p[3:]) - 1) > 0.01
    ):
        raise ValueError("Invalid right wrist pose")
    w, x, y, z = p[3:] / np.linalg.norm(p[3:])
    forward = np.array(
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]
    )
    closing = np.array(
        [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)]
    )
    return p[:3] + TCP * forward - _TABLE, forward, closing


def _angle(direction):
    return math.atan2(direction[1], direction[0])


def _drive(percent):
    # robot_config.yml: 0..44 mm of physical travel per slide, but
    # RoboDojo maps a normalized command onto -10..44 mm per slide.
    return (10.0 + 44.0 * (percent / 100.0)) / 54.0


def _segment(move: Move, link, measured, drive, root_bias):
    """Convert exactly one MOVE to endpoint-inclusive references. No scene inputs."""
    move.validate(_LIMITS)
    current = np.asarray(measured, dtype=float)
    if current.shape != (6,) or not np.isfinite(current).all() or not 0 <= drive <= 1:
        raise ValueError("Invalid measured joint state or gripper drive")
    start, forward, _ = _tool(link)
    end = np.array([move.x, move.y, move.z], dtype=float) / 1000
    t = np.arange(1, move.ticks + 1, dtype=float) / move.ticks
    t = t * t * (3 - 2 * t)

    def solve(point):
        q = ik(point + _TABLE, math.radians(move.yaw))
        q[0] -= root_bias
        q[5] = math.remainder(q[5], math.tau)
        return q

    goal = solve(end)
    if forward[2] > -math.cos(math.radians(2)):
        # The native reset is folded and horizontal. Blend all six measured
        # joints until the requested downward pose, including on interruption.
        q = current + t[:, None] * (goal - current)
    else:
        # Interpolate XYZ with a downward tool. q6 = base heading + pi/2 - yaw.
        # Use the continuous yaw path ending on the requested wrist branch.
        q = np.array([solve(start + f * (end - start)) for f in t])
        q[:, 5] = q[:, 0] - (
            (1 - t) * (current[0] - current[5]) + t * (goal[0] - goal[5])
        )
    q[-1] = goal
    if (
        not np.isfinite(q).all()
        or np.max(abs(q[:, 5])) > 3.14
        or np.max(abs(q)) > math.tau
    ):
        raise ValueError("MOVE exceeds native X5 joint limits")
    if np.max(np.abs(np.diff(np.vstack((current, q)), axis=0))) > 0.30:
        raise ValueError("MOVE exceeds the X5 joint step limit")
    opening = drive + t * (_drive(move.grip) - drive)
    opening[-1] = _drive(move.grip)
    return q, opening
