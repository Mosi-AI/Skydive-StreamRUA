"""Monotone interpolation along unmodified numeric commands, without scene data."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from ...actions.robotwin import _hand_rotation
from ...shared.pose6 import PoseMove
from .showcase import parts


def point(move):
    return np.array([move.x, move.y, move.z]) / 1000


def rotation(move):
    if isinstance(move, PoseMove):
        return Rotation.from_euler(
            "xyz", [move.roll, move.pitch, move.yaw], degrees=True
        ) * Rotation.from_matrix(_hand_rotation(0))
    return Rotation.from_matrix(_hand_rotation(move.yaw))


def path(move, start, actual, phase):
    """Preserve legacy MOVE yaw and initial wrist tilt, MOVE6 shortest rotation."""
    if isinstance(move, PoseMove):
        base = Rotation.from_matrix(actual)
        delta = (base.inv() * rotation(move)).as_rotvec()
        attitude = base * Rotation.from_rotvec(phase * delta)
    else:
        yaw = math.degrees(math.atan2(actual[1, 1], actual[0, 1]))
        turn = math.remainder(move.yaw - yaw, 360)
        tilt = Rotation.from_matrix(_hand_rotation(yaw).T @ actual).as_rotvec()
        base = Rotation.from_matrix(_hand_rotation(yaw + phase * turn))
        attitude = base * Rotation.from_rotvec((1 - phase) * tilt)
    return start + phase * (point(move) - start), attitude


def join(origins, move, successor):
    """Match the slower secant speed. Never blend a wrist or jaw transition."""
    if successor is None:
        return None
    slopes = []
    for start, a, b in zip(origins, parts(move), parts(successor), strict=True):
        if a is None and b is None:
            continue
        if a is None or b is None or a.grip != b.grip:
            return None
        xyz, orientation, opening = start
        target = rotation(a)
        if (
            abs(100 * opening - a.grip) > 1e-8
            or (target.inv() * rotation(b)).magnitude() > 1e-8
            or (target.inv() * Rotation.from_matrix(orientation)).magnitude() > 0.015
        ):
            return None
        incoming = point(a) - xyz
        outgoing = point(b) - point(a)
        x, y = np.linalg.norm(incoming), np.linalg.norm(outgoing)
        if min(x, y) < 0.003 or incoming @ outgoing < 0.985 * x * y:
            return None
        speed = min(x / move.ticks, y / successor.ticks)
        slopes.append((float(speed / x), float(speed / y)))
    # Both arms on an LR line must share one time law on both sides.
    if len(slopes) != 1:
        return None
    return slopes[0]


def curve(ticks, initial_rate=0.0, terminal_rate=0.0, start=0.0):
    """Cubic Hermite position and derivative in progress units per control tick."""
    s = np.arange(ticks + 1, dtype=float) / ticks
    a, b = initial_rate * ticks, terminal_rate * ticks
    if min(a, b) < 0 or a + b > 3 * (1 - start) + 1e-10:
        raise ValueError("Not enough remaining travel to blend monotonically")
    progress = (
        start + (1 - start) * s * s * (3 - 2 * s) + s * (1 - s) * ((1 - s) * a - s * b)
    )
    rate = (
        (1 - start) * 6 * s * (1 - s) + a * (1 - s) * (1 - 3 * s) + b * s * (3 * s - 2)
    ) / ticks
    if not np.all(np.diff(progress) > 0) or abs(progress[-1] - 1) > 1e-10:
        raise ValueError("Non-monotone motion")
    return progress, rate
