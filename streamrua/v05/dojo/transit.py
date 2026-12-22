"""X5 path timing for two explicitly supplied, compatible straight segments.

Only scalar progress along the selected path may change. The unaided planner
still preflights every sample against the native joint and winding limits.
"""

from __future__ import annotations

import math

import numpy as np

from ...shared.dojo import pose
from ...shared.pose6 import PoseMove
from .motion import JointMove, joint_segment


def _xyz(move):
    return np.array((move.x, move.y, move.z)) * 0.001


def _drive(move):
    return (10 + 44 * move.grip / 100) / 54


def _curve(count, position=0.0, rate=0.0, end_rate=0.0):
    """Cubic Hermite clock. Rates are dimensionless progress per control tick."""
    t = np.arange(1, count + 1, dtype=float) / count
    u = (
        position
        + (1 - position) * t**2 * (3 - 2 * t)
        + count * (rate * t * (1 - t) ** 2 - end_rate * t**2 * (1 - t))
    )
    v = (
        (1 - position) * 6 * t * (1 - t) / count
        + rate * (1 - 4 * t + 3 * t**2)
        + end_rate * t * (3 * t - 2)
    )
    u[-1], v[-1] = 1.0, end_rate
    return u, v


def _linear(move, measured, drive, bias, u, *, issued=None, age=0):
    """Preflight only unissued samples, preserving the accepted prefix exactly."""
    start, initial = pose.forward(measured, bias)
    end = _xyz(move)
    rotations = pose.rotate_along(
        initial, pose.orientation(move.roll, move.pitch, move.yaw), u[age:]
    )
    path = np.empty((move.ticks, 6))
    jaw = drive + u * (_drive(move) - drive)
    prior = measured
    if age:
        path[:age], jaw[:age] = issued[0][:age], issued[1][:age]
        prior = path[age - 1]
    for i, (s, axes) in enumerate(zip(u[age:], rotations, strict=True), age):
        point = start + s * (end - start)
        q = pose.inverse(point, axes, prior, bias)
        if np.max(np.abs(q - prior)) > pose.MAX_TICK_JOINT_RAD:
            raise ValueError("Joint step limit during X5 retiming")
        path[i] = prior = q
    jaw[-1] = _drive(move)
    return path, jaw


class Transit:
    """A rejected preview leaves the current approved packet sequence intact."""

    def __init__(self, move, measured, drive, bias, incoming=0.0):
        if type(move) not in (JointMove, PoseMove):
            raise ValueError("Expected an absolute X5 pose")
        move.validate(pose.LIMITS_XYZ)
        self.move = move
        self.q = np.asarray(measured, float)
        if (
            self.q.shape != (6,)
            or not np.isfinite(self.q).all()
            or not math.isfinite(bias)
            or not 0 <= drive <= 1
            or not math.isfinite(incoming)
            or incoming < 0
        ):
            raise ValueError("Invalid X5 encoder, drive or boundary speed")
        self.drive = drive
        self.bias = bias
        self.entry = self.exit = 0.0
        self.following = None
        self.speed = 0.0
        self.u, self.rate = _curve(move.ticks)
        if type(move) is JointMove:
            self.packets = joint_segment(move, measured, drive, bias)
            return
        xyz, frame = pose.forward(self.q, bias)
        self.delta = _xyz(move) - xyz
        self.length = float(np.linalg.norm(self.delta))
        self.straight = (
            self.length >= 0.012
            and move.ticks >= 4
            and abs(_drive(move) - drive) < 1e-10
            and np.linalg.norm(
                frame - pose.orientation(move.roll, move.pitch, move.yaw)
            )
            < 0.04
        )
        if incoming and self.straight:
            # Preflight every point of the selected curve from the live
            # encoder sample. There is no stop-at-entry path to execute here.
            self.entry = min(incoming / self.length, 1 / move.ticks)
            self.u, self.rate = _curve(move.ticks, rate=self.entry)
            self.packets = _linear(move, self.q, drive, bias, self.u)
        else:
            self.packets = pose.segment(move, measured, drive, bias)

    def preview(self, age, other):
        move = self.move
        if type(move) is not PoseMove or not self.straight:
            return False
        if self.following == other:
            return other is not None
        count = move.ticks - age
        if count <= 0:
            return False
        speed = 0.0
        if (
            type(other) is PoseMove
            and count >= 3
            and other.ticks >= 4
            and (move.roll, move.pitch, move.yaw, move.grip)
            == (other.roll, other.pitch, other.yaw, other.grip)
        ):
            d = _xyz(other) - _xyz(move)
            length = float(np.linalg.norm(d))
            if length >= 0.012:
                cosine = float(self.delta @ d) / (self.length * length)
                if cosine >= math.cos(math.radians(20)):
                    speed = min(self.length / move.ticks, length / other.ticks)
        if not speed and self.following is None:
            return False
        u0 = float(self.u[age - 1]) if age else 0
        rate = float(self.rate[age - 1]) if age else self.entry
        end = min(speed / self.length, (1 - u0) / count)
        future, slope = _curve(count, u0, rate, end)
        if np.any(np.diff(np.r_[u0, future]) <= 0) or np.any(slope < -1e-10):
            return False
        progress = np.r_[self.u[:age], future]
        try:
            path, grip = _linear(
                move,
                self.q,
                self.drive,
                self.bias,
                progress,
                issued=self.packets,
                age=age,
            )
            if speed:
                # Preflight the successor without advancing it. The real start
                # always uses measured joints and requires a fresh validation.
                pose.segment(other, path[-1], float(grip[-1]), self.bias)
        except ValueError:
            return False
        self.packets = path, grip
        self.u, self.rate = progress, np.r_[self.rate[:age], slope]
        self.exit, self.speed = end, end * self.length
        self.following = other if speed else None
        return self.following is not None

    def sample(self, index):
        return {
            "age": index + 1,
            "progress": float(self.u[index]),
            "rate": float(self.rate[index]),
            "entry": self.entry,
            "exit": self.exit,
        }
