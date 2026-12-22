"""Full-pose X5A motion from one explicit model command and measured joints.

The sole inputs are numeric tool pose, drive, duration, arm feedback and robot
calibration. The measured link chain follows X5A.urdf in table metres. No scene,
body names, contacts or policy history are available to these functions.
"""

from __future__ import annotations

import math
from math import acos, atan2, cos, hypot, pi, sin, sqrt, tau

import numpy as np

from ...bench.robodojo.x5 import TCP
from ..pose6 import PoseMove

BASE = np.array((0.30, -0.45, 0.1005))
TWIST = 3.1416  # literal roll of the X5A.urdf joint frames
DOWN = np.array(((0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)))
LIMITS = np.array((tau, tau, tau, tau, tau, 3.14))
LIMITS_XYZ = ((-200, 700), (-400, 60), (0, 350))
MAX_TICK_JOINT_RAD = 0.5


def rx(a):
    c, s = cos(a), sin(a)
    return np.array(((1, 0, 0), (0, c, -s), (0, s, c)))


def ry(a):
    c, s = cos(a), sin(a)
    return np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)))


def rz(a):
    c, s = cos(a), sin(a)
    return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))


def orientation(roll, pitch, yaw):
    """Absolute model RPY in degrees, relative to the tabletop zero."""
    r, p, y = map(math.radians, (roll, pitch, yaw))
    return rz(y) @ ry(p) @ rx(r) @ DOWN


def forward(q, bias=0.0, *, jacobian=False):
    """Return the pad midpoint and [tool direction, closing axis, normal]."""
    a, b, c, d, e, f = q
    r1 = rz(pi / 2 + bias + a)
    p2 = BASE + 0.020 * r1[:, 0]
    r2 = r1 @ ry(b)
    p3 = p2 - 0.264 * r2[:, 0]
    r3 = r2 @ rx(TWIST) @ ry(c)
    p4 = p3 + r3 @ [0.245, 0, -0.056]
    r4 = r3 @ ry(d)
    p5 = p4 + r4 @ [0.06775, 0.0005, -0.0865]
    r5 = r4 @ rz(e)
    p6 = p5 + r5 @ [0.02895, 0, 0.0865]
    frame = r5 @ rx(f - TWIST)
    tcp = p6 + TCP * frame[:, 0]
    if not jacobian:
        return tcp, frame
    axes = np.stack((r1[:, 2], r1[:, 1], r3[:, 1], r3[:, 1], r4[:, 2], r5[:, 0]))
    linear = np.cross(axes, tcp - np.stack((BASE, p2, p3, p4, p5, p6)))
    return tcp, frame, np.vstack((linear.T, axes.T))


def _sine_axis(r):
    return 0.5 * np.array((r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]))


def rotate_along(start, goal, blend):
    """Shortest arc interpolation on SO(3), including a half turn."""
    delta = start.T @ goal
    vec = _sine_axis(delta)
    s = float(np.linalg.norm(vec))
    c = float((np.trace(delta) - 1) / 2)
    theta = atan2(s, c)
    if s < 1e-9 and c < 0:
        # At pi the dominant column of I+R spans the rotation axis.
        chosen = int(np.argmax(delta.diagonal()))
        axis = delta[:, chosen].copy()
        axis[chosen] += 1
        axis /= np.linalg.norm(axis)
        if axis @ vec < 0:
            axis *= -1
    elif s > 0:
        axis = vec / s
    else:
        return np.repeat(start[None, :, :], len(blend), axis=0)
    x, y, z = axis
    k = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    angle = theta * blend[:, None, None]
    return start @ (np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k))


def _branches(point, frame, bias):
    """Closed-form branches of the ideal chain (twist = pi).

    The last two links share a normal offset that cancels exactly. Removing
    their net displacement along tool X locates a point 0.5 mm off the elbow
    plane. Its bearing fixes the base and the desired tool X fixes joint 5.
    """
    x, y, z = point - BASE - (TCP + 0.02895) * frame[:, 0]
    radial_sq = x * x + y * y - 0.0005**2
    if radial_sq <= 0:
        return
    radius = sqrt(radial_sq)
    upper, fore = 0.264, hypot(0.245, 0.056)
    direction, closing = frame[:, 0], frame[:, 1]
    for radial in (radius, -radius):
        phi = atan2(y, x) + atan2(0.0005, radial)
        a = phi - pi / 2 - bias
        local_x, local_y, local_z = rz(phi).T @ direction
        magnitude = hypot(local_x, local_z)
        if magnitude < 1e-10:
            continue
        for sign in (1, -1):
            e = atan2(-local_y, sign * magnitude)
            pitch = atan2(sign * local_z, sign * local_x)
            u = radial - 0.020 - 0.06775 * cos(pitch)
            v = z - 0.06775 * sin(pitch)
            span = hypot(u, v)
            if not abs(upper - fore) < span < upper + fore:
                continue
            cosine = (span * span + upper * upper - fore * fore) / (2 * upper * span)
            if abs(cosine) > 1:
                continue
            delta = acos(cosine)
            r5 = rz(phi) @ ry(-pitch) @ rx(pi) @ rz(e)
            f = atan2(closing @ r5[:, 2], closing @ r5[:, 1]) + pi
            for side in (1, -1):
                shoulder = atan2(v, u) + side * delta
                elbow = atan2(v - upper * sin(shoulder), u - upper * cos(shoulder))
                b = pi - shoulder
                c = elbow + b - atan2(0.056, 0.245)
                d = pitch + b - c
                yield np.array([a, b, c, d, e, f])


def inverse(point, frame, current, bias=0.0):
    """Solve exactly in the measured branch or reject the entire command."""
    p, r, q0 = (np.asarray(x, dtype=float) for x in (point, frame, current))
    if not (
        p.shape == (3,)
        and r.shape == (3, 3)
        and q0.shape == (6,)
        and all(np.isfinite(x).all() for x in (p, r, q0))
        and math.isfinite(bias)
        and np.linalg.norm(r.T @ r - np.eye(3)) < 1e-8
        and np.linalg.det(r) > 0
    ):
        raise ValueError(
            "Expected a finite X5 position, proper rotation and six measured joints"
        )
    ranked = []
    for seed in _branches(p, r, bias):
        q = seed + tau * np.rint((q0 - seed) / tau)
        displacement = q - q0
        ranked.append((displacement @ displacement, q))
    if not ranked:
        raise ValueError("Unreachable or singular X5 tool pose")
    for _, q in sorted(ranked, key=lambda pair: pair[0]):
        # The URDF uses 3.1416. Refine the closed form against the literal
        # axes without changing the requested pose, angle or number of ticks.
        for _ in range(4):
            actual, axes, j = forward(q, bias, jacobian=True)
            if np.linalg.norm(actual - p) < 1e-10 and np.linalg.norm(axes - r) < 1e-9:
                if np.all(np.abs(q) <= LIMITS) and np.max(np.abs(q - q0)) <= pi:
                    return q
                break
            residual = np.concatenate((p - actual, _sine_axis(r @ axes.T)))
            try:
                change = np.linalg.solve(j, residual)
            except np.linalg.LinAlgError:
                break
            if not np.isfinite(change).all() or np.max(np.abs(change)) > 0.1:
                break
            q += change
    raise ValueError("No continuous X5 solution within the arm and wrist limits")


def opening_percent(grip, *, native_drive=False):
    """Older single-arm clients command aperture. The native motor allows preload."""
    return grip / 100.0 if native_drive else (10.0 + 44.0 * (grip / 100.0)) / 54.0


def segment(move: PoseMove, measured, drive, bias, *, native_drive=False, linear=False):
    """Validate the entire requested path before the first packet can start."""
    if type(move) is not PoseMove:
        raise ValueError("Expected one complete MOVE6")
    move.validate(LIMITS_XYZ)
    if not math.isfinite(drive) or not 0 <= drive <= 1:
        raise ValueError("Invalid measured jaw drive")
    prior = np.asarray(measured, dtype=float)
    if prior.shape != (6,) or not np.isfinite(prior).all() or not math.isfinite(bias):
        raise ValueError("Expected six finite X5 joint readings and base heading")
    start, initial = forward(prior, bias)
    end = np.array([move.x, move.y, move.z]) * 0.001
    target = orientation(move.roll, move.pitch, move.yaw)
    t = np.arange(1, move.ticks + 1, dtype=float) / move.ticks
    blend = t if linear else t * t * (3 - 2 * t)
    rotations = rotate_along(initial, target, blend)
    rotations[-1] = target
    path = np.empty((move.ticks, 6))
    for i, (u, rotation) in enumerate(zip(blend, rotations, strict=True)):
        sample = end if i + 1 == move.ticks else start + u * (end - start)
        try:
            solution = inverse(sample, rotation, prior, bias)
            jump = float(np.max(np.abs(solution - prior)))
            if jump > MAX_TICK_JOINT_RAD:
                raise ValueError(
                    f"joint step {jump:.4f} exceeds {MAX_TICK_JOINT_RAD} rad. "
                    "Choose a different pose, intermediate waypoint or duration."
                )
            prior = solution
        except ValueError as exc:
            raise ValueError(f"X5 tick {i + 1}/{move.ticks}: {exc}") from exc
        path[i] = prior
    requested = opening_percent(move.grip, native_drive=native_drive)
    openings = drive + blend * (requested - drive)
    openings[-1] = requested
    return path, openings
