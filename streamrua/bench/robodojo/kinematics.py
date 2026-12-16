"""Top-down IK for the ARX X5A supplied with RoboDojo. SI units."""
from __future__ import annotations

from math import acos, atan2, cos, hypot, pi, sin, sqrt

import numpy as np

BASES = {"left": (-0.30, -0.45, 0.765), "right": (0.30, -0.45, 0.765)}
TCP = 0.145  # RoboDojo robot_config.yml gripper_bias along X of link6
OPEN = 0.044
OBJECTS = ("shampoo", "car")
APPROACH_Z = 0.916


def ik(xyz, yaw, side="right"):
    """Solve on the elbow-up branch, keeping joint5 at zero.

    yaw is the world heading of the positive jaw axis (link6 +Y).
    The pitch chain is planar except for a 0.5 mm transverse offset.
    """
    x, y, z = xyz - np.array(BASES[side])
    radius = sqrt(x * x + y * y - 0.0005 ** 2)
    bearing = atan2(y, x) + atan2(0.0005, radius)
    u = radius - 0.020
    v = z - 0.1005 + 0.06775 + 0.02895 + TCP
    upper, fore = 0.264, hypot(0.245, 0.056)
    d = hypot(u, v)
    if not abs(upper - fore) < d < upper + fore:
        raise ValueError(f"Unreachable top-down X5 waypoint {xyz}")
    shoulder = atan2(v, u) + acos((d*d + upper*upper - fore*fore) / (2 * upper * d))
    elbow = atan2(v - upper * sin(shoulder), u - upper * cos(shoulder))
    j2 = pi - shoulder
    j3 = elbow + j2 - atan2(0.056, 0.245)
    return np.array([bearing - pi / 2, j2, j3, j2 - j3 - pi / 2, 0.0, bearing + pi / 2 - yaw])


def grasp_pose(name, pos, rotation):
    """World center and closing direction from the object's measured transform."""
    if name == "car":
        xyz = pos.copy()
        direction = rotation[:, 1]
    elif name == "shampoo":
        # The bottle is lying down, with its root at the base. Grip near
        # its center of mass where its body fits the X5's 88 mm opening.
        xyz = pos + rotation[:, 2] * 0.106
        direction = -rotation[:, 0]
    else:
        raise ValueError(name)
    yaw = atan2(direction[1], direction[0]) % (2 * pi)
    return xyz, yaw
