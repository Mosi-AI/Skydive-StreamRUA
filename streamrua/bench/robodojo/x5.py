"""Object-independent top-down X5A kinematics in SI units.

Keep the numerical conventions of the earlier tabletop adapter. Importing this
module cannot load benchmark target names, layouts or grasp proposals.
"""

from __future__ import annotations

from math import acos, atan2, cos, hypot, pi, sin, sqrt

import numpy as np

BASES = {"left": (-0.30, -0.45, 0.765), "right": (0.30, -0.45, 0.765)}
TCP = 0.145  # RoboDojo robot_config.yml gripper_bias along X of link6


def ik(xyz, yaw, side="right"):
    """Solve on the elbow-up branch, keeping joint5 at zero.

    yaw is the world heading of the positive jaw axis (link6 +Y).
    The pitch chain is planar except for a 0.5 mm transverse offset.
    """
    x, y, z = xyz - np.array(BASES[side])
    radius = sqrt(x * x + y * y - 0.0005**2)
    bearing = atan2(y, x) + atan2(0.0005, radius)
    u = radius - 0.020
    v = z - 0.1005 + 0.06775 + 0.02895 + TCP
    upper, fore = 0.264, hypot(0.245, 0.056)
    d = hypot(u, v)
    if not abs(upper - fore) < d < upper + fore:
        raise ValueError(f"Unreachable top-down X5 waypoint {xyz}")
    shoulder = atan2(v, u) + acos(
        (d * d + upper * upper - fore * fore) / (2 * upper * d)
    )
    elbow = atan2(v - upper * sin(shoulder), u - upper * cos(shoulder))
    j2 = pi - shoulder
    j3 = elbow + j2 - atan2(0.056, 0.245)
    return np.array(
        [bearing - pi / 2, j2, j3, j2 - j3 - pi / 2, 0.0, bearing + pi / 2 - yaw]
    )
