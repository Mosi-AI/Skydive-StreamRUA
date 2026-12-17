"""Optional stricter arguments for the unmodified native motion proxy.

No point, angle or grip calculated here enters the controller. The checks run
before dispatch and the independent verifier reconstructs the same request.
"""

from __future__ import annotations

import math
from numbers import Real

GUIDANCE = (
    "Provide a complete pose on every robot.goto, including dry runs. "
    "Choose exactly one of xyz=(x,y,z) or by=(dx,dy,dz) in metres and supply "
    "pitch, yaw and roll in degrees. For robot.arc explicitly supply center, "
    "angle and axis. For the positive vertical unit axis use axis='z'. "
    "Both calls require a grip setting and speed. Missing "
    "arguments reject the entire call. No previous angle is carried forward."
)
REMINDER = (
    "Each goto requires (x,y,z) or by=(dx,dy,dz), pitch=, yaw=, roll=, grip=, "
    "speed=. Choose all values yourself, even when keeping the pose or opening."
)
FIELDS = "roll=roll_deg, pitch=pitch_deg, yaw=yaw_deg, grip=opening, speed=max_mps"
FIELD_GUIDE = (
    f"Supply all fields on every goto. Syntax: robot.goto((x, y, z), {FIELDS}). "
    "Choose every value, even if zero or unchanged. Grip commands a target "
    "opening as soon as motion starts. A different grip changes that target."
)
ANGLES = ("pitch", "yaw", "roll")


def number(value):
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    return None


def vector(value):
    """Accept a flat three-vector without invoking custom numeric conversions."""
    if value is None:
        return None
    if getattr(value, "shape", None) == (3,):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return [number(x) for x in value]
    return {"invalid_type": type(value).__name__}


def record(name, args, kwargs):
    """Normalize numeric inputs for evidence only. Invalid inputs stay invalid."""
    grip = kwargs.get("grip")
    info = {"grip": grip if isinstance(grip, str) else number(grip)}
    if name == "goto":
        info.update(
            xyz=vector(args[0]) if args else None,
            by=vector(kwargs.get("by")),
            **{angle: number(kwargs.get(angle)) for angle in ANGLES},
        )
    elif name == "arc":
        axis = kwargs.get("axis")
        info.update(
            center=vector(args[0]) if args else None,
            angle=number(args[1]) if len(args) > 1 else None,
            axis=axis if isinstance(axis, str) else vector(axis),
        )
    else:
        raise ValueError("No pose for this method")
    return info


def point(data):
    return (
        isinstance(data, list)
        and len(data) == 3
        and all(number(x) is not None for x in data)
    )


def error(name, info):
    """Return a refusal with the invalid field names. Never suggest values."""
    invalid = []
    grip = info["grip"]
    if not (
        isinstance(grip, str)
        and grip.lower() in ("open", "close")
        or number(grip) is not None
        and 0 <= grip <= 1
    ):
        invalid.append("grip ('open', 'close' or an opening in 0..1)")
    if name == "goto":
        xyz, by = info["xyz"], info["by"]
        if not ((point(xyz) and by is None) or (point(by) and xyz is None)):
            invalid.append("exactly one of xyz or by (three numbers in metres)")
        invalid.extend(a for a in ANGLES if number(info[a]) is None)
    elif name == "arc":
        if not point(info["center"]):
            invalid.append("center")
        if number(info["angle"]) is None or not 0 < abs(info["angle"]) <= 180:
            invalid.append("angle")
        axis = info["axis"]
        # The proxy always sends (0, 0, 1) for an omitted axis, even when
        # invoked through a Python alias. Refuse that ambiguous representation.
        # The native spelling axis='z' expresses the same direction unambiguously.
        if axis == [0.0, 0.0, 1.0]:
            invalid.append("use axis='z' for the vertical unit vector")
        elif not (
            isinstance(axis, str)
            and axis.lower() in ("x", "y", "z", "-x", "-y", "-z", "+x", "+y", "+z")
            or point(axis)
            and math.hypot(*axis) >= 1e-6
        ):
            invalid.append("an explicit arc axis")
    else:
        raise ValueError("Unexpected pose method")
    if invalid:
        return (
            f"robot.{name} has missing or invalid arguments: {', '.join(invalid)}. "
            "Choose the complete motion yourself. This call did not move the robot."
        )
    return None
