"""Host checks for the native LIBERO motion API."""

from __future__ import annotations

import math
from numbers import Real

SPEED_TOOLS = frozenset({"goto", "arc"})
SEPARATION_GUIDANCE = (
    "Before declaring success after a release, use your own observations to verify "
    "that the object remains stable independently of the hand. Open fingers alone "
    "do not prove separation. If the object moves with the hand, separation is "
    "unconfirmed. Decide for yourself whether more work is needed."
)
SPEED_GUIDANCE = (
    "Choose and explicitly specify speed in m/s for every robot.goto and "
    "robot.arc call. Missing or invalid speed rejects the call without motion."
)
MOTION_GUIDANCE = (
    "Specify speed even on dry runs. robot.home is unavailable because it "
    "cannot accept a speed. You choose all arm motions."
)
SPEED_REMINDER = (
    "Include speed= in every robot.goto and robot.arc, even on dry runs. "
    "Choose the numeric speed in m/s yourself."
)
HOME_ERROR = (
    "robot.home has no speed parameter and is unavailable in this session. "
    "Choose the motion and its speed yourself. This call did not move the robot."
)
SPEED_ERROR = (
    "Choose an explicit, finite numeric speed in the documented range for "
    "each robot.goto or robot.arc call. This call did not move the robot."
)


def valid_speed(value):
    """Use the limits in the pinned LIBERO arm module without clipping a request."""
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and 0.01 <= value <= 0.25
        and math.isfinite(value)
    )


def speed_record(kwargs):
    """Represent rejected arguments safely even when they are not JSON numbers."""
    value = kwargs.get("speed")
    if value is not None and type(value) is not bool:
        if isinstance(value, Real):
            try:
                value = float(value)
            except OverflowError:
                value = "overflow"
            else:
                if not math.isfinite(value):
                    value = repr(value)
        else:
            value = {"invalid_type": type(value).__name__}
    return {"speed": value, "dry_run": bool(kwargs.get("dry_run", False))}
