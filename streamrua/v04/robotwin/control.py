"""Optional physical pacing and whole-command kinematic validation."""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Options:
    pacing: str
    feedback: str
    ik: str

    @classmethod
    def resolve(cls, *, dual_arm=False, pacing=None, feedback=None, ik=None):
        """Explicit options override local defaults during independent replays."""

        def option(name, value, default, choices):
            key = f"STREAMRUA_ROBOTWIN_{name}"
            if value is None:
                value = os.getenv(key, default)
            if value not in choices:
                raise ValueError(f"{key} must be one of {choices}")
            return value

        return cls(
            pacing=option("PACING", pacing, "burst", ("burst", "substep")),
            feedback=option("FEEDBACK", feedback, "ticks", ("ticks", "dense")),
            ik=option(
                "IK",
                ik,
                "preflight" if dual_arm else "tick",
                ("preflight",) if dual_arm else ("tick", "preflight"),
            ),
        )


def substeps(count, hz, pacing):
    """Pace the solver itself. Never fabricate, skip or reorder physics ticks.

    The session still owns the 10 Hz deadline. Each control interval begins
    immediately and uses its own monotonic origin, so a late interval cannot
    cause a catch-up burst in the next one. Pass-through is the original path.
    """
    if pacing == "burst":
        yield from range(count)
        return
    if pacing != "substep":
        raise ValueError("Invalid solver pace")
    origin = time.monotonic_ns()
    for i in range(count):
        delay = origin + i * 1_000_000_000 // hz - time.monotonic_ns()
        if delay > 0:
            time.sleep(delay / 1_000_000_000)
        yield i


@dataclass(frozen=True)
class Interval:
    start: object
    target: object
    opening: float
    hold: bool = False


def validate_segment(driver, move, step):
    """Solve the exact model segment without applying any actuator targets.

    Use the same interpolation and IK as the direct path. Keep the active
    command intact until the new segment passes all joint limits. Neither
    contacts nor task success enter this computation.
    """
    from ...actions.robotwin import RoboTwin
    from .environment import Destination

    check = copy.copy(driver)
    check.step = step
    ticks = []

    def record(previous, target, opening):
        ticks.append(Interval(previous.copy(), target.copy(), opening))
        check.step += 1

    check._drive = record
    Destination.start(check, move)
    for _ in range(move.ticks):
        RoboTwin.tick(check)
    return ticks
