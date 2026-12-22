"""Two original RoboTwin tabletop tasks. Importing starts no simulation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from pathlib import Path

from ...actions.base import Move
from ...actions.robotwin import _LIMITS
from ...shared.pose6 import ORIENTATION, SYNTAX, PoseMove
from ...shared.robotwin.dual_pose import SYNTAX as DUAL6
from ...shared.robotwin.dual_pose import DualPoseMove
from ...shared.robotwin.dual_program import SYNTAX as DUAL
from ...shared.robotwin.dual_program import DualMove
from .adapter import _check_cpu
from .feedback import SUBSTEPS, sample_times

SEEDS = {"redirect": 0, "team": 1}
HZ = 10


def protocol(team):
    if team:
        selector = (
            "Two Panda arms share the table. L/R identify the arms by their bases, "
            "independent of screen direction. LR drives both with one duration. "
            "Unselected arms retain all setpoints, including jaw pressure. "
            "Allow for palm and elbow clearance. Avoid inter-arm collisions."
        )
        syntax = DUAL6 + "\n" + DUAL
    else:
        selector = "Command the left Panda. Its counterpart is parked."
        syntax = SYNTAX + "\nMOVE x y z yaw grip ticks"
    return f"""{selector}
Choose either an absolute 6D pose (MOVE6) or the vertical tool mode (MOVE).
{syntax}
Pad midpoint XYZ in table mm, X [-500,500], Y [-350,300], Z [0,450]. Viewer left is +X, viewer right -X, toward the camera +Y, up +Z. The tabletop is Z=0.
MOVE6: {ORIENTATION}
MOVE: Select a downward tool with closing axis at yaw degrees from +X toward +Y (-180..180).
The tips extend 8.9 mm past the pad midpoint. Grip 0..100 sets the drive for a gap of 0..80 mm. The measured gap can be larger under load. Specify the drive on every line, including when retaining pressure. Ticks are integer 1..120 at 10 Hz. Choose every duration. A straight segment interpolates position, orientation and grip together. Aligned moves can join smoothly. The entire segment must pass IK before moving. No automatic pose, grip or path repair."""


def read_action(line, key):
    if key not in SEEDS:
        raise ValueError("Unknown RoboTwin layout")
    return parse_motion(line, key == "team")


def parse_motion(line, dual_arm):
    """Parse one absolute numeric line without access to any scene."""
    if not isinstance(line, str) or not line.isascii() or not line.isprintable():
        raise ValueError("Expected one printable motion line")
    kinds = (DualMove, DualPoseMove) if dual_arm else (Move, PoseMove)
    return kinds[int(line.startswith("MOVE6 "))].parse(line, _LIMITS)


def parts(move):
    if isinstance(move, (Move, PoseMove)):
        return move, None
    if isinstance(move, (DualMove, DualPoseMove)):
        return move.left, move.right
    raise ValueError("Unknown Panda command")


def compatible(move, drives):
    """Only unchanged commanded jaw gaps can cross a listening boundary."""
    return all(
        p is None or isclose(p.grip, drive, rel_tol=0, abs_tol=1e-8)
        for p, drive in zip(parts(move), drives, strict=True)
    )


@dataclass(frozen=True)
class Reading:
    x: float
    z: float
    gap: float
    drive: float


class Cue:
    """An independent speaker watching only measured encoders and jaw drives.

    No detection here is evidence of grasp success. Check contact afterwards.
    """

    def __init__(self, team):
        self.team = team
        self.low = [None, None]
        self.previous = self.carrier = None
        self.followed = False

    def due(self, readings, version, quiet, active):
        if version == 0:
            return True
        if version == 2 and self.team and self.carrier is not None:
            hand = readings[self.carrier]
            if not self.followed and not active and quiet >= 6 and hand.gap >= 62:
                self.followed = True
                return True
        if version != 1 or self.carrier is not None:
            return False
        previous, self.previous = self.previous, readings
        for i, hand in enumerate(readings[: 2 if self.team else 1]):
            if not (28 <= hand.gap < 62 and hand.gap > hand.drive + 0.25):
                self.low[i] = None
                continue
            if self.low[i] is None or hand.z < self.low[i].z:
                self.low[i] = hand
            origin = self.low[i]
            if not active or previous is None or origin.z >= 60:
                continue
            dx = hand.x - origin.x
            velocity = hand.x - previous[i].x
            if (
                hand.z - origin.z >= 64
                and abs(dx) > 10
                and dx * velocity > 0
                and abs(velocity) > 0.35
                and abs(hand.gap - previous[i].gap) < 0.5
            ):
                self.carrier = i
                return True
        return False


def motion_vector(state: dict):
    return [
        value
        for prefix in ("", "right_")
        for value in (
            *(1000 * x for x in state[prefix + "eef"]),
            state[prefix + "opening_mm"],
        )
    ]


def solver_ns(state: dict):
    return state["first_solver_ns"]


def create(root: Path, key: str):
    if key not in SEEDS:
        raise ValueError("Unknown RoboTwin layout")
    _check_cpu()
    from ...shared.robotwin.control import Options
    from ...shared.robotwin.dual_env import DualTable
    from ...shared.robotwin.scene import SortingTable
    from ...shared.robotwin.transition import enable
    from .transfer import Transfer

    table = DualTable if key == "team" else SortingTable
    paced, _ = enable(table, Transfer)
    task = paced(SEEDS[key], root)
    task.runtime = Options(pacing="substep", feedback="ticks", ik="preflight")
    try:
        return Transfer(task, root, key)
    except BaseException:
        task.close_env()
        raise


def camera(root: Path):
    from .d435 import LiveCamera

    return LiveCamera(root)


def evaluate(root: Path) -> dict:
    """Only a complete physical and optical trace can be a success."""
    from .review import evaluate as review

    try:
        return review(Path(root))
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        return {"success": False, "checks": {"evidence": False}, "error": str(exc)}


def replay_samples(root: Path, samples: list[int]):
    _check_cpu()
    from .theater import render_samples

    yield from render_samples(root, samples)


def replay_frames(root: Path, steps: list[int]):
    for sample, image in replay_samples(root, [step * SUBSTEPS for step in steps]):
        yield sample // SUBSTEPS, image


__all__ = [
    "camera",
    "create",
    "evaluate",
    "motion_vector",
    "read_action",
    "replay_frames",
    "replay_samples",
    "sample_times",
    "solver_ns",
]
