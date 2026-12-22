"""RoboTwin release layouts and entry points. No simulator is loaded on import."""

from __future__ import annotations

import os
from contextlib import ExitStack, closing
from dataclasses import dataclass
from math import isclose, pi, sqrt
from pathlib import Path

from .feedback import JOINTS, SUBSTEPS

# Scale only the rotary joints. Maintaining D/sqrt(K) preserves the nominal
# damping ratio for fixed inertia. No gains change when a command is interrupted.
CONTROLLERS = {"upstream": 1.0, "balanced": 1.5}


def _controller(arms, name):
    """Commission the native drives once, after the unmodified settled reset."""
    k_scale = CONTROLLERS[name]
    d_scale = sqrt(k_scale)
    record = {
        "name": name,
        "applied": "after settled reset, before first control step",
        "arm_stiffness_scale": k_scale,
        "arm_damping_scale": d_scale,
        "joints": list(JOINTS),
        "columns": ["stiffness", "damping", "force_limit", "mode"],
        "units": {
            "arm": ["N m/rad", "N m s/rad", "N m", None],
            "finger": ["N/m", "N s/m", "N", None],
        },
        "drives": {},
    }
    for arm in arms:
        joints = arm.task.arm.get_active_joints()
        if tuple(j.name for j in joints) != JOINTS:
            raise ValueError("Unexpected Panda drive order")
        bank = record["drives"][arm.side] = []
        for i, joint in enumerate(joints):
            k, d = joint.get_stiffness(), joint.get_damping()
            limit, mode = joint.get_force_limit(), joint.get_drive_mode()
            if i < 7 and k_scale != 1:
                k, d = k * k_scale, d * d_scale
                joint.set_drive_properties(k, d, limit, mode)
            actual = joint.get_stiffness(), joint.get_damping()
            if not (
                isclose(actual[0], k, rel_tol=1e-6)
                and isclose(actual[1], d, rel_tol=1e-6)
                and joint.get_force_limit() == limit
                and joint.get_drive_mode() == mode
            ):
                raise RuntimeError(f"Drive setup failed on {arm.side} {joint.name}")
            bank.append([*actual, limit, mode])
    return record


@dataclass(frozen=True)
class Layout:
    folder: str
    model: int | None
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    orientation: tuple[float, float, float, float]
    yaw_range: float = 0
    exclude_center: float = 0


# Pinned native assets and the pose distributions of lift_pot / handover_mic.
# A fixed model variant replaces the original draw among several asset files.
LAYOUTS = {
    "t1": Layout(
        "060_kitchenpot/100015", None, (-0.05, 0.05), (-0.05, 0.05),
        (0.704141, 0, 0, 0.71006), yaw_range=pi / 8,
    ),
    "t2": Layout(
        "018_microphone", 0, (-0.2, 0.2), (-0.05, 0),
        (0.707, 0.707, 0, 0), exclude_center=0.15,
    ),
}


def bind(
    case: str, root: Path, seed: int, stack: ExitStack, *, controller: str | None = None
):
    """Build one scene. Neither user turns nor changes of plan call reset."""
    layout = LAYOUTS[case]
    if controller is None:
        controller = os.getenv("STREAMRUA_ROBOTWIN_CONTROLLER", "upstream")
    if controller not in CONTROLLERS:
        raise ValueError("STREAMRUA_ROBOTWIN_CONTROLLER must be upstream or balanced")
    from .adapter import _check_cpu

    _check_cpu()
    from ...shared.robotwin.control import Options
    from ...shared.robotwin.transition import enable
    from .d435 import LiveCamera
    from .station import Station, Table
    from .vision import surfaces

    paced, _ = enable(Table, Station)
    task = paced(layout, seed, root)
    task.runtime = Options(pacing="substep", feedback="ticks", ik="preflight")
    try:
        env = Station(task, root, seed)
    except BaseException:
        task.close_env()
        raise
    stack.enter_context(closing(env))
    env.info["arm_controller"] = _controller(env.arms, controller)
    camera = stack.enter_context(
        closing(LiveCamera(root, describe=surfaces, refresh_at_reset=True))
    )
    return env, camera, None


def sample_times(root: Path) -> list[int]:
    """Monotonic ns at the settled reset and at every actual 250 Hz substep."""
    from .telemetry import clock

    return clock(root)


def render_samples(root: Path, indices: list[int], view: str = "wide"):
    from .adapter import _check_cpu

    _check_cpu()
    from .studio import native_frames

    yield from native_frames(root, indices, view)


def render(root: Path, steps: list[int], view: str = "wide"):
    for sample, frame in render_samples(root, [i * SUBSTEPS for i in steps], view):
        yield sample // SUBSTEPS, frame


def score(case: str, root: Path) -> dict:
    """Read closed records only. No rendering, robot or language model required."""
    from .assessment import evaluate

    return evaluate(case, root)
