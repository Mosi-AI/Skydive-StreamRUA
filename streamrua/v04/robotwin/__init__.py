"""Change the Destination. Native RoboTwin simulation, no hardware drivers."""

from __future__ import annotations

import os
from pathlib import Path

from .control import Options

# This changes a model instruction only. The parser, encoder, IK and drive
# functions receive the exact numbers the model chose, including decimals.
NUMERAL_HINT = (
    "Keep numeric output concise. Prefer whole millimeters, degrees and "
    "percentage points wherever sufficiently precise. Use decimals whenever needed."
)


def _numerals(value, *, dual_arm, revision):
    if value is None:
        value = os.getenv("STREAMRUA_ROBOTWIN_NUMERALS", "standard")
    if value not in ("standard", "compact"):
        raise ValueError("STREAMRUA_ROBOTWIN_NUMERALS must be standard or compact")
    if value == "compact" and (dual_arm or revision != 2):
        raise ValueError("Compact numerals require single-arm adapter revision 2")
    return value


def create(
    seed: int,
    run_dir: Path,
    *,
    revision: int = 2,
    rgbd: str | None = None,
    capture: str | None = None,
    dual_arm: bool = False,
    team: bool = False,
    numerals: str | None = None,
    pacing: str | None = None,
    feedback: str | None = None,
    ik: str | None = None,
    speech: str | None = None,
    pose6d: bool = False,
    velocity: str | None = None,
):
    """Settle a new episode once. Task and scorer inputs are deliberately absent."""
    if revision not in (1, 2):
        raise ValueError("Unknown RoboTwin adapter revision")
    if team and not dual_arm:
        raise ValueError("Team speech requires the dual-arm protocol")
    if dual_arm and revision != 2:
        raise ValueError("Dual-arm control requires adapter revision 2")
    if type(pose6d) is not bool or pose6d and revision != 2:
        raise ValueError("Explicit six-axis control requires adapter revision 2")
    numerals = _numerals(numerals, dual_arm=dual_arm, revision=revision)
    if speech is None:
        speech = os.getenv("STREAMRUA_ROBOTWIN_SPEECH", "standard")
    if speech not in ("standard", "plain"):
        raise ValueError("STREAMRUA_ROBOTWIN_SPEECH must be standard or plain")
    if velocity is None:
        velocity = os.getenv("STREAMRUA_ROBOTWIN_VELOCITY", "constant")
    if velocity not in ("constant", "balanced"):
        raise ValueError("STREAMRUA_ROBOTWIN_VELOCITY must be constant or balanced")
    balanced = velocity == "balanced"
    if (pose6d or balanced) and feedback is None:
        feedback = os.getenv("STREAMRUA_ROBOTWIN_FEEDBACK", "dense")
    runtime = Options.resolve(
        dual_arm=dual_arm or pose6d or balanced, pacing=pacing, feedback=feedback, ik=ik
    )
    if balanced and (runtime.feedback != "dense" or revision != 2):
        raise ValueError(
            "Balanced velocity requires dense feedback and adapter revision 2"
        )
    if rgbd is None:
        rgbd = os.getenv("STREAMRUA_ROBOTWIN_RGBD", "native")
    if rgbd not in ("native", "single"):
        raise ValueError("STREAMRUA_ROBOTWIN_RGBD must be native or single")
    if capture is None:
        capture = os.getenv("STREAMRUA_ROBOTWIN_CAPTURE", "live")
    if capture not in ("live", "demand"):
        raise ValueError("STREAMRUA_ROBOTWIN_CAPTURE must be live or demand")
    home = os.environ.get("ROBOTWIN_HOME")
    icd = Path(home or "") / "lvp/share/vulkan/icd.d/lvp_icd.x86_64.json"
    if (
        not home
        or not icd.is_file()
        or os.getenv("CUDA_VISIBLE_DEVICES") != ""
        or any(
            os.getenv(k) != str(icd) for k in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES")
        )
    ):
        raise RuntimeError("Source tools/v04_robotwin_env.sh before creating RoboTwin")
    from .environment import CheckedDestination, Destination
    from .scene import SortingTable

    scene = SortingTable
    driver = CheckedDestination if runtime.ik == "preflight" else Destination
    if dual_arm:
        from .dual_env import DualDestination, DualTable

        scene, driver = DualTable, DualDestination
    if pose6d:
        from .pose import DualPoseDestination, PoseDestination

        driver = DualPoseDestination if dual_arm else PoseDestination
    if balanced:
        from .transition import enable

        scene, driver = enable(scene, driver)
    task = scene(seed, run_dir)
    task.runtime = runtime
    try:
        env = driver(task, seed, run_dir, revision, rgbd)
        if balanced:
            env.info["velocity_profile"] = velocity
        if speech == "plain":
            from functools import partial

            from .plain import speaker

            env.speaker = partial(speaker, dual_arm=dual_arm)
            env.info["opening_speech"] = speech
        if numerals == "compact":
            env.info.update(
                numerals=numerals,
                sensor_protocol_revision=8 if pose6d else 5,
                sensor_protocol=env.info["sensor_protocol"] + " " + NUMERAL_HINT,
            )
        env.info["capture"] = capture
        env.info["pacing"] = runtime.pacing
        env.info["ik_validation"] = runtime.ik
        if runtime.feedback == "dense":
            from .feedback import schema

            env.info["joint_feedback"] = schema()
        if capture == "demand":
            from .recording import DemandWriter

            env.writer = DemandWriter
        return env
    except BaseException:
        task.close_env()
        raise


def evaluate(
    steps: list[dict],
    events: list[dict],
    reverse: bool,
    *,
    dual_arm=False,
    team=False,
    pose6d=False,
) -> dict:
    """Read a completed episode. This function never touches the simulator."""
    if pose6d and any(
        "tool_rpy_deg" not in row["state"]
        or dual_arm
        and "right_tool_rpy_deg" not in row["state"]
        for row in steps
    ):
        raise ValueError("Missing measured six-axis orientation")
    if dual_arm:
        from .dual_score import evaluate as evaluate_dual

        return evaluate_dual(steps, events, reverse, team=team)
    if team:
        raise ValueError("Team scoring requires two arms")
    from .score import assess

    return assess(steps, events, reverse)


__all__ = ["create", "evaluate"]
