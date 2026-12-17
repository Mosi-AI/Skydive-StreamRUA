"""Compare explicit MOVE6 angles to native wrist measurements after execution."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from streamrua.bench.audit import require
from streamrua.v04.audit import read, rows
from streamrua.v04.pose6 import PoseMove
from streamrua.v04.robotwin.dual_pose import DualPoseMove
from tools.v04_robotwin_report import median


def tilt(roll, pitch):
    """Angle in degrees between the commanded tool axis and vertical down."""
    z = math.cos(math.radians(roll)) * math.cos(math.radians(pitch))
    return math.degrees(math.acos(max(-1, min(1, z))))


def errors(target, xyz, wxyz):
    """Compare rotations on SO(3), without subtracting wrapped Euler angles."""
    from scipy.spatial.transform import Rotation

    w, x, y, z = wxyz
    measured = Rotation.from_quat([x, y, z, w])
    roll, pitch, yaw = target.roll, target.pitch, target.yaw
    down = Rotation.from_matrix([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    expected = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True) * down
    axis = measured.apply([0, 0, 1])
    return {
        "target_tilt_deg": round(tilt(roll, pitch), 6),
        "measured_tilt_deg": round(
            math.degrees(math.atan2(math.hypot(*axis[:2]), -axis[2])), 6
        ),
        "angle_error_deg": round(
            math.degrees((expected.inv() * measured).magnitude()), 6
        ),
        "position_error_mm": round(
            math.dist([target.x, target.y, target.z], [1000 * v for v in xyz]), 6
        ),
    }


def measure(root, feedback):
    from streamrua.v04.robotwin.feedback import ARMS, load

    env, config = (read(root / f"{key}.json") for key in ("environment", "config"))
    require(
        config.get("pose6d")
        and env.get("pose6d")
        and feedback["original_feedback"]
        and feedback["episode"] == root.name,
        "Expected a recorded six-axis run",
    )
    dual = config.get("dual_arm", False)
    steps = rows(root / "steps.jsonl")
    commands = [e for e in rows(root / "events.jsonl") if e["kind"] == "start"]
    measured = load(root, len(steps) - 1)
    active = defaultdict(list)
    for n, row in enumerate(steps[1:], 1):
        if not row["hold"]:
            active[row["seq"], row["index"]].append(n)
    require(
        len(commands) == len(active) == feedback["starts"], "Missing six-axis start"
    )
    output = []
    for entry in commands:
        line = entry["line"]
        ticks = active[entry["seq"], entry["index"]]
        start, end = ticks[0], ticks[-1]
        require(
            start == entry["step"] + 1
            and ticks == list(range(start, end + 1))
            and all(steps[i]["line"] == line for i in ticks),
            "Nonconsecutive MOVE6 drives",
        )
        if dual:
            pair = DualPoseMove.parse(line, env["limits"])
            targets = pair.left, pair.right
        else:
            targets = (PoseMove.parse(line, env["limits"]), None)
        for arm, target in enumerate(targets):
            if target is None:
                continue
            completed = steps[end]["done"]
            require(completed is (target.ticks == len(ticks)), "Changed pose duration")
            sample = measured["tool"][end * 25, arm]
            row = errors(target, sample[:3], sample[3:])
            # When preempted, the target was deliberately never reached.
            # Keep the last measured tilt but exclude endpoint error statistics.
            if not completed:
                row["angle_error_deg"] = row["position_error_mm"] = None
            output.append(
                {
                    "seq": entry["seq"],
                    "index": entry["index"],
                    "version": entry["version"],
                    "line": line,
                    "arm": ARMS[arm],
                    "control_interval_inclusive": [start, end],
                    "completed": completed,
                    **row,
                }
            )
    return {"starts": len(commands), "arm_targets": output, **summarize(output)}


def summarize(targets):
    completed = [t for t in targets if t["completed"]]
    return {
        "addressed_arms": len(targets),
        "completed_arm_targets": len(completed),
        "commanded_tilt_over_one_degree": sum(
            t["target_tilt_deg"] > 1 for t in targets
        ),
        "completed_tilt_over_one_degree": sum(
            t["target_tilt_deg"] > 1 for t in completed
        ),
        "measured_and_commanded_tilt_over_one_degree": sum(
            min(t["target_tilt_deg"], t["measured_tilt_deg"]) > 1 for t in completed
        ),
        "median_endpoint_angle_error_deg": median(
            t["angle_error_deg"] for t in completed
        ),
        "median_endpoint_position_error_mm": median(
            t["position_error_mm"] for t in completed
        ),
    }


def main():
    from tools.v04_robotwin_feedback import inspect

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    args = p.parse_args()
    result = measure(args.episode, inspect(args.episode))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
