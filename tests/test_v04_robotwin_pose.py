"""Six-axis transport and IK preflight tests. No generated test pose is actuated."""

from contextlib import closing
from dataclasses import replace
import hashlib
import os

import pytest

from streamrua.v04.pose6 import PoseMove, types_for
from streamrua.v04.robotwin.dual_pose import DualPoseMove, DualPoseProgram


LIMITS = ((-500, 500), (-350, 300), (0, 450))


def test_wrapped_orientation_and_unfinished_pose_do_not_inflate_errors():
    import math

    pytest.importorskip("scipy.spatial")
    from scipy.spatial.transform import Rotation
    from tools.v04_robotwin_orientation import errors, summarize, tilt

    assert tilt(0, 0) == 0
    assert tilt(180, 0) == 180
    assert tilt(180, 180) == 0
    q = Rotation.from_euler("xyz", [20, -30, 180], degrees=True)
    down = Rotation.from_matrix([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    x, y, z, w = (q * down).as_quat()
    target = PoseMove(0, 0, 0, 20, -30, -180, 0, 1)
    result = errors(target, [0.001, 0, 0], [-w, -x, -y, -z])
    assert result["angle_error_deg"] == 0 and result["position_error_mm"] == 1
    assert math.isclose(result["target_tilt_deg"], result["measured_tilt_deg"])
    summary = summarize(
        [
            dict(result, completed=True),
            dict(result, completed=False, angle_error_deg=42),
        ]
    )
    assert summary["completed_arm_targets"] == 1 and summary["addressed_arms"] == 2
    assert summary["median_endpoint_angle_error_deg"] == 0


def test_dual_parser_keeps_roll_pitch_and_yaw_for_both_selected_arms():
    text = "MOVE6 LR 0 0 0 1 2 3 4 0 0 0 5 6 7 8 10"
    parser = DualPoseProgram(LIMITS)
    assert not list(parser.feed(text[:-1]))
    completed = list(parser.feed(text[-1:] + "\nOBSERVE", final=True))
    line, pair = completed[0]
    assert line == text and completed[1] == ("OBSERVE", None)
    assert pair.left == PoseMove(0, 0, 0, 1, 2, 3, 4, 10)
    assert pair.right == PoseMove(0, 0, 0, 5, 6, 7, 8, 10)
    assert DualPoseMove.parse("MOVE6 R 0 0 0 5 6 7 8 10", LIMITS).left is None
    with pytest.raises(ValueError):
        replace(pair, right=replace(pair.right, ticks=1)).validate(LIMITS)
    for changed in (
        text.replace("LR", "RL"),
        text.replace("LR", "R"),
        text.replace(" 1 2 ", " "),
        text.replace(" 7 ", " 181 "),
        text.replace(" 5 ", " nan "),
        text.replace(" 2 ", "\n2 "),
        text.replace("MOVE6", "MOVE"),
    ):
        with pytest.raises(ValueError):
            DualPoseMove.parse(changed, LIMITS)


@pytest.mark.parametrize("dual", [False, True])
def test_full_pose_survives_native_ik_round_trip_without_actuation(tmp_path, dual):
    if not os.getenv("ROBOTWIN_HOME") or not os.getenv("VK_DRIVER_FILES"):
        pytest.skip("Source tools/v04_robotwin_env.sh for native CPU preflight")
    import numpy as np
    from scipy.spatial.transform import Rotation
    from streamrua.actions.robotwin import _PAD_M, _hand_rotation
    from streamrua.v04.perception import View, format_prompt
    from streamrua.v04.pose6 import ORIENTATION
    from streamrua.v04.robotwin import create
    from streamrua.v04.robotwin.pose import angles, goal
    from tools.v04_robotwin_boundary import PROTOCOL

    with closing(create(0, tmp_path, pose6d=True, dual_arm=dual)) as env:
        config = {"scene": "robotwin", "pose6d": True, "dual_arm": dual}
        assert types_for(config, env.info)[1] is env.program
        assert env.info["ik_validation"] == "preflight"
        assert "roll" in env.proprioception() and "pitch" in env.proprioception()
        for compact, steer in ((False, False), (True, False), (True, True)):
            prompt = format_prompt(
                hz=env.info["hz"],
                limits=env.info["limits"],
                protocol=env.info["sensor_protocol"],
                syntax=env.info["move_syntax"],
                conversation=[],
                current=View(1, 0, None, env.proprioception()),
                first=None,
                motion="No motion has started.",
                error="",
                compact=compact,
                steer=steer,
            )
            assert env.info["move_syntax"] in prompt and ORIENTATION in prompt
            assert not any(
                fragment in prompt
                for fragment in (
                    "Tool points down.",
                    "MOVE ",
                    "jade",
                    "red block",
                    "left box",
                    "right box",
                    "impulses_",
                    "bin_left",
                    "bin_right",
                )
            )
        assert (
            hashlib.sha256(env.info["sensor_protocol"].encode()).hexdigest()
            == PROTOCOL[env.info["sensor_protocol_revision"]]
        )
        baseline = env.state()
        # Validate two orientation perturbations at the measured reset position.
        # This populates only the scratch IK buffer. There is no physical tick.
        arms = env.arms if dual else [env]
        targets = []
        for arm in arms:
            xyz, _ = arm._tcp()
            r, p, y = angles(arm)
            target = PoseMove(*(xyz * 1000).tolist(), r + 2, p - 3, y + 4, 50, 4)
            targets.append(target)
            assert np.allclose(
                goal(replace(target, roll=0, pitch=0)).as_matrix(),
                _hand_rotation(target.yaw),
            )
        command = DualPoseMove(*targets, 4) if dual else targets[0]
        env.start(command)
        pending = env._remaining
        assert len(pending) == 4
        for i, (arm, target) in enumerate(zip(arms, targets, strict=True)):
            task = arm.task
            end = pending[0][i] if dual else pending[0]
            q = task.arm.qpos.astype(float)
            q[:7] = end.target
            task.pin.compute_forward_kinematics(q)
            hand = task.arm.pose * task.pin.get_link_pose(task.hand.index)
            rotation = Rotation.from_quat(np.roll(hand.q, -1))
            point = hand.p + _PAD_M * rotation.as_matrix()[:, 2]
            point[2] -= arm._table_z
            assert (
                np.linalg.norm(point - np.array([target.x, target.y, target.z]) / 1000)
                < 4e-6
            )
            assert (rotation.inv() * goal(target)).magnitude() < 4e-6
        # Fail the last selected arm. No candidate may replace an accepted line.
        bad = replace(targets[-1], x=-500 if dual else 500, y=300, z=450)
        with pytest.raises(ValueError, match="Unreachable"):
            env.start(replace(command, right=bad) if dual else bad)
        assert env._remaining is pending and env.state() == baseline
        assert not (tmp_path / "physics-clock.jsonl").read_bytes()
