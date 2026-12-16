"""CPU controller checks. No inference or scripted grasp demonstration."""

from __future__ import annotations

import json
import math
import os
from contextlib import closing
from unittest.mock import patch

import pytest

from streamrua.actions.base import Move, create


def test_requires_private_software_vulkan(tmp_path, monkeypatch):
    monkeypatch.setenv("VK_DRIVER_FILES", "")
    with pytest.raises(RuntimeError, match="robotwin_env"):
        create("robotwin", None, 0, tmp_path)


@pytest.mark.parametrize("yaw", [-180, -90, -17, 0, 33, 90, 180])
def test_pad_axis_is_signed_world_yaw(yaw):
    import numpy as np

    from streamrua.actions.robotwin import _hand_rotation

    rot = _hand_rotation(yaw)
    angle = math.radians(yaw)
    np.testing.assert_allclose(rot[:, 1], [math.cos(angle), math.sin(angle), 0])
    np.testing.assert_allclose(rot[:, 2], [0, 0, -1])
    assert np.linalg.det(rot) == pytest.approx(1)


def test_measurements_only_use_current_rgb_and_optical_depth():
    import numpy as np

    pytest.importorskip("cv2")
    from streamrua.actions.robotwin import _measure

    rgb = np.zeros((14, 16, 3), dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 800.0)
    k = np.diag([100.0, 100.0, 1.0])
    e = np.column_stack((np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, 1.6]))
    assert not _measure(rgb, depth, k, e, 0.74)
    rgb[3:9, 4:12] = [23, 170, 225]
    (region,) = _measure(rgb, depth, k, e, 0.74)
    assert "pixels (4,3)..(11,8)" in region
    assert "RGB [23, 170, 225]" in region
    assert "[36.0, -68.0, 60.0]..[92.0, -28.0, 60.0]" in region
    assert "rectangle XY mm" in region
    depth[:] = np.nan
    assert not _measure(rgb, depth, k, e, 0.74)


@pytest.fixture
def scene(tmp_path, monkeypatch):
    if not os.environ.get("ROBOTWIN_HOME"):
        pytest.skip("source tools/robotwin_env.sh to run the native CPU tests")
    from streamrua.bench.robotwin.environment import BlockLift
    from streamrua.bench.robotwin.task import LiftScene

    def forbidden(*args, **kwargs):
        raise AssertionError("Old grasp planner or controller reached")

    monkeypatch.setattr(BlockLift, "__init__", forbidden)
    for method in ("grasp_actions", "grasp_actor", "begin_motion", "begin_close"):
        monkeypatch.setattr(LiftScene, method, forbidden)
    with closing(create("robotwin", None, 0, tmp_path)) as env:
        yield env


def test_unmarked_native_rgbd_and_separate_scoring(scene):
    import numpy as np
    from sapien.physx import PhysxCpuSystem

    env = scene
    assert isinstance(env.task.scene.physx_system, PhysxCpuSystem)
    assert "llvmpipe" in env.info["render_device"].lower()
    assert env.info["native"] is True and env.info["hz"] == 10
    assert len(env.info["limits"]) == 3 and env.info["task"]
    assert set(env.instructions) == {"A", "B"}
    assert "green" in env.instructions["A"] and "red" in env.instructions["B"]
    initial = env.state()
    assert initial["action"] is None and initial["terminal"] is False and env.step == 0
    expected = env.task.get_obs()["observation"]["head_camera"]["rgb"]
    actor = env._evidence.actors["A"]
    with patch.object(type(actor), "get_pose", side_effect=AssertionError("Pose leak")):
        frame = env.frame()
        assert frame.mode == "RGB" and frame.size == (320, 240)
        np.testing.assert_array_equal(np.asarray(frame), expected)
        frame.paste((0, 0, 0), (0, 0, 320, 240))
        np.testing.assert_array_equal(np.asarray(env.image()), expected)
        text = env.observe()
        assert text.count("pixels (") == 2
        assert "Camera XYZ mm" in text and "Finger joints mm" in text
        assert (
            "MOVE " not in text and "green cube" not in text and "red cube" not in text
        )
        assert env.observe() == text
        env.start(Move(-160, -175, 165, 30, 75, 18))
        # Disable the evaluation consumer. No control or sensing path needs the actors.
        with patch.object(env._evidence, "sample"):
            assert env.tick() is False
            assert env.observe() != text
    assert initial["lift_ticks"] == {"A": 0, "B": 0}
    for key, pose in initial["objects"].items():
        assert len(pose) == 7 and pose[2] == pytest.approx(0.025, abs=0.001)
        assert initial["distances"][key] == pytest.approx(
            math.dist(pose[:2], initial["eef"][:2])
        )
        assert not env.score(key)["passed"]
    with pytest.raises(ValueError):
        env.score("unknown")
    json.dumps([env.info, env.state(), env.score("A")], allow_nan=False)


def test_interrupt_and_joint_commands_on_native_drives(scene):
    import numpy as np

    env = scene
    before = env.state()
    with pytest.raises(RuntimeError):
        env.tick()
    for invalid in (
        Move(9999, 0, 80, 0, 60, 10),
        Move(0, 0, 80, 181, 60, 10),
        Move(0, 0, 80, 0, float("nan"), 10),
        Move(0, 0, 80, 0, 60, 0),
    ):
        with pytest.raises(ValueError):
            env.start(invalid)
    assert before == env.state()
    env.start(Move(-240, -150, 175, -60, 100, 32))
    assert env.state() == before
    for _ in range(6):
        assert env.tick() is False
    interrupted = env.state()
    assert interrupted["eef"][0] < before["eef"][0]
    env.start(Move(-135, -160, 158, 40, 50, 24))
    assert env.state() == interrupted
    with patch.object(
        env.task, "take_dense_action", wraps=env.task.take_dense_action
    ) as drive:
        for tick in range(24):
            assert env.tick() is (tick == 23)
            state = env.state()
            action = state["action"]
            assert state["step"] == 7 + tick
            assert state["physics_steps"] == env.step * 25
            assert drive.call_count == tick + 1
            native = drive.call_args.args[0]
            assert native["left_arm"]["position"].shape == (25, 7)
            assert not native["right_arm"] and not native["right_gripper"]
            np.testing.assert_allclose(
                native["left_arm"]["position"][-1], action["q_target"]
            )
            np.testing.assert_allclose(
                native["left_arm"]["velocity"][-1], action["qd_target"]
            )
            np.testing.assert_allclose(
                native["left_gripper"]["result"], action["gripper_ramp"]
            )
            if tick == 0:
                np.testing.assert_allclose(action["q_start"], interrupted["qpos"][:7])
    assert state["yaw"] == pytest.approx(40, abs=2)
    assert state["opening_mm"] == pytest.approx(40, abs=5)
    assert state["eef"][0] > before["eef"][0]
    assert state["eef"][2] == pytest.approx(0.158, abs=0.012)
    for joint, _, _ in env.task.robot.left_gripper:
        assert joint.get_drive_target()[0] == pytest.approx(0.020, abs=1e-6)
    with pytest.raises(RuntimeError):
        env.tick()
    env.start(Move(-135, -160, 158, -35, 95, 24))
    for tick in range(24):
        assert env.tick() is (tick == 23)
    end = env.state()
    assert end["yaw"] == pytest.approx(-35, abs=2)
    assert end["opening_mm"] > 70
    assert not env.score("A")["passed"] and not env.score("B")["passed"]
    assert all(not val for val in env._evidence.touches.values())
    assert state["step"] == 30
    json.dumps(end, allow_nan=False)
