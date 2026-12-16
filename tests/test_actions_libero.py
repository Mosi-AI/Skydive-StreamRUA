"""Numeric actions, camera isolation and native Panda actuator checks on CPU."""

import json
import math
import os
from contextlib import closing
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from streamrua.actions.base import Move
from streamrua.actions.libero import _down, _measure, _progress, _Segment, _yaw, create
from streamrua.physics import HZ, SETTLE


@pytest.mark.parametrize("yaw", [-180, -90, -12.5, 0, 42, 90, 180])
def test_closing_axis_in_world(yaw):
    rot = _down(yaw)
    a = math.radians(yaw)
    np.testing.assert_allclose(rot[:, 0], [math.cos(a), math.sin(a), 0])
    np.testing.assert_allclose(rot[:, 2], [0, 0, -1])
    assert np.linalg.det(rot) == pytest.approx(1.0)
    assert _yaw(rot) == pytest.approx(yaw)


def test_one_segment_uses_pose_and_motor_drive():
    p = np.array([0.0, 0.0, 0.25])
    rot = _down(179)
    travel = _Segment(Move(12, -7, 242, -179, 25, 1), p, rot, 75)
    action = travel.command(p, rot, 75, 12.5)
    assert travel.turn == pytest.approx(2.0)
    assert len(action) == 7 and max(map(abs, action)) <= 1
    assert action[0] > 0 and action[1] < 0 and action[2] < 0
    assert action[5] > 0 and action[6] == 1
    assert travel.command(p, rot, 25, 12.5)[6] == 0
    assert travel.command(p, rot, 0, 12.5)[6] == -1
    samples = [_progress(t / 120) for t in range(121)]
    assert samples[0] == 0 and samples[-1] == 1 and min(np.diff(samples)) > 0


def test_patch_readings_use_only_visible_rgb_and_depth():
    points = np.zeros((26, 50, 3))
    color = np.zeros(points.shape, dtype=np.uint8)
    points[3:13, 6:17] = [0.009, -0.003, 0.032]
    points[10:20, 25:34] = [0.015, 0.017, 0.051]
    color[3:13, 6:17] = [17, 91, 202]
    points[0, 0] = [0, 0, 0.15]  # isolated noise
    shot = SimpleNamespace(cloud=lambda: points, color=color)
    a, b = _measure(shot).splitlines()
    assert "uv=(6,3)-(16,12)" in a and "rgb=[17, 91, 202]" in a
    assert "top=(9,-3,32)" in a and "top=(15,17,51)" in b
    points.fill(0)
    assert _measure(shot) == ""


def _finish(env, move):
    before = env.step
    env.start(move)
    for tick in range(1, move.ticks + 1):
        assert env.tick() is (tick == move.ticks)
        state = env.state()
        assert state["step"] == env.step == before + tick
        assert state["sim_step"] == env.step + SETTLE
        assert not state["terminal"]
        assert len(state["action"]) == 7 and max(map(abs, state["action"])) <= 1
    with pytest.raises(RuntimeError):
        env.tick()
    assert env.step == before + move.ticks
    return state


@pytest.mark.skipif(
    os.getenv("MUJOCO_GL") != "osmesa" or not os.getenv("LIBERO_CONFIG_PATH"),
    reason="Source tools/libero_env.sh for CPU LIBERO integration",
)
def test_native_unmarked_numeric_handover(tmp_path, monkeypatch):
    with closing(create(0, tmp_path)) as env:
        first = env.state()
        assert env.step == first["step"] == 0 and first["action"] is None
        assert env.info["hz"] == HZ and env.info["native"]
        assert env.info["task"] and env.info["grip_drive_increment_pct"] == 12.5
        assert set(env.instructions) == set(first["objects"]) == {"A", "B"}
        assert "juice" in env.instructions["A"] and "milk" in env.instructions["B"]
        json.dumps([env.info, env.instructions, first, env.score("B")], allow_nan=False)
        raw = env._world.camera().tobytes()
        assert env.frame().mode == env.image().mode == "RGB"
        assert env.image().tobytes() == env.frame().tobytes() == raw
        assert sha256(raw).hexdigest() == env.info["camera"]["rgb"]
        env.start(Move(80, -75, 250, 90, 100, 46))
        for _ in range(7):
            assert not env.tick()
        with pytest.raises(ValueError):
            env.start(Move(0, 0, 200, 181, 50, 1))
        assert not env.tick()
        assert env.step == 8 and env.state()["eef"][0] > first["eef"][0]
        frozen = env.future_image()
        frame = env._world.camera().tobytes()
        assert frame != raw
        with monkeypatch.context() as patch:

            def no_truth(*args):
                pytest.fail("Model input or motor command read object truth")

            for name in ("pos", "contacts", "state", "candidates"):
                patch.setattr(env._world, name, no_truth)
            patch.setattr(env, "_key", None)
            patch.setattr(env, "_row", None)
            patch.setattr(env, "_record", lambda action: None)
            text = env.observe().lower()
            assert "milk" not in text and "juice" not in text and "basket" not in text
            assert all(
                token in text
                for token in ("tick 8", "mm", "focal", "uv=", "rgb=", "top=")
            )
            assert env.image().tobytes() == env._exposure().color.tobytes() == frame
            env.start(Move(-95, 55, 260, 0, 50, 40))
            assert not env.tick()
        # Interrupt the old segment. Target a free-space pose for motor tests.
        for i in range(39):
            assert env.tick() is (i == 38)
        assert env.step == 48
        for angle, opening in ((0, 50), (60, 75)):
            move = Move(-95, 55, 260, angle, opening, 32)
            state = _finish(env, move)
            left, right = (env._world.sim.data.get_geom_xpos(n) for n in env._pads)
            axis = right - left
            actual = math.degrees(math.atan2(axis[1], axis[0]))
            assert math.remainder(actual - angle, 180) == pytest.approx(0, abs=2)
            assert state["yaw"] == pytest.approx(angle, abs=2)
            assert state["width"] * 1000 == pytest.approx(0.8 * opening, abs=4)
            assert math.dist(state["eef"], [-0.095, 0.055, 0.26]) < 0.009
            np.testing.assert_allclose(state["eef"], (left + right) / 2)
            for key, obj in state["objects"].items():
                assert state["distances"][key] == pytest.approx(
                    math.dist(obj["pos"][:2], state["eef"][:2])
                )
                assert not env.score(key)["passed"]
        assert env.frame().tobytes() != frame
    assert frozen().tobytes() == frame
