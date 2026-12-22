"""CPU checks of isolated interfaces. No Isaac process, policy or scene rollout."""

from __future__ import annotations

import io
import json
import math
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import Mock, patch

import numpy as np
import pytest

from streamrua.actions.isaac_audit import _ARM, _forward
from streamrua.shared.dojo import pose
from streamrua.shared.dojo.layout import FILM_VIEWS, spectator
from streamrua.shared.dojo.scene import film_pixel
from streamrua.shared.pose6 import PoseMove
from streamrua.v05.dojo.adapter import INSTRUCTIONS, Adapter, create
from streamrua.v05.dojo.cues import Cues, Reading
from streamrua.v05.dojo.motion import JointMove, joint_segment, parse
from streamrua.v05.dojo.physical import _rotated
from streamrua.v05.dojo.socket import connect, seal
from streamrua.v05.dojo.view import NAME, SIZE, TRIPOD, register, verify

LINE = "MOVEJ6 140 -180 145 8 -14 7 65 50"


def test_benchmark_x5_motion_requires_one_numeric_command():
    from streamrua.bench.robodojo.control import Motion

    link = [0.3, -0.45, 0.8655, 1, 0, 0, 0]
    q = np.zeros(6)
    for invalid in ("APPROACH A", "GRASP B", "LIFT A", "MOVE 140 -180 145 45 35 1"):
        with pytest.raises(ValueError):
            Motion.plan(invalid, link, q, 0.044)
    move = Motion.plan("MOVE 140 -180 145 45 35 50", link, q, 0.044)
    for _ in range(50):
        assert not move.done
        target = move.advance()
    assert move.done
    point, _, closing = _forward(target[:6], 0.0)
    np.testing.assert_allclose(point, [0.14, -0.18, 0.145], atol=0.0001)
    np.testing.assert_allclose(closing[:2], np.sqrt(0.5), atol=0.0001)
    np.testing.assert_allclose(target[6:], 0.044 * 0.35)
    with pytest.raises(RuntimeError):
        move.advance()


def test_benchmark_native_moves_do_not_depend_on_scoring_or_scene_identity(tmp_path):
    from streamrua.actions.dojo_isaac import _LAYOUT
    from streamrua.bench.robodojo.isaac import NativePickup
    from streamrua.bench.robodojo.isaac_protocol import check_action

    actions = []
    for swap in (False, True):
        target = "shampoo" if swap else "car"
        objects = {f"item_{n}": [0, 0, 0] for n in range(9)}
        objects.update(car_0=[int(swap), 1, 0], shampoo_0=[1, int(swap), 0])
        joint = {f"{side}_arm_joint_state": [0.0] * 6 for side in ("left", "right")}
        joint.update(left_ee_joint_state=[1], right_ee_joint_state=[0.6])
        obs = {
            "layout_sha256": _LAYOUT,
            "arms": {
                "right": [0.3, -0.45, 0.8655, math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
            },
            "joint_action": joint,
            "objects": objects,
            "target": target + "_0",
            "terminal": False,
            "success": False,
        }
        with patch("streamrua.bench.robodojo.isaac.Connection") as connection:
            client = connection.return_value
            client.request.side_effect = [
                (dict(obs, step=i, sim_steps=10 * i, dispatcher_time=i), b"")
                for i in range(3)
            ]
            robot = NativePickup(0, tmp_path, swap_labels=swap, score_target=target)
            try:
                client.request.assert_called_once_with("reset", score_target=target)
                assert robot.score("B")["object"] == target
                robot.start("MOVE 140 -180 145 45 35 50")
                plan = robot._segment
                with pytest.raises(ValueError):
                    robot.start("GRASP B")
                assert robot._segment is plan and not robot.tick()
                action = client.request.call_args.args[1]
                check_action(action)
                assert not client.request.call_args.kwargs
                robot.hold()
                client.request.assert_called_with("step", action)
                actions.append(plan)
            finally:
                robot.close()
    for first, second in zip(*actions, strict=True):
        np.testing.assert_array_equal(first, second)


def test_operator_film_matches_speech_axes_and_preserves_legacy_views():
    original = FILM_VIEWS.copy()
    with register(FILM_VIEWS):
        tripod = spectator(*FILM_VIEWS[NAME])
        with pytest.raises(RuntimeError), register(FILM_VIEWS):
            pass
    assert FILM_VIEWS == original
    rotation = np.array([_rotated(tripod["ori"], v) for v in np.eye(3)]).T
    extrinsic = np.eye(4)
    extrinsic[:3, :3], extrinsic[:3, 3] = rotation, tripod["pos"]
    focal = 1603.4359341445956
    camera = {
        "size": list(SIZE),
        "intrinsic_matrix": [[focal, 0, 960], [0, focal, 540], [0, 0, 1]],
        "extrinsic_matrix": extrinsic.astype(np.float32).tolist(),
    }
    verify(camera)
    aim = np.array(TRIPOD[1]) - [0, 0, 0.765]
    np.testing.assert_allclose(film_pixel(camera, aim), [960, 540], atol=0.001)
    assert film_pixel(camera, aim + [0.2, 0, 0])[0] > 960
    assert film_pixel(camera, aim - [0, 0.2, 0])[1] > 540
    for edited in (
        dict(camera, size=[1280, 720]),
        dict(camera, intrinsic_matrix=[[1, 0, 960], [0, 1, 540], [0, 0, 1]]),
        dict(camera, extrinsic_matrix=extrinsic.T.tolist()),
    ):
        with pytest.raises(ValueError):
            verify(edited)


def test_two_strict_path_types_and_no_numeric_defaults():
    assert type(parse(LINE)) is JointMove
    assert type(parse(LINE.replace("J", ""))) is PoseMove
    for bad in (
        LINE[:-3],
        LINE + "\nEND",
        LINE.replace(" 65 ", " 101 "),
        LINE.replace(" 7 ", " inf "),
        LINE.replace("145", "351"),
        LINE.replace("MOVEJ6", "movej6"),
        LINE.replace(" 8 ", " "),
        LINE.replace("-14", "-181"),
        LINE.replace("50", "12.0"),
        LINE.replace("50", "0"),
        "MOVE6 40 -35 44 0 2 0 50 7 extra",
    ):
        with pytest.raises(ValueError):
            parse(bad)
    for term in ("shampoo", "toy", "car_", "undo", "洗发水", "toy car", "resume"):
        assert term not in INSTRUCTIONS.lower()


def test_model_path_choice_required_to_unwind_wrist():
    q = [0.0] * 6
    bias = 0.00025
    command = parse(LINE)
    with pytest.raises(ValueError, match="joint step"):
        pose.segment(parse(LINE.replace("J", "")), q, 0.6, bias)
    path, grip = joint_segment(command, q, 0.6, bias)
    point, direction, closing = _forward(path[-1], bias)
    expected = pose.orientation(8, -14, 7)
    np.testing.assert_allclose(point, (0.14, -0.18, 0.145), atol=1e-10, rtol=0)
    np.testing.assert_allclose(direction, expected[:, 0], atol=1e-9, rtol=0)
    np.testing.assert_allclose(closing, expected[:, 1], atol=1e-9, rtol=0)
    assert len(path) == len(grip) == 50
    for i, (sample, jaw) in enumerate(zip(path, grip), 1):
        t = i / 50
        u = t * t * (3 - 2 * t)
        np.testing.assert_allclose(sample, u * path[-1], atol=1e-15)
        assert math.isclose(jaw, 0.6 + u * ((10 + 44 * 0.65) / 54 - 0.6))


def test_rejected_path_is_atomic_and_interruption_preserves_drive():
    client = Adapter.__new__(Adapter)
    client.pose6d = True
    client._feedback = {"terminal": False, "joint_action": {_ARM: [0.0] * 6}}
    client._root_bias, client._drive = 0.00025, 0.6
    client._action = {"original": 0.6}
    client.start(parse(LINE))
    original = client._segment
    client._age = 13
    for invalid in (LINE.replace("J", ""), LINE[:-2] + "1"):
        with pytest.raises(ValueError):
            client.start(parse(invalid))
        assert client._segment is original and client._age == 13
    client.interrupt()
    assert client._segment is None
    with pytest.raises(RuntimeError):
        client.tick()
    client._advance = Mock()
    client.hold()
    client._advance.assert_called_once_with({"original": 0.6})


def test_external_speaker_uses_encoders_and_has_no_object_inputs():
    cue = Cues()
    low = Reading(50, 21, 33)
    up = Reading(7, 141, 34)
    opened = Reading(50, 28, 88)
    assert not cue.ready(1, 0, True, low)
    assert not cue.ready(1, 0, True, Reading(23, 141, 34))
    assert not cue.ready(1, 2, False, up)
    assert cue.ready(1, 0, True, up)
    assert not cue.ready(1, 0, True, up)
    assert not cue.ready(2, 9, False, up)
    assert not cue.ready(2, 0, True, opened)
    assert cue.ready(2, 5, False, Reading(0, 130, 88))
    assert not cue.ready(3, 0, True, Reading(-110, 21, 83))
    assert not cue.ready(3, 0, True, Reading(-110, 120, 82))
    assert cue.ready(3, 4, False, Reading(-110, 120, 82))
    assert not cue.ready(4, 7, False, Reading(0, 120, 88))
    assert cue.ready(4, 6, False, opened)
    assert not cue.ready(5, 30, False, opened)


def packet():
    return {
        "joint_action": {s + "_arm_joint_state": [0.0] * 6 for s in ("left", "right")},
        "fingers": {s: [0.044, 0.044] for s in ("left", "right")},
    }


def test_depth_archival_keeps_identical_plane_after_next_packet(tmp_path):
    client = Adapter.__new__(Adapter)
    client._connection = Mock()
    client._cleanup = ExitStack()
    client._feedback = {
        **packet(),
        "head": {"intrinsic_matrix": np.eye(3).tolist()},
        "arms": {"right": [0.0] * 7},
    }
    client._rgb, client._drive, client.step = b"ready", 1, 24
    depth = np.arange(640 * 480, dtype="<f4").reshape(480, 640)
    depth[1, 1] = np.nan
    client._depth = depth.tobytes()
    client._observation = None
    client._saves = []
    client._encoder = ThreadPoolExecutor(1)
    client.run_dir = tmp_path
    (tmp_path / "depth").mkdir()
    client.proprioception = lambda: "encoder"
    with patch(
        "streamrua.v05.dojo.adapter.describe", return_value="encoder\nsurfaces"
    ) as read:
        assert client.observe() == client.observe() == "surfaces"
        read.assert_called_once()
        assert read.call_args.args[-1].tobytes() == depth.tobytes()
    client.step += 1
    client._depth = bytes(len(client._depth))
    client.close()
    recorded = np.load(tmp_path / "depth/step-0024.npy", allow_pickle=False)
    assert recorded.dtype == depth.dtype and recorded.shape == depth.shape
    assert recorded.tobytes() == depth.tobytes()
    assert not (tmp_path / "depth/step-0025.npy").exists()


def test_camera_cadence_guard_and_encoder_motion():
    client = Adapter.__new__(Adapter)
    client._rgb, client._film = None, None
    client.step, client._last_drive = 16, 10
    client._last_q, client._last_slides = [0.0] * 12, [0.044] * 4
    client._feedback, client._last_host = packet(), 10
    assert client._due() and not client.film_due()
    client.step += 1
    with patch("time.monotonic_ns", return_value=399_999_999):
        assert not client._due()
        client._feedback["joint_action"][_ARM][0] += 0.001
        assert client._due()
        client._feedback = packet()
        client._feedback["fingers"]["right"][1] -= 0.0005
        assert client._due()
    client._feedback = packet()
    with patch("time.monotonic_ns", return_value=400_000_010):
        assert client._due()


def test_sample_retains_solver_times_even_after_state_capture():
    client = Adapter.__new__(Adapter)
    client._receipts = io.StringIO()
    client._clock, client.step, client._last_exposure = 100, 7, 1.0
    profile = {"physics": 34, "observation": 55, "encoder_samples": list(range(10))}
    msg = {
        **packet(),
        "step": 7,
        "sim_steps": 170,
        "film": {},
        "substep_joints": [{}] * 10,
        "profile_ns": profile,
        "dispatcher_time": None,
        "evidence": {"sensitive": True},
    }
    client._record((msg.copy(), None, None, None))
    sample = dict(
        msg, dispatcher_time=2.0, profile_ns={"physics": 0, "observation": 89}
    )
    client._record((sample.copy(), b"rgb", b"depth", b"film"))
    assert client._feedback["profile_ns"] == dict(profile, camera=89)
    assert "evidence" not in client._feedback
    assert client._evidence == {"sensitive": True}
    assert client.film_due()
    assert json.loads(client._receipts.getvalue())["camera_ns"] == 89
    with pytest.raises(RuntimeError, match="Duplicate"):
        client._record((sample.copy(), b"rgb", b"depth", b"film"))


def test_no_accidental_reset_of_an_existing_worker(tmp_path, monkeypatch):
    monkeypatch.delenv("STREAMRUA_V05_ISAAC_SOCKET", raising=False)
    monkeypatch.setenv("STREAMRUA_V04_ISAAC_SOCKET", "old")
    with pytest.raises(RuntimeError, match="V05"):
        create(tmp_path)
    with socket.socket(socket.AF_UNIX) as server:
        address = tmp_path / "sim"
        if len(bytes(address)) > 107:
            pytest.skip("Unix socket path too long")
        server.bind(str(address))
        tag, expected = seal(address)
        with pytest.raises(RuntimeError, match="receipt"):
            connect(address)
        tag.write_text(expected + "bad")
        with pytest.raises(RuntimeError, match="receipt"):
            connect(address)
        tag.write_text(expected)
        with patch("streamrua.v05.dojo.socket.Connection") as link:
            assert connect(address) is link.return_value
            link.assert_called_once_with(address)
