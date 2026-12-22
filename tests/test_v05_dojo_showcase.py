"""Offline X5 geometry, interpolation and evidence tests. No task or simulator."""

from __future__ import annotations

import hashlib
import io
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from streamrua.actions.isaac_audit import _ARM, _JAW
from streamrua.shared.dojo import pose
from streamrua.shared.dojo.layout import FILM_VIEWS, spectator
from streamrua.shared.dojo.scene import describe, film_pixel
from streamrua.v05.dojo import showcase
from streamrua.v05.dojo.adapter import Adapter
from streamrua.v05.dojo.physical import _rotated
from streamrua.v05.dojo.showcase_audit import Reference, _at_speech, _elevated, _sensors
from streamrua.v05.dojo.showcase_view import Frame
from streamrua.v05.dojo.transit import Transit, _linear
from streamrua.v05.dojo.view import (
    GALLERY_NAME,
    GALLERY_TRIPOD,
    NAME,
    SIZE,
    register,
    verify,
)

# Arbitrary reachable translation, unrelated to either gallery object.
LINE = "MOVE6 180 -180 145 8 -14 -80 78 16"
NEXT = "MOVE6 220 -182 145 8 -14 -80 78 20"
BIAS = 0.00025
DRIVE = (10 + 44 * 0.78) / 54


def pose_start():
    return pose.inverse(
        np.array([0.140, -0.180, 0.145]),
        pose.orientation(8, -14, -80),
        np.zeros(6),
        BIAS,
    )


def test_gallery_side_view_is_explicit_and_does_not_change_operator():
    assert Adapter.film_views == (NAME,)
    assert showcase.Showcase.film_views == (NAME, GALLERY_NAME)
    original = FILM_VIEWS.copy()
    with register(FILM_VIEWS, GALLERY_NAME):
        assert NAME not in FILM_VIEWS and FILM_VIEWS[GALLERY_NAME] == GALLERY_TRIPOD
        spec = spectator(*FILM_VIEWS[GALLERY_NAME])
        with pytest.raises(RuntimeError), register(FILM_VIEWS, GALLERY_NAME):
            pass
    with pytest.raises(ValueError), register(FILM_VIEWS, "arbitrary"):
        pass
    assert FILM_VIEWS == original
    world = np.eye(4)
    world[:3, :3] = np.array([_rotated(spec["ori"], v) for v in np.eye(3)]).T
    world[:3, 3] = spec["pos"]
    focal = 1603.4359341445956
    camera = {
        "size": list(SIZE),
        "intrinsic_matrix": [[focal, 0, 960], [0, focal, 540], [0, 0, 1]],
        "extrinsic_matrix": world.astype(np.float32).tolist(),
    }
    verify(camera, GALLERY_NAME)
    with pytest.raises(ValueError):
        verify(camera)
    aim = np.array(GALLERY_TRIPOD[1]) - [0, 0, 0.765]
    np.testing.assert_allclose(film_pixel(camera, aim), [960, 540], atol=0.001)
    # A translation toward the operator reads as lateral travel. The motion
    # and lift remain visible above the lower caption band.
    for point in (aim, aim + [0, -0.18, 0], aim + [0, -0.18, 0.16]):
        x, y = film_pixel(camera, point)
        assert 0 < x < 1920 and 0 < y < 0.78 * 1080
    assert film_pixel(camera, aim + [0, -0.18, 0])[0] < 810


def test_same_autonomous_grammar_and_no_implicit_worker(tmp_path, monkeypatch):
    a = showcase.read_action(LINE, "car")
    assert a == showcase.read_action(LINE, "shampoo") == showcase.Showcase.parse(LINE)
    assert a.grip == 78 and a.ticks == 16
    for word in ("car", "shampoo", "bottle", "toy", "undo", "restore", "洗发水"):
        assert word not in showcase.Showcase.instructions.lower()
    with pytest.raises(ValueError):
        showcase.read_action(LINE, "other")
    for bad in ("GUARD " + LINE, LINE[:-3], LINE + " 1"):
        with pytest.raises(ValueError):
            showcase.read_action(bad, "car")
    monkeypatch.delenv("STREAMRUA_V05_ISAAC_SOCKET", raising=False)
    with pytest.raises(RuntimeError, match="V05"):
        showcase.create(tmp_path, "car")
    assert not list(tmp_path.iterdir())


def test_timings_pending_pressure_and_exact_stop():
    env = showcase.Showcase.__new__(showcase.Showcase)
    env.info = {"hz": 25}
    env._feedback = {"terminal": False, "joint_action": {_ARM: pose_start().tolist()}}
    env._root_bias, env._drive = BIAS, DRIVE
    env._handoff = None
    env._action = {"original": DRIVE}
    move = env.parse(LINE)
    env.start(move)
    assert env.compatible(move)
    assert not env.compatible(replace(move, grip=79))
    assert env.remaining() == env.duration(None, move) == 16 / 25
    env._age = 5
    assert env.remaining() == 11 / 25 and env.preview(env.parse(NEXT))
    previous = env._segment
    with pytest.raises(ValueError):
        env.start(replace(move, z=520))
    assert env._segment is previous and env._age == 5
    env.interrupt()
    assert env.remaining() == 0 and not env.preview(move)
    env._advance = Mock()
    env.hold()
    env._advance.assert_called_once_with({"original": DRIVE})
    state = {
        "eef": [0.12, -0.231, 0.05],
        "opening_mm": 32,
        "profile_ns": {"encoder_samples": [135, 156]},
    }
    assert showcase.motion_vector(state) == pytest.approx([120, -231, 50, 32])
    assert showcase.solver_ns(state) == 135


def check_prefix(plan, ref, first, stop):
    for i in range(first, stop):
        ref.check(plan.packets[0][i].tolist(), plan.packets[1][i], plan.sample(i))


def test_no_waypoint_cutting_and_independent_clock_reconstruction():
    q = pose_start()
    first, second = map(showcase.Showcase.parse, (LINE, NEXT))
    plan = Transit(first, q, DRIVE, BIAS)
    ref = Reference("GUARD " + LINE, q.tolist(), DRIVE, BIAS, 0, 0)
    before = plan.packets[0].copy()
    check_prefix(plan, ref, 0, 5)
    assert plan.preview(5, second)
    assert plan.exit > 0
    np.testing.assert_array_equal(plan.packets[0][:5], before[:5])
    check_prefix(plan, ref, 5, first.ticks)
    np.testing.assert_allclose(plan.packets[0][-1], before[-1], atol=1e-8)
    assert ref.done
    start = plan.packets[0][-1]
    following = Transit(second, start, DRIVE, BIAS, plan.speed)
    assert following.entry * following.length == pytest.approx(plan.speed)
    check = Reference(
        NEXT, start.tolist(), DRIVE, BIAS, following.entry, ref.exit * ref.length
    )
    check_prefix(following, check, 0, second.ticks)
    assert check.done and following.exit == 0
    assert len(following.u) == second.ticks and following.u[-1] == 1


def test_late_cancellation_preserves_every_issued_reference():
    q = pose_start()
    first, second = map(showcase.Showcase.parse, (LINE, NEXT))
    plan = Transit(first, q, DRIVE, BIAS)
    ref = Reference(LINE, q.tolist(), DRIVE, BIAS, 0, 0)
    assert plan.preview(0, second)
    before = plan.packets[0].copy()
    check_prefix(plan, ref, 0, 10)
    assert not plan.preview(10, None)
    assert not plan.exit and plan.following is None
    np.testing.assert_array_equal(plan.packets[0][:10], before[:10])
    check_prefix(plan, ref, 10, first.ticks)
    assert ref.done


def test_single_preflight_per_unissued_sample_and_identical_joint_targets():
    q = pose_start()
    a, b = map(showcase.Showcase.parse, (LINE, NEXT))
    first = Transit(a, q, DRIVE, BIAS)
    age = 9
    with patch.object(pose, "inverse", wraps=pose.inverse) as solves:
        assert first.preview(age, b)
        assert solves.call_count == a.ticks - age + b.ticks
    expected = _linear(a, q, DRIVE, BIAS, first.u)
    for actual, full in zip(first.packets, expected, strict=True):
        np.testing.assert_array_equal(actual, full)
    at_join = first.packets[0][-1]
    with patch.object(pose, "inverse", wraps=pose.inverse) as solves:
        second = Transit(b, at_join, DRIVE, BIAS, first.speed)
        assert solves.call_count == b.ticks
    assert second.entry > 0
    for actual, full in zip(
        second.packets, _linear(b, at_join, DRIVE, BIAS, second.u), strict=True
    ):
        np.testing.assert_array_equal(actual, full)


def test_invalid_join_inputs_rejected_before_ik():
    q = pose_start()
    move = showcase.Showcase.parse(LINE)
    with patch.object(pose, "inverse") as solves:
        for command, arm, drive, speed in (
            (replace(move, ticks=0), q, DRIVE, 0.1),
            (replace(move, ticks=121), q, DRIVE, 0.1),
            (move, np.full(6, np.nan), DRIVE, 0.1),
            (move, q, float("nan"), 0.1),
            (move, q, DRIVE, float("inf")),
            (move, q, DRIVE, -0.1),
        ):
            with pytest.raises(ValueError):
                Transit(command, arm, drive, BIAS, speed)
        solves.assert_not_called()


def test_distinct_joint_path_and_modified_evidence_fail_closed():
    line = "MOVEJ6\t140 -180 145 8 -14 7 65 50"
    q = [0.0] * 6
    plan = Transit(showcase.read_action(line, "shampoo"), q, 0.60, BIAS)
    assert not plan.preview(0, showcase.Showcase.parse(NEXT))
    ref = Reference(line, q, 0.60, BIAS, 0, 0)
    check_prefix(plan, ref, 0, 10)
    with pytest.raises(ValueError, match="time profile"):
        ref.check(
            plan.packets[0][10].tolist(),
            plan.packets[1][10],
            dict(plan.sample(10), progress=0.99),
        )
    ref = Reference(line, q, 0.60, BIAS, 0, 0)
    with pytest.raises(ValueError, match="blend"):
        ref.check(
            plan.packets[0][0].tolist(), plan.packets[1][0] + 0.01, plan.sample(0)
        )


def test_no_blending_turns_grip_changes_or_late_successors():
    a, b = map(showcase.Showcase.parse, (LINE, NEXT))
    plan = Transit(a, pose_start(), DRIVE, BIAS)
    original = plan.packets
    for invalid in (
        replace(b, grip=80),
        replace(b, pitch=-17),
        replace(b, x=150),
        replace(b, x=180, y=-128),
    ):
        assert not plan.preview(1, invalid)
    assert not plan.preview(a.ticks - 2, b)
    assert plan.packets is original


@pytest.mark.parametrize("live", [False, True])
def test_idle_image_has_truthful_clock_and_live_encoder_text(tmp_path, live):
    from streamrua.v05.dojo.showcase_view import LiveView

    (tmp_path / "depth").mkdir()
    rgb = np.arange(640 * 480 * 3, dtype=np.uint8).tobytes()
    depth = np.full((480, 640), 0.235, dtype="<f4")
    k = {
        "intrinsic_matrix": [[288, 0, 320], [0, 288, 240], [0, 0, 1]],
        "extrinsic_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]],
    }
    wrist = [0.12, -0.2, 1.03, 1, 0, 0, 0]
    q = [0.0] * 6
    raw = Frame(0, 123, rgb, depth.tobytes(), k, tuple(wrist), tuple(q), 88, 1.0)
    latest = describe(1, wrist, q, 85.0, 1.0, k, depth, pose6d=True).partition("\n")[0]
    env = SimpleNamespace(step=0, exposure=lambda: raw, proprioception=lambda: "first")
    with closing(LiveView(tmp_path) if live else showcase.camera(tmp_path)) as view:
        assert view.latest_step == -1
        view.pump(env)
        assert view.latest_step == 0
        env.step, env.exposure, env.proprioception = 1, lambda: None, lambda: latest
        shot = view.sense(env)
        assert shot.step == 0 and shot.ns == 123 and shot.encoders == latest
        if live:
            assert view.frame.step == 0 and view.frame.ns == shot.ns
        assert view.first.encoders == "first"
        with Image.open(io.BytesIO(shot.ready.result().read_bytes())) as image:
            assert image.tobytes() == rgb
    assert len(list((tmp_path / "depth").iterdir())) == 1
    record = {
        "head_sha256": hashlib.sha256(rgb).hexdigest(),
        "depth_sha256": hashlib.sha256(depth.tobytes()).hexdigest(),
        "ns": 123,
    }
    state = {
        "arms": {"right": wrist},
        "joints": {_ARM: q},
        "opening_mm": 85.0,
        "action": {_JAW: [1.0]},
    }
    doc = {
        "seq": 1,
        "image_step": 0,
        "step": 1,
        "rgb": shot.rgb,
        "created_ns": 256,
        "captured_ns": 123,
        "encoders": latest,
        "sensors": shot.sensors,
    }
    args = tmp_path, {"head_camera": k}, [{}, {"state": state}], {0: record}, 1
    _sensors(*args, doc)
    args[3][1] = dict(record, ns=257)
    _sensors(*args, doc)  # Later exposure did not exist at dispatch.
    args[3][1]["ns"] = 255
    with pytest.raises(ValueError, match="exposure"):
        _sensors(*args, doc)
    args[3].pop(1)
    with pytest.raises(ValueError, match="measurement"):
        _sensors(*args, dict(doc, encoders="changed"))


def test_live_x5_acquires_due_images_independently_of_the_score_recorder():
    env = object.__new__(showcase.Showcase)
    env.step, env._drive = 12, 1
    env._rgb = None
    env._feedback = {
        "arms": {"right": (0.12, -0.20, 1.03, 1, 0, 0, 0)},
        "fingers": {"right": (0.044, 0.044)},
        "head": {},
        "joint_action": {_ARM: [0.0] * 6},
    }
    calls = []

    def sample():
        calls.append(env.step)
        env._rgb, env._depth, env._last_host = b"rgb", b"depth", 95

    env._ensure_frame = sample
    env.state = lambda: pytest.fail("A score request cannot be required for RGB-D")
    env._due = lambda: False
    assert env.exposure() is None
    env._due = lambda: True
    first = env.exposure()
    assert first.step == 12 and first.ns == 95
    assert env.exposure() == first and calls == [12]


def test_at_speech_uses_only_completed_contact_and_joint_samples():
    s = 0.5**0.5
    initial = {
        "arms": {"right": [0, 0, 0, s, 0, 0, s]},
        "joints": {_ARM: [0] * 6},
    }

    def tick(first, angle):
        q = [0] * 8 + [angle] + [0] * 7
        return {
            "hold": False,
            "state": {
                "objects": {"body": {"bilateral": 1 << 4, "supported": 1 << 5}},
                "profile_ns": {"encoder_samples": list(range(first, first + 100, 10))},
                "substep_joints": [{"qpos": q} for _ in range(10)],
            },
        }

    rows = [{"state": initial}, tick(100, 0), tick(200, 0.2), tick(300, 0.2)]
    with pytest.raises(ValueError, match="not enough"):
        _at_speech(rows, "body", 199)
    now = _at_speech(rows, "body", 249)
    assert (now["tick"], now["substep_zero_based"]) == (2, 4)
    assert now["bilateral"] and not now["supported"] and now["driving"]
    assert now["sample_age_ms"] == pytest.approx(9 / 1e6)
    assert now["tcp_travel_last_10_substeps_mm"] > 0.1
    later = _at_speech(rows, "body", 250)
    assert later["supported"] and not later["bilateral"]
    assert _at_speech(rows, "body", 330)["tcp_travel_last_10_substeps_mm"] == 0


def test_no_disappearance_of_midair_contact_gaps():
    def item(z, mask):
        return {
            "objects": {"x": {"pose": [0, 0, z], "bilateral": mask, "supported": 0}}
        }

    states = [item(0, 0), item(0.09, 1023), item(0.10, 1023), item(0.11, 1023)]
    assert _elevated(states, "x")["continuous"]
    states[2] = item(0.02, 0)
    result = _elevated(states, "x")
    assert not result["continuous"] and result["insufficient_ticks"] == 1
