"""Pure rate planning and command-boundary tests. No physics or model runs."""

from math import cos, radians, sin
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from streamrua.v05.libero import motion
from streamrua.v05.libero.smoothing import DT, join


def segment(start, end, count=20):
    rate = np.minimum(np.arange(1, count + 1), np.arange(count, 0, -1))
    result = [start]
    for u in rate.cumsum()[:-1] / rate.sum():
        pose = start.copy()
        pose[:3, 3] += u * (end[:3, 3] - start[:3, 3])
        result.append(pose)
    return [*result, end]


def paths(angle):
    a = np.eye(4)
    b = a.copy()
    b[0, 3] = 0.06
    c = b.copy()
    c[:2, 3] += 0.04 * np.array([cos(radians(angle)), sin(radians(angle))])
    return segment(a, b), segment(b, c)


@pytest.mark.parametrize("angle", [0, 35, 60])
@pytest.mark.parametrize("index", [0, 5, 11, 18, 19])
def test_vertices_exact_and_rates_bounded(angle, index):
    original, second = paths(angle)
    before = np.array(original)
    first, following, boundary = join(original, index, 0.2, None, second, 0.115)
    assert np.array_equal(original, before)
    assert np.array_equal(first[: index + 1], original[: index + 1])
    if index:
        assert np.array_equal(first[index + 1], original[index + 1])
    assert first[-1] is original[-1] is following[0]
    assert following[-1] is second[-1]
    assert boundary > 0
    a, b = (np.diff(np.array(p)[:, :3, 3], axis=0) / DT for p in (first, following))
    for v, limit in ((a, 0.2), (b, 0.115)):
        assert np.linalg.norm(v, axis=1).max() <= limit + 1e-10
        assert (
            np.linalg.norm(np.diff(v, axis=0), axis=1).max() / DT <= 4 * limit + 1e-10
        )
    assert np.linalg.norm(b[0] - a[-1]) / DT <= 4 * 0.115
    assert np.linalg.norm(a[-1]) == pytest.approx(boundary)
    assert np.linalg.norm(b[0]) == pytest.approx(boundary)
    assert np.allclose(b[0], b[1])
    if not angle:
        assert np.allclose(a[-1], b[0])
    assert np.linalg.norm(b[-1]) <= 4 * 0.115 * DT + 1e-10


def test_corner_and_short_segments_stop():
    for angle in (80, 180):
        first, second = paths(angle)
        assert join(first, 0, 0.2, None, second, 0.2) is None
    first, second = paths(0)
    assert join(first, 0, 0.2, None, second[:2], 0.2) is None


@pytest.fixture
def controller(monkeypatch):
    # Arbitrary unit-test coordinates, with no simulator or task geometry.
    first, second = paths(35)
    a = motion.Move(290, 40, 334, 12, 17, 29, 200, 70)
    b = motion.Move(322, 63, 334, 12, 17, 29, 115, 70)
    planning = Mock(
        side_effect=lambda robot, move, **kw: first if move == a else second
    )
    monkeypatch.setattr(motion, "_path", planning)
    ctrl = object.__new__(motion.Motion)
    ctrl.robot = SimpleNamespace(
        grip_goal=0.2,
        level=lambda: 0.2,
        set_grip=Mock(),
        integral=np.zeros(6),
        elbow=SimpleNamespace(room=lambda p: 2.0),
        _lag=lambda p: (0.0, 0.0),
        straining=lambda: False,
        resting=lambda: False,
        arm_command=Mock(return_value=np.zeros(6)),
        _grip_sign=lambda: 0,
        action=lambda a, b: a,
        site_now=lambda: (None, first[0]),
    )
    ctrl.start(a)
    return ctrl, b, planning


def _finish(ctrl):
    for _ in range(len(ctrl.path) - 1):
        ctrl.command(hold=False)
        done = ctrl.after_tick()
    return done


def test_opt_in_never_issues_the_hint(controller):
    ctrl, move, planning = controller
    assert not ctrl.preview(move)
    assert planning.call_count == 1
    ctrl.smooth = True
    assert ctrl.preview(move) and ctrl.preview(move)
    assert planning.call_count == 2
    vertex = ctrl.path[-1]
    assert _finish(ctrl)
    assert ctrl.robot.arm_command.call_args.args[1] is vertex
    assert ctrl.robot.hold is vertex
    assert ctrl.robot.set_grip.call_count == 1
    with pytest.raises(RuntimeError, match="No active"):
        ctrl.command(hold=False)
    ctrl.start(move)
    assert ctrl.path[0] is vertex and ctrl._entry > 0
    assert planning.call_count == 3
    assert ctrl.robot.set_grip.call_count == 2


def test_fallback_on_revocation_and_pressure_change(controller):
    ctrl, move, planning = controller
    ctrl.smooth = True
    changed = motion.Move(322, 63, 334, 12, 17, 29, 115, 30)
    assert not ctrl.preview(changed)
    assert planning.call_count == 1
    assert ctrl.preview(move)
    assert not ctrl.preview(None)
    assert not _finish(ctrl)
    assert ctrl._ready is None
    assert ctrl.robot.set_grip.call_count == 1


def test_interrupt_ik_refusal_and_torque(controller):
    ctrl, move, planning = controller
    ctrl.smooth = True
    planning.side_effect = ValueError("IK")
    assert not ctrl.preview(move)
    planning.side_effect = None
    planning.return_value = paths(35)[1]
    ctrl.preview(None)
    assert ctrl.preview(move)
    ctrl.robot.straining = lambda: True
    ctrl.command(hold=False)
    assert ctrl.after_tick()
    assert not ctrl.path and ctrl._link is None and ctrl._ready is None
    ctrl.start(move)
    assert ctrl._entry is None


def test_interrupt_between_authorizations(controller):
    ctrl, move, _ = controller
    ctrl.smooth = True
    assert ctrl.preview(move) and _finish(ctrl)
    ctrl.interrupt()
    ctrl.start(move)
    assert ctrl._entry is None


def test_tracking_error_requires_native_settling(controller):
    ctrl, move, _ = controller
    ctrl.smooth = True
    ctrl.robot._lag = lambda _: (0.008, 0.0)
    assert ctrl.preview(move)
    assert not _finish(ctrl)
    assert ctrl._ready is None and ctrl._link is None


def test_unplanned_hold_invalidates_handoff(controller):
    ctrl, move, _ = controller
    ctrl.smooth = True
    assert ctrl.preview(move) and _finish(ctrl)
    ctrl.command(hold=True)
    ctrl.start(move)
    assert ctrl._entry is None


def test_changed_angle_or_near_extension_cannot_link(controller):
    ctrl, move, _ = controller
    ctrl.smooth = True
    assert not ctrl.preview(motion.Move(322, 63, 334, 12, 15, 29, 115, 70))
    ctrl.robot.elbow.room = lambda _: radians(40)
    assert not ctrl.preview(move)
