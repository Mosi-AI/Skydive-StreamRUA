"""CPU-only geometric, kinematic and native LIBERO checks for explicit arcs."""

import json
import math
import os
from contextlib import closing
from dataclasses import asdict, replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from streamrua.actions.libero import _LIMITS, _progress, _Segment, create
from streamrua.actions.libero_frame import Calibration, OfficialPose, to_table
from streamrua.actions.rua import ToolProgram, parse_call, resolve
from streamrua.actions.rua_arc import ArcCall, ArcMove, _sweep

LINE = "robot.arc((.45,0,.20),90,axis='z',speed=.12,grip=.25,dry_run=False)"


def test_only_complete_followup_literals_dispatch():
    call = parse_call(LINE)
    assert isinstance(call, ArcCall)
    assert call.center == [0.45, 0, 0.20]
    assert call.axis == [0, 0, 1]
    assert (call.angle, call.speed, call.grip) == (90, 0.12, 0.25)
    assert (
        parse_call(
            "robot.arc(angle=90,center=[.45,0,.20],axis=(0,0,2),speed=.12,grip=.25)"
        )
        == call
    )
    assert parse_call(LINE.replace("'z'", "'-X'")).axis == [-1, 0, 0]
    assert parse_call(LINE.replace("'z'", "'+y'")).axis == [0, 1, 0]
    for i in range(len(LINE) + 1):
        p = ToolProgram(first=False)
        assert not list(p.feed(LINE[:i]))
        assert list(p.feed(LINE[i:], final=True)) == [(LINE, call)]
        assert p.stop == "END"
    for prefix in ("", "robot.goto((.5,0,.2))\n"):
        with pytest.raises(ValueError):
            list(ToolProgram(first=True).feed(prefix + LINE, final=True))


@pytest.mark.parametrize(
    "line",
    [
        LINE.replace("90", bad)
        for bad in ["0", "-180.01", "181", "1e999", "9" * 340, "True", "test()", "1+2"]
    ]
    + [
        LINE.replace("'z'", bad)
        for bad in [
            "(0,0,0)",
            "[0,0,1e-7]",
            "['x',0,1]",
            "[1,2]",
            "True",
            "z",
            "'--x'",
            "'w'",
        ]
    ]
    + [
        LINE.replace("False", "True"),
        LINE.replace("False", "0"),
        LINE.replace("False", "None"),
        LINE.replace("False", "probe()"),
        "robot.arc()",
        "robot.arc(90)",
        "robot.arc(center=(.4,.3,.2))",
        "robot.arc(angle=90)",
        "robot.arc((.5,0,.2),angle=90,axis=None)",
        "robot.arc((.5,0,.2),angle=90,grip=None)",
        "robot.arc((.5,0,.2),angle=90,speed=None)",
        "robot.arc((.5,0,.2),angle=90,speed=0)",
        LINE.replace("speed=.12", "speed=.251"),
        LINE.replace("speed=.12", "speed=.009"),
        LINE.replace("grip=.25", "grip=-.5"),
        LINE.replace("grip=.25", "grip=probe()"),
        LINE.replace("grip=.25", "grip='milk'"),
        LINE.replace("(.45,0,.20)", "'basket'"),
        LINE.replace("(.45,0,.20)", "robot.state()"),
        LINE.replace("90,", "90,angle=60,"),
        LINE.replace("axis=", "axis='x',axis="),
        LINE.replace("axis=", ""),
        LINE.replace("speed=", "by="),
        LINE + " or probe()",
        "robot.home()",
    ],
)
def test_reject_unsupported_and_nonliteral_inputs(line):
    with pytest.raises(ValueError):
        parse_call(line)


@pytest.fixture
def robot():
    info = {
        "limits": _LIMITS,
        "hz": 20,
        "speed_limit_mps": 0.14,
        "rua_frame": "arm",
        "arm_frame": {
            "base_xyz_mm": [-600, 0, 0],
            "base_rotation": np.eye(3).tolist(),
            "pad_offset_mm": [0, 0, -3.6],
        },
    }
    h = math.sqrt(0.5)
    state = {
        "eef": [-0.1, 0, 0.2036],
        "eef_quat_xyzw": [h, h, 0, 0],
        "grip_drive_pct": 100,
    }
    prev = resolve(parse_call("robot.goto((.56,-.08,.25),yaw=27)"), info, state, None)
    return info, state, prev


@pytest.mark.parametrize("mask", range(16))
def test_optional_fields_match_explicit_values_even_after_a_wait(robot, mask):
    info, state, _ = robot
    last = resolve(
        parse_call("robot.goto((.51,.02,.22),grip=.375,speed=.01)"),
        info,
        state,
        None,
    )
    wait = resolve(parse_call("robot.wait(2)"), info, state, last)
    options = ["axis='z'", "speed=.25", "grip=.375", "dry_run=False"]
    head = "robot.arc((.45,0,.2),90"
    text = (
        head
        + "".join("," + opt for i, opt in enumerate(options) if mask & (1 << i))
        + ")"
    )
    explicit = parse_call(head + "," + ",".join(options) + ")")
    call = parse_call(text)
    assert list(ToolProgram(False).feed(text, final=True)) == [(text, call)]
    with pytest.raises(ValueError):
        list(ToolProgram(True).feed(text, final=True))
    reference = resolve(explicit, info, state, last)
    assert reference.arm["grip"] == 0.375 and state["grip_drive_pct"] == 100
    assert reference.ticks == math.ceil(90 / 60 * 0.25 / 0.14 * 20 / 0.82)
    for previous in (last, wait):
        assert asdict(resolve(call, info, state, previous)) == asdict(reference)


def test_zero_grip_overrides_previous_and_is_retained(robot):
    info, state, last = robot
    move = resolve(parse_call("robot.arc((.45,0,.2),90,grip=0)"), info, state, last)
    again = resolve(parse_call("robot.arc((.45,0,.2),-45)"), info, state, move)
    assert move.grip == again.grip == 0


@pytest.mark.parametrize("degrees", [-180, -90, 90, 180])
def test_signed_arc_moves_the_actual_hand_and_retains_final_pose(robot, degrees):
    info, state, prev = robot
    call = parse_call(LINE.replace("90", str(degrees)))
    with pytest.raises(ValueError):
        resolve(call, info, state, None)
    move = resolve(call, info, state, prev)
    assert isinstance(move, ArcMove)
    assert asdict(move) == json.loads(json.dumps(asdict(move), allow_nan=False))
    assert move.turn_rad == pytest.approx([0, 0, math.radians(degrees)])
    angle = math.radians(degrees)
    assert [move.x, move.y, move.z] == pytest.approx(
        [-150 + 50 * math.cos(angle), 50 * math.sin(angle), 203.6]
    )
    assert move.grip == 25
    initial = Rotation.from_quat(state["eef_quat_xyzw"]).as_matrix()
    np.testing.assert_allclose(
        move.rotation, Rotation.from_euler("z", angle).as_matrix() @ initial, atol=1e-12
    )
    after = resolve(parse_call("robot.goto(by=(0,0,.02))"), info, state, move)
    assert after.grip == 25
    np.testing.assert_allclose(after.rotation, move.rotation, atol=1e-12)
    assert move.ticks == math.ceil(abs(degrees) / 60 * 0.25 / 0.12 * 20 / 0.82)
    with pytest.raises(ValueError, match="live Panda"):
        _Segment(move, state["eef"], initial, 100)


def test_rotated_base_tilted_axis_and_pad_offset(robot):
    info, state, prev = robot
    base = Rotation.from_euler("z", 13, degrees=True).as_matrix()
    info["arm_frame"]["base_rotation"] = base
    command = parse_call(LINE.replace("'z'", "(3,-4,0)").replace("90", "-30"))
    move = resolve(command, info, state, prev)
    cal = Calibration(**info["arm_frame"])
    site = Rotation.from_quat(state["eef_quat_xyzw"]).as_matrix()
    center = cal.arm_to_table(command.center)
    turn = Rotation.from_rotvec(base @ np.array([0.6, -0.8, 0]) * math.radians(-30))
    expected = center + turn.apply(np.array(state["eef"]) * 1000 - center)
    converted = to_table(OfficialPose(**move.arm), cal)
    np.testing.assert_allclose(converted.xyz_mm, expected, atol=1e-10)
    np.testing.assert_allclose(converted.rotation, turn.as_matrix() @ site, atol=1e-12)


@pytest.mark.parametrize("speed", [0.01, 0.14, 0.25])
def test_timing_uses_arc_length_and_local_speed_limit(robot, speed):
    info, state, prev = robot
    line = LINE.replace(".45", ".80").replace(".12", str(speed))
    move = resolve(parse_call(line), info, state, prev)
    length = 0.30 * math.pi / 2
    cap = min(speed, 0.14)
    assert move.ticks == math.ceil(length / cap * 20 / 0.82)
    times = np.array([_progress(k / move.ticks) for k in range(move.ticks + 1)])
    assert max(np.diff(times)) * length * 20 <= cap + 1e-12


def test_over_budget_arc_fails_without_shortening_the_duration(robot):
    info, state, prev = robot
    state["eef"] = [-0.05, -0.39, 0.2036]
    line = "robot.arc((.55,0,.2),180,axis='z',speed=.01,grip=1)"
    with pytest.raises(ValueError, match="duration"):
        resolve(parse_call(line), info, state, prev)


def test_workspace_rejects_an_interior_extremum_between_control_samples(robot):
    info, state, prev = robot
    phase = math.radians(-34.123)
    radius = 0.350000001
    state["eef"] = [radius * math.cos(phase), radius * math.sin(phase), 0.2]
    with pytest.raises(ValueError, match="workspace"):
        resolve(parse_call(LINE.replace(".45", ".6")), info, state, prev)


def test_shoulder_violation_in_the_middle_even_when_whole_arc_fits_box():
    start = np.array([0, -0.34, 0.1])
    center = np.array([0, 0, 0.1])
    turn = np.array([0, 0, math.pi])
    assert _sweep(start, center, turn, _LIMITS) == pytest.approx(0.34 * math.pi)
    with pytest.raises(ValueError, match="shoulder"):
        _sweep(start, center, turn, _LIMITS, np.array([-0.6, 0, 0.333]))


@pytest.mark.skipif(
    os.getenv("MUJOCO_GL") != "osmesa" or not os.getenv("LIBERO_CONFIG_PATH"),
    reason="Requires CPU LIBERO",
)
def test_native_preflight_and_tracking(tmp_path):
    with closing(create(0, tmp_path, rua="arm")) as env:
        prev = resolve(
            parse_call("robot.goto((.5,0,.23),pitch=90,yaw=0,grip='open')"),
            env.info,
            env.state(),
            None,
        )
        env.start(prev)
        while not env.tick():
            pass
        # The first two motions fit the box but fail different reach checks.
        # The third rotates in place into a joint limit.
        for center, angle, axis, reason in [
            ("(.54,.39,.23)", 90, "z", "shoulder"),
            ("(.695,.31,.23)", 60, "z", "joint limit|elbow"),
            ("(.50,0,.23)", 180, "y", "joint limit|elbow"),
        ]:
            line = f"robot.arc({center},{angle},axis='{axis}',speed=.14,grip=1)"
            old = env.state()
            invalid = resolve(parse_call(line), env.info, old, prev)
            with pytest.raises(ValueError, match=reason):
                env.start(invalid)
            assert env._segment is None and env.state() == old
        for degrees, axis, speed, opening in (
            (45, "'z'", 0.12, 1),
            (-45, "'z'", 0.10, 0.75),
            (10, "[.4,1,.3]", 0.10, 1),
        ):
            center = "(.425,0,.23)" if axis == "'z'" else "(.45,0,.2)"
            text = f"robot.arc({center},{degrees},axis={axis},speed={speed},grip={opening})"
            move = resolve(parse_call(text), env.info, env.state(), prev)
            before = env.state()
            origin, axes = env._pose()
            axes = axes.copy()
            qpos = env._world.sim.data.qpos.copy()
            env.start(move)
            active = env._segment
            with pytest.raises(ValueError, match="Stale"):
                env.start(replace(move, x=move.x + 1))
            assert env._segment is active and env.state() == before
            np.testing.assert_array_equal(qpos, env._world.sim.data.qpos)
            c = np.array(move.center_m)
            for k in range(1, move.ticks + 1):
                u = _progress(k / move.ticks)
                r = Rotation.from_rotvec(np.array(move.turn_rad) * u).as_matrix()
                ref = c + r @ (origin - c)
                np.testing.assert_allclose(active.path[k], ref, atol=1e-12)
                assert env.tick() is (k == move.ticks)
                p, a = env._pose()
                tol = 0.004 if k == move.ticks else 0.010
                assert math.dist(p, ref) < tol
                assert Rotation.from_matrix(a @ (r @ axes).T).magnitude() < 0.04
            assert env._drive() == pytest.approx(100 * opening)
            prev = move
