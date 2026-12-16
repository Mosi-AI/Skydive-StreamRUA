"""Pure CPU checks of the Fast-RUA literal protocol and its actual pose resolver."""

import math
import os
from contextlib import closing
from dataclasses import asdict, replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from streamrua.actions import rua
from streamrua.actions.libero import _Segment, create
from streamrua.actions.rua import (
    Call,
    PoseMove,
    ToolProgram,
    WaitCall,
    WaitMove,
    parse_call,
    resolve,
)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            "robot.goto((+.42,-3e-2,.2), pitch=82, yaw=-31, roll=+7, grip=.375, speed=.01)",
            Call(
                "goto",
                [0.42, -0.03, 0.2],
                pitch=82,
                yaw=-31,
                roll=7,
                grip=0.375,
                speed=0.01,
            ),
        ),
        (
            "robot.goto(xyz=[.5,0,.2], by=(0, -.01, .02), speed=.25)",
            Call("goto", [0.5, 0, 0.2], [0, -0.01, 0.02], speed=0.25),
        ),
        ("robot.goto(by=[0,0,-.05])", Call("goto", by=[0, 0, -0.05])),
        ("robot.goto(roll=-360, yaw=360)", Call("goto", yaw=360, roll=-360)),
        ("robot.gripper(0)", Call("gripper", grip=0)),
        ("robot.gripper(opening=1)", Call("gripper", grip=1)),
        ("robot.gripper('close')", Call("gripper", grip=0)),
        ('robot.gripper("open")', Call("gripper", grip=1)),
        ("robot.look()", Call("look")),
        ("robot.look('agentview')", Call("look")),
        ('robot.look(cams="agentview")', Call("look")),
        ("robot.wait(1)", WaitCall("wait", n=1)),
        ("robot.wait(n=400)", WaitCall("wait", n=400)),
        ("robot.wait(+23)", WaitCall("wait", n=23)),
    ],
)
def test_literal_allowlist(line, expected):
    assert parse_call(line) == expected


def test_goto_explicit_execution_only():
    line = "robot.goto((.5,0,.25), grip='open'"
    assert parse_call(line + ", dry_run=False)") == parse_call(line + ")")
    for value in ("True", "None", "0", "1", "'False'", "probe()"):
        with pytest.raises(ValueError):
            parse_call(line + f", dry_run={value})")
    with pytest.raises(ValueError):
        parse_call("robot.goto(dry_run=False)")


@pytest.mark.parametrize(
    "value",
    [
        "True",
        "False",
        "None",
        "nan",
        "inf",
        "1e309",
        "-1e999",
        "0j",
        "1+2",
        "-(-2)",
        "1 or 0",
        "3 if True else 2",
        "'0.2'",
        "unknown",
        "robot.state()",
        "probe()",
        "probe.attr",
        "probe[0]",
        "float('0.1')",
        "__import__('dummy')",
        "[i for i in data]",
        "f'1'",
    ],
)
def test_non_numeric_inputs_rejected_in_each_position(value):
    # All strings are inert data. Each placement must fail before producing a call.
    for line in (
        f"robot.goto(({value},0,0))",
        f"robot.goto(by=[0,0,{value}])",
        f"robot.goto(pitch={value})",
        f"robot.goto(grip={value})",
        f"robot.gripper({value})",
        f"robot.goto(speed={value})",
        f"robot.wait({value})",
        f"robot.wait(n={value})",
        f"robot.look(cams={value})",
    ):
        with pytest.raises(ValueError):
            parse_call(line)


@pytest.mark.parametrize(
    "line",
    [
        "",
        "not a call",
        "robot.goto",
        "robot.goto()",
        "robot.goto((1,2,3)",
        "robot.home()",
        "other.goto((1,2,3))",
        "robot.foo.goto((1,2,3))",
        "robot.__class__()",
        "getattr(robot,'goto')((1,2,3))",
        "robot.goto((1,2,3)).extra()",
        "robot.goto((1,2,3)) or probe()",
        "robot.gripper(1);probe()",
        "robot.gripper(1)\nprobe()",
        "robot.gripper(1)#note",
        "robot.gripper(1)\x00",
        "robot.gripper(１)",
        "robot.gripper(1)\u202e",
        "robot.goto(*(1,2,3))",
        "robot.goto(**kwargs)",
        "robot.goto((1,2))",
        "robot.goto([1,2,3,4])",
        "robot.goto(1,2,3)",
        "robot.goto(xyz=123)",
        "robot.goto(by=(0,0,0),by=(0,0,0))",
        "robot.goto((1,2,3),xyz=[1,2,3])",
        "robot.goto(yaw=1,yaw=2)",
        "robot.goto(yaw=360.001)",
        "robot.goto(pitch=-361)",
        "robot.goto(roll=361)",
        "robot.goto((1001,0,0))",
        "robot.goto(speed=0)",
        "robot.goto(speed=.00999)",
        "robot.goto(speed=.25001)",
        "robot.goto(ticks=1)",
        "robot.goto(dry_run=True)",
        "robot.gripper()",
        "robot.gripper(opening=-.01)",
        "robot.gripper(1.01)",
        "robot.gripper(0,opening=1)",
        "robot.gripper(grip=1)",
        "robot.gripper('hold')",
        "robot.look('wrist')",
        "robot.look(cam='agentview')",
        "robot.look(probe())",
        "robot.look()" + " " * 400,
        "robot.look(cams='all')",
        "robot.look(cams='wrist')",
        "robot.look(cams=['agentview'])",
        "robot.look(cams='agentview',grid=True)",
        "robot.look('agentview',cams='agentview')",
        "robot.look(cams='agentview',cams='agentview')",
        "robot.wait()",
        "robot.wait(0)",
        "robot.wait(-1)",
        "robot.wait(401)",
        "robot.wait(1.0)",
        "robot.wait(3.5)",
        "robot.wait('12')",
        "robot.wait(+True)",
        "robot.wait(1,2)",
        "robot.wait(n=1,n=2)",
        "robot.wait(1,n=2)",
        "robot.wait(ticks=20)",
        "robot.wait(n=1,grip=0)",
        "robot.wait(" + "9" * 340 + ")",
        "robot.arc((.5,.05,.25),180.01,axis='z')",
    ],
)
def test_unsupported_or_malformed_commands_fail_closed(line):
    with pytest.raises(ValueError):
        parse_call(line)


@pytest.mark.parametrize("sign", ["", "-"], ids=["positive", "negative"])
def test_large_integer_cannot_become_a_command(sign):
    # The length fits the protocol but the integer exceeds float range.
    line = f"robot.goto(yaw={sign}{'9' * 340})"
    assert len(line) <= 400
    with pytest.raises(ValueError):
        parse_call(line)


def test_parse_only_never_dispatch_or_evaluate(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The parser tried to execute input")

    # Scope the tripwires to this module, leaving the interpreter untouched.
    for name in ("eval", "exec", "probe"):
        monkeypatch.setattr(rua, name, forbidden, raising=False)
    assert parse_call("robot.gripper(.25)") == Call("gripper", grip=0.25)
    with pytest.raises(ValueError):
        parse_call("robot.gripper(probe())")


def test_fragmented_calls_only_emit_on_delimiter_or_eos():
    line = "robot.goto([.52, -.08, .19], yaw=12, grip='open')"
    for split in range(len(line) + 1):
        first = ToolProgram(first=True)
        assert not list(first.feed(line[:split]))
        assert not list(first.feed(line[split:]))
        assert list(first.feed(final=True)) == [(line, parse_call(line))]
        assert first.stop == "OBSERVE"
    later = ToolProgram(first=False)
    assert list(later.feed("robot.gripper(0)\r\nrobot.grip")) == [
        ("robot.gripper(0)", Call("gripper", grip=0))
    ]
    assert list(later.feed("per(0.3)", final=True)) == [
        ("robot.gripper(0.3)", Call("gripper", grip=0.3))
    ]
    assert later.stop == "END"


def test_a_valid_prefix_cannot_hide_a_trailing_expression():
    program = ToolProgram(first=False)
    assert not list(program.feed("robot.gripper(1)"))
    with pytest.raises(ValueError):
        list(program.feed(" or probe()\n"))
    assert not program.lines


@pytest.mark.parametrize(
    "stop",
    [
        "OBSERVE",
        "robot.look()",
        "robot.look('agentview')",
        "robot.look(cams='agentview')",
    ],
)
def test_explicit_observation_has_no_motion_payload(stop):
    p = ToolProgram(first=True)
    line = "robot.goto((.5,0,.22))"
    assert list(p.feed(f"{line}\n{stop}", final=True)) == [
        (line, parse_call(line)),
        (stop, None),
    ]
    assert p.stop == "OBSERVE"


def test_wait_and_keyword_look_only_dispatch_after_complete_lines():
    p = ToolProgram(first=False)
    assert list(p.feed("robot.wait(n=4")) == []
    assert list(p.feed("00)\r\nrobot.look(ca")) == [
        ("robot.wait(n=400)", WaitCall("wait", n=400))
    ]
    assert p.stop is None
    assert list(p.feed("ms='agentview')", final=True)) == [
        ("robot.look(cams='agentview')", None)
    ]
    assert p.stop == "OBSERVE"
    p = ToolProgram(first=False)
    assert list(p.feed("robot.wait(1)", final=True)) == [
        ("robot.wait(1)", WaitCall("wait", n=1))
    ]
    assert p.stop == "END"


@pytest.mark.parametrize(
    ("first", "stream"),
    [
        (True, "robot.gripper(1)"),
        (True, "robot.goto(by=(0,0,.1))"),
        (True, "robot.goto(yaw=90)"),
        (True, "robot.wait(1)"),
        (True, "robot.goto((.5,0,.2))\nrobot.wait(1)"),
        (True, "robot.goto((0,0,0))\nEND"),
        (True, "robot.goto((0,0,0))\nrobot.goto((0,0,1))"),
        (False, "END"),
        (False, " \n"),
        (False, "robot.look()\nrobot.gripper(0)"),
        (False, "robot.look(cams='agentview')\nrobot.wait(12)"),
        (False, "robot.wait(1) or probe()\n"),
        (False, "robot.gripper(0)\nEND\nrobot.gripper(1)"),
        (False, "robot.gripper(1)\n" * 26),
        (False, " " * 2049),
    ],
)
def test_stream_order_and_budgets(first, stream):
    with pytest.raises(ValueError):
        list(ToolProgram(first).feed(stream, final=True))


def test_budgets_accumulate_across_chunks():
    program = ToolProgram(first=False)
    for _ in range(25):
        assert len(list(program.feed("robot.gripper(.5)\n"))) == 1
    with pytest.raises(ValueError):
        list(program.feed("robot.gripper(.5)", final=True))
    program = ToolProgram(first=False)
    assert list(program.feed(" " * 2048)) == []
    with pytest.raises(ValueError):
        list(program.feed("x"))


@pytest.fixture
def info():
    return {
        "hz": 20,
        "speed_limit_mps": 0.14,
        "limits": [[-350, 350], [-400, 400], [0, 450]],
        "rua_frame": "arm",
        "arm_frame": {
            "base_xyz_mm": [-600, 0, 0],
            "base_rotation": np.eye(3).tolist(),
            "pad_offset_mm": [0, 0, -3.6],
        },
    }


@pytest.fixture
def state():
    # The only sensor fields available are measured TCP, site rotation and drive.
    h = math.sqrt(0.5)
    return {
        "eef": [-0.1, 0.04, 0.2036],
        "eef_quat_xyzw": [h, h, 0, 0],
        "grip_drive_pct": 100.0,
    }


def test_legacy_call_and_target_record_shapes(info, state):
    for line in ("robot.goto((.5,.04,.2))", "robot.gripper(.5)", "robot.look()"):
        call = parse_call(line)
        assert list(asdict(call)) == [
            "op",
            "xyz",
            "by",
            "pitch",
            "yaw",
            "roll",
            "grip",
            "speed",
        ]
        if call.op != "look":
            move = resolve(call, info, state, None)
            assert list(asdict(move)) == [
                "x",
                "y",
                "z",
                "yaw",
                "grip",
                "ticks",
                "rotation",
                "arm",
            ]


@pytest.mark.parametrize("n", [1, 2, 120, 121, 400])
def test_wait_holds_the_observed_pose_for_exactly_n_steps(info, state, n):
    state["grip_drive_pct"] = 37.5
    axes = Rotation.from_euler("xyz", [52, -18, 71], degrees=True)
    state["eef_quat_xyzw"] = axes.as_quat().tolist()
    call = parse_call(f"robot.wait({n})")
    assert asdict(call) == dict(asdict(Call("wait")), n=n)
    move = resolve(call, info, state, None)
    assert isinstance(move, WaitMove)
    assert move.ticks == n
    assert move.grip == 37.5
    assert move.arm["grip"] == 0.375
    pos = np.array(state["eef"])
    rot = axes.as_matrix()
    np.testing.assert_allclose([move.x, move.y, move.z], 1000 * pos)
    np.testing.assert_allclose(move.rotation, rot, atol=1e-14)
    segment = _Segment(move, pos, rot, 37.5)
    for _ in range(n):
        assert segment.command(pos, rot, 37.5, 12.5) == [0] * 7
        segment.age += 1
    assert segment.age == segment.ticks == n
    with pytest.raises(ValueError):
        _Segment(replace(move, ticks=401), pos, rot, 37.5)


def test_wait_interrupts_the_old_endpoint_but_preserves_goto_defaults(info, state):
    previous = resolve(
        parse_call("robot.goto((.66,-.02,.25),pitch=52,yaw=32,roll=7,grip=.4)"),
        info,
        state,
        None,
    )
    original = asdict(previous)
    state["grip_drive_pct"] = 62.5
    hold = resolve(parse_call("robot.wait(10)"), info, state, previous)
    assert [hold.x, hold.y, hold.z, hold.grip] == pytest.approx([-100, 40, 203.6, 62.5])
    assert hold.arm == pytest.approx(
        {"x": 0.5, "y": 0.04, "z": 0.2, "pitch": 90, "yaw": 0, "roll": 0, "grip": 0.625}
    )
    assert hold.goto_defaults == {"pitch": 52, "yaw": 32, "roll": 7, "grip": 0.4}
    assert asdict(previous) == original
    pos = np.array(state["eef"])
    rot = Rotation.from_quat(state["eef_quat_xyzw"]).as_matrix()
    segment = _Segment(hold, pos, rot, 62.5)
    assert segment.command(pos, rot, 62.5, 12.5) == [0] * 7
    # Only feedback to the frozen reference is permitted if the hand drifts.
    drift = Rotation.from_rotvec([0, 0, 0.01]).as_matrix() @ rot
    action = segment.command(pos + [0.001, 0, 0], drift, 62.5, 12.5)
    assert action == pytest.approx([-0.04, 0, 0, 0, 0, -0.04, 0], abs=1e-12)
    again = resolve(parse_call("robot.wait(n=2)"), info, state, hold)
    drifted = dict(state, eef=(pos + [0.001, 0, 0]).tolist())
    squeeze = resolve(parse_call("robot.gripper('close')"), info, drifted, again)
    assert [squeeze.x, squeeze.y, squeeze.z] == pytest.approx(1000 * pos)
    np.testing.assert_allclose(squeeze.rotation, rot, atol=1e-12)
    assert squeeze.grip == 0
    following = resolve(parse_call("robot.goto(by=(0,0,.02))"), info, state, again)
    assert following.arm == pytest.approx(dict(previous.arm, x=0.50, y=0.04, z=0.22))


@pytest.mark.skipif(
    os.getenv("MUJOCO_GL") != "osmesa" or not os.getenv("LIBERO_CONFIG_PATH"),
    reason="Requires the local CPU LIBERO installation",
)
def test_native_wait_can_take_over_and_advance_the_physics_clock(tmp_path):
    with closing(create(0, tmp_path, rua="arm")) as env:
        travel = resolve(
            parse_call("robot.goto((.60,.08,.245),grip=.75,yaw=30)"),
            env.info,
            env.state(),
            None,
        )
        env.start(travel)
        for _ in range(8):
            assert not env.tick()
        start = env.state()
        wait = resolve(parse_call("robot.wait(20)"), env.info, start, travel)
        env.start(wait)
        for k in range(1, 21):
            assert env.tick() is (k == 20)
            row = env.state()
            assert row["sim_step"] == start["sim_step"] + k
            assert row["grip_drive_pct"] == start["grip_drive_pct"]
            if k == 1:
                assert row["action"] == [0] * 7
        assert math.dist(row["eef"], start["eef"]) < 0.003
        with pytest.raises(RuntimeError):
            env.tick()


def test_site_to_pad_transform_and_table_mode(info, state):
    call = parse_call(
        "robot.goto((.17,-.06,.21), pitch=48, yaw=-35, roll=23, grip=.317)"
    )
    base = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    info["arm_frame"].update(base_xyz_mm=[-80, 30, -5], base_rotation=base.tolist())
    move = resolve(call, info, state, None)
    assert isinstance(move, PoseMove)
    tool = Rotation.from_euler("xyz", [23, 48, -35], degrees=True).as_matrix()
    site = base @ tool[:, [1, 2, 0]]
    pad = [-80, 30, -5] + base @ np.array([170, -60, 210]) - 3.6 * site[:, 2]
    np.testing.assert_allclose(move.rotation, site, atol=1e-12)
    np.testing.assert_allclose([move.x, move.y, move.z], pad, atol=1e-10)
    assert move.grip == pytest.approx(31.7)
    assert move.yaw == pytest.approx(math.degrees(math.atan2(site[1, 0], site[0, 0])))
    info["rua_frame"] = "table"
    info["arm_frame"] = {
        "base_xyz_mm": [0] * 3,
        "base_rotation": np.eye(3),
        "pad_offset_mm": [0] * 3,
    }
    table = resolve(call, info, state, None)
    np.testing.assert_allclose([table.x, table.y, table.z], [170, -60, 210])
    np.testing.assert_allclose(table.rotation, tool[:, [1, 2, 0]], atol=1e-12)


def test_relative_origin_is_measured_but_attitude_and_opening_are_requested(
    info, state
):
    previous = resolve(
        parse_call("robot.goto((.55,-.02,.24),pitch=71,yaw=-26,roll=9,grip=.35)"),
        info,
        state,
        None,
    )
    original = asdict(previous)
    # The arm has not reached the previous target. Its measured site is (.50,.04,.20).
    relative = resolve(
        parse_call("robot.goto(by=(.02,-.01,.03))"), info, state, previous
    )
    assert relative.arm == pytest.approx(
        {
            "x": 0.52,
            "y": 0.03,
            "z": 0.23,
            "pitch": 71,
            "yaw": -26,
            "roll": 9,
            "grip": 0.35,
        }
    )
    assert relative.grip == pytest.approx(35)
    explicit = resolve(
        parse_call("robot.goto((.51,0,.19), by=(.01,-.02,.01), yaw=0, grip=0)"),
        info,
        state,
        previous,
    )
    assert explicit.arm == pytest.approx(
        {"x": 0.52, "y": -0.02, "z": 0.20, "pitch": 71, "yaw": 0, "roll": 9, "grip": 0}
    )
    squeeze = resolve(parse_call("robot.gripper('close')"), info, state, previous)
    assert squeeze.arm == dict(previous.arm, grip=0)
    assert squeeze.rotation == previous.rotation
    assert asdict(previous) == original


def test_first_command_inherits_proprioception_and_keeps_near_vertical_branch(
    info, state
):
    state["grip_drive_pct"] = 62.5
    tool = Rotation.from_euler("xyz", [4, 93, 12], degrees=True).as_matrix()
    site = tool[:, [1, 2, 0]]
    state["eef_quat_xyzw"] = Rotation.from_matrix(site).as_quat().tolist()
    move = resolve(parse_call("robot.goto((.51,0,.18))"), info, state, None)
    assert move.arm == pytest.approx(
        {"x": 0.51, "y": 0, "z": 0.18, "pitch": 93, "yaw": 12, "roll": 4, "grip": 0.625}
    )
    np.testing.assert_allclose(move.rotation, site, atol=1e-12)


def test_resolver_ignores_scene_and_evaluation_fields(info, state):
    class RobotOnly(dict):
        def __getitem__(self, key):
            if key in {"objects", "contacts", "basket", "distances", "reward", "task"}:
                pytest.fail(f"Non-robot feedback read from {key}")
            return super().__getitem__(key)

        def get(self, key, default=None):
            try:
                return self[key]
            except KeyError:
                return default

    command = parse_call("robot.goto(by=(.01,0,0),roll=2)")
    plain = resolve(command, info, state, None)
    guarded = RobotOnly(
        state, objects={}, contacts={}, basket={}, distances={}, reward=1
    )
    enriched = resolve(command, RobotOnly(info, task="irrelevant"), guarded, None)
    assert asdict(enriched) == asdict(plain)


@pytest.mark.parametrize(
    ("speed", "ticks"), [(None, 35), (0.25, 35), (0.14, 35), (0.10, 49), (0.01, 488)]
)
def test_translation_speed_uses_path_length_and_lower_cap(info, state, speed, ticks):
    # 0.12 and 0.16 form a 0.20 m diagonal. The trapezoid uses 82% of peak speed.
    suffix = "" if speed is None else f",speed={speed}"
    move = resolve(parse_call(f"robot.goto(by=(.12,.16,0){suffix})"), info, state, None)
    assert move.ticks == ticks
    cap = min(0.14, speed or 0.25)
    assert 0.20 * 20 / (0.82 * ticks) <= cap < 0.20 * 20 / (0.82 * (ticks - 1))
    assert move.arm["grip"] == 1
    np.testing.assert_allclose([move.x, move.y, move.z], [20, 200, 203.6], atol=1e-9)


@pytest.mark.parametrize(
    ("line", "ticks"),
    [
        ("robot.goto(by=(0,0,0))", 3),
        ("robot.gripper('close')", 14),
        ("robot.goto(yaw=270)", 22),
        ("robot.goto(yaw=350)", 3),
        ("robot.goto(by=(.005,0,0), yaw=90, grip=0)", 22),
        ("robot.goto(by=(.2,0,0), yaw=90, grip=0)", 35),
    ],
)
def test_duration_is_maximum_of_travel_shortest_turn_and_opening(
    info, state, line, ticks
):
    assert resolve(parse_call(line), info, state, None).ticks == ticks


def test_resolution_rejects_out_of_workspace_and_excessive_duration(info, state):
    for line in (
        "robot.goto((1,.1,.2))",
        "robot.goto(by=(0,.4,0))",
        "robot.goto(by=(0,0,-.3))",
    ):
        with pytest.raises(ValueError):
            resolve(parse_call(line), info, state, None)
    info["speed_limit_mps"] = 0.001
    with pytest.raises(ValueError, match="duration"):
        resolve(parse_call("robot.goto(by=(.2,0,0))"), info, state, None)
