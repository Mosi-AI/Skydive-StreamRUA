"""Offline X5 contract tests with synthetic sensors, never an Isaac process."""

from __future__ import annotations

import gzip
import json
import sys
from contextlib import ExitStack, closing, nullcontext
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from streamrua.shared.dojo import pose
from streamrua.v05.dojo import dual, native_session, optics, release
from streamrua.v05.dojo.device import Device
from streamrua.v05.dojo.native_session import SIZE, encode
from streamrua.v05.dojo.optics import Exposure
from streamrua.v05.evidence import Picture
from streamrua.v05.runtime.physical import MultiHand
from tools.v05.dojo import native, server
from tools.v05.dojo.solver import Solver

SIDES = ("left", "right")
CALIBRATION = {
    "intrinsic_matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
    "extrinsic_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1.265], [0, 0, 0, 1]],
}


def _wrist(x):
    return [x, -0.35, 0.93, 2**-0.5, 0, 0, 2**-0.5]


def test_cartesian_and_joint_channels_use_the_same_calibration():
    cmd = dual.parse(
        "L MOVEJ6 -355 -165 95 2 7 13 81 40 & R MOVEJ6 245 -165 95 2 7 13 81 40"
    )
    assert cmd.ticks == 40 and Device.effectors(cmd) == SIDES
    assert json.loads(json.dumps(asdict(cmd)))["targets"][0][1]["x"] == -355
    for side, target in cmd.targets:
        path, grips = dual.plan(side, target, [0] * 6, 1.0, 0.0)
        xyz, frame = pose.forward(path[-1])
        np.testing.assert_allclose(xyz * 1000, [245, -165, 95], atol=1e-5)
        np.testing.assert_allclose(frame, pose.orientation(2, 7, 13), atol=1e-8)
        assert dual.drive_percent(grips[-1]) == pytest.approx(81)
    linear = dual.parse("L MOVE6 -355 -155 92 2 7 13 81 10").targets[0][1]
    q, jaw = dual.plan("left", linear, path[-1], grips[-1], 0)
    np.testing.assert_allclose(
        pose.forward(q[-1])[0], [0.245, -0.155, 0.092], atol=1e-7
    )
    np.testing.assert_allclose(jaw, grips[-1])
    raw = dual.parse("R JOINT 0.02 0 0 0 0 0 100 3").targets[0][1]
    q, _ = dual.plan("right", raw, [0] * 6, 1.0, 0)
    assert q[-1, 0] == pytest.approx(0.02)


def test_drive_range_and_linear_reference_are_actuator_properties():
    def move(line):
        return dual.parse("R " + line).targets[0][1]

    start, g = dual.plan("right", move("MOVEJ6 245 -165 95 2 7 13 0 40"), [0] * 6, 1, 0)
    assert g[-1] == 0
    path, jaw = dual.plan(
        "right", move("LINEAR6 265 -155 75 2 7 13 100 5"), start[-1], 0, 0
    )
    x = np.stack([pose.forward(q)[0] * 1000 for q in path])
    np.testing.assert_allclose(
        x, np.linspace([245, -165, 95], [265, -155, 75], 6)[1:], atol=1e-4
    )
    np.testing.assert_allclose(jaw, [0.2, 0.4, 0.6, 0.8, 1])
    smooth, grip = dual.plan(
        "right", move("MOVE6 265 -155 75 2 7 13 15 5"), start[-1], 0, 0
    )
    assert not np.allclose(path[0], smooth[0])
    np.testing.assert_allclose(path[-1], smooth[-1], atol=1e-5)
    assert grip[-1] == 0.15
    _, raw = dual.plan("right", move("JOINT 0 0 0 0 0 0 9 1"), [0] * 6, 0, 0)
    assert raw[-1] == 0.09
    with pytest.raises(ValueError, match="below table"):
        dual.plan("right", move("LINEAR6 245 -165 4 2 7 13 10 25"), start[-1], 0, 0)
    with pytest.raises(ValueError):
        dual.plan("right", move("LINEAR6 700 60 300 0 0 0 20 1"), start[-1], 0, 0)
    for n in (0, 0.10, 10 / 54, 0.5, 1):
        free = max(0, 0.054 * n - 0.01)
        assert dual.reading(_wrist(0), [free] * 2, n, None, [[2, 2]]).contact == "touch"
        assert dual.drive_percent(n) == pytest.approx(n * 100)


def test_tactile_axis_follows_a_patch_not_identity_or_gap():
    wrist = _wrist(0)
    from streamrua.bench.robodojo.isaac_motion import _TABLE, _tool

    centre, forward, closing = _tool(wrist)
    side = np.cross(closing, forward)
    for deg in (-47, 0, 12, 61):
        axis = side * np.cos(np.radians(deg)) - forward * np.sin(np.radians(deg))
        pads = [
            [
                centre + _TABLE + gap * closing + dist * axis
                for dist in (-0.005, 0, 0.005)
            ]
            for gap in (-0.004, 0.004)
        ]
        patch = dual.contact_axis(wrist, pads)
        assert patch.angle == pytest.approx(deg)
        np.testing.assert_allclose(patch.axis, axis, atol=1e-10)
        assert patch.span_mm == pytest.approx(10)
        assert dual.contact_axis(wrist, [pads[0], []]) is None
        assert dual.contact_axis(wrist, [pads[0], [pads[1][0]] * 3]) is None
    ambiguous = [
        centre + _TABLE + 0.004 * axis for axis in (side, -side, forward, -forward)
    ]
    assert dual.contact_axis(wrist, [ambiguous] * 2) is None
    assert dual.contact_axis(wrist, None) is None
    with pytest.raises(ValueError):
        dual.contact_axis(wrist, [[[1, 2, float("nan")]] * 2] * 2)


@pytest.mark.parametrize(
    "line",
    [
        "L GRASP 1",
        "R MOVE6 123 -111 80 0 0 0 20",
        "R JOINT 0 0 0 0 0 3.141 100 3",
        "L MOVE6 300 0 0 0 0 0 10 3",
        "R MOVEJ6 nan 0 0 0 0 0 10 3",
        "L JOINT 0 0 0 0 0 0 20 2 & L JOINT 0 0 0 0 0 0 20 2",
        "L JOINT 0 0 0 0 0 0 20 2 & R JOINT 0 0 0 0 0 0 20 3",
        "L JOINT 0 0 0 0 0 0 20 2\nEND",
    ],
)
def test_reject_macro_truncation_and_unsafe_ranges(line):
    with pytest.raises(ValueError):
        dual.parse(line)


def test_sensor_projection_includes_thin_surfaces_without_actor_readout():
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 0.5, dtype="<f4")
    rgb[215:238, 252:283] = (12, 23, 34)
    depth[215:238, 252:283] -= 0.00005
    frame = Exposure(70, 8, rgb.tobytes(), depth.tobytes(), CALIBRATION)
    assert frame.image().size == (640, 480)
    text = frame.observe()
    assert "tick 70" in text and "#0c1722" in text and "-52.5,13.5" in text
    assert "0.1 mm" in text and "3×3 pixel core" in text
    assert "target" not in text and "pulse" not in text
    depth[215:238, 252:283] = 0.5
    blank = Exposure(71, 9, rgb.tobytes(), depth.tobytes(), CALIBRATION)
    assert "#0c1722" not in blank.observe()


def test_surface_keeps_small_disconnected_plateaus_in_image_order():
    y, x = np.indices((12, 20))
    z = np.full(x.shape, 11.2)
    rgb = np.full((*x.shape, 3), 84, dtype=np.uint8)
    # Both groups are smaller than a standalone RGB-D region. The first in
    # raster order lies further right. Neither height nor hue orders the output.
    z[:3, -4:], rgb[:3, -4:] = 12.32, (81, 101, 121)
    z[-3:, :3], rgb[-3:, :3] = 12.29, (13, 17, 41)
    xyz = np.stack((2 * x - 20, 30 - 3 * y, z), axis=-1)
    whole, left, right = optics.surfaces(rgb, xyz).split(" | ")
    assert "11.2..12.3 38x33" in whole and "\n" not in whole
    assert left == "-18.0,0.0 4x6 #0d1129"
    assert right == "15.0,27.0 6x6 #516579"
    rgb[:] = (10, 20, 30)
    _, left, right = optics.surfaces(rgb, xyz).split(" | ")
    assert left == "-18.0,0.0 4x6 #0a141e"
    assert right == "15.0,27.0 6x6 #0a141e"
    xyz[:, :, 2] = 11.2
    assert " | " not in optics.surfaces(rgb, xyz)


def test_plateau_support_suppresses_spikes_and_preserves_whole_component():
    z = np.full((12, 12), 2.0)
    z[:3, :3] = z[3:6, 3:6] = 2.5  # Diagonal neighbors remain separate.
    z[5, 6] = 2.49  # Connected at the reported precision but outside the core.
    z[8:10, :8] = z[-1, -1] = 2.5  # Thin ridge and single noisy pixel.
    row, col = np.indices(z.shape).reshape(2, -1)
    groups = list(optics._plateaus(row, col, z.ravel()))
    assert [len(r) for r, _ in groups] == [9, 10]
    assert (5, 6) in set(zip(*groups[1], strict=True))


def test_bilateral_pressure_and_measured_blocked_gap_are_both_required():
    wrist = _wrist(0)
    touched = dual.reading(wrist, [0.044] * 2, 1, None, [[0.7, 0.8]])
    assert touched.contact == "touch" and not touched.item
    loaded = dual.reading(wrist, [0.009] * 2, 10 / 54, touched, [[0.5, 0.7]])
    assert loaded.contact == "contact" and not loaded.item
    retained = dual.reading(wrist, [0.009] * 2, 10 / 54, loaded, [[0, 0]])
    assert retained.contact == "carrying"
    opening = dual.reading(wrist, [0.009] * 2, 0.7, retained, [[0.2, 0.35]])
    assert opening.contact == "opening"


def test_measured_motion_uses_a_control_interval_and_substep_pad_peaks():
    segment = dual.Segment(first_tick=15)
    # The three independently measured positions are 2 mm, then 7 mm apart.
    measured = [
        pose.inverse([0.31, -0.16, z], pose.orientation(0, 0, 0), [0] * 6)
        for z in (0.082, 0.080, 0.073)
    ]
    pads = np.zeros((10, 2))
    pads[1, 1] = 4.7

    def sample(tick, previous, current, *, at=None):
        tracking = dual.Tracking.sample(tick if at is None else at, current, previous, 0)
        segment.add(
            tick, previous, current, 0, pads, tracking=tracking, issued_all=False
        )

    sample(15, measured[0], measured[1])
    assert segment.velocity_m_s == pytest.approx((0, 0, -0.05), abs=1e-7)
    assert segment.tracking.tcp_error_mm == pytest.approx((0, 0, -2), abs=1e-5)
    pads[8, 0] = 3.2
    sample(16, measured[1], measured[2])
    assert segment.velocity_m_s == pytest.approx((0, 0, -0.175), abs=1e-7)
    assert segment.tracking.tcp_error_mm == pytest.approx((0, 0, -7), abs=1e-5)
    assert segment.speed_tick == 16
    assert segment.force_n == [3.2, 4.7]
    assert segment.force_ms == [76, 8]
    assert "3.20@76/4.70@8" in segment.describe()
    with pytest.raises(ValueError, match="Non-contiguous"):
        sample(18, measured[2], measured[2])
    with pytest.raises(ValueError, match="Mismatched"):
        sample(17, measured[2], measured[2], at=16)
    pads[3, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        sample(17, measured[2], measured[2])
    assert segment.tracking.tick == segment.last_tick == 16


def test_tracking_reports_table_frame_and_signed_joint_errors():
    q = np.array([0.07, -0.1, 0.1, -0.25, -0.07, 0.3])
    drive = np.array([0.0, 0.0, 0.0, 0.05, 0.0, 0.11])
    delta = 1000 * (pose.forward(q)[0] - pose.forward(drive)[0])
    tracking = dual.Tracking.sample(43, q, drive, np.pi / 2)
    assert tracking.tick == 43
    assert tracking.tcp_error_mm == pytest.approx((-delta[1], delta[0], delta[2]))
    assert tracking.joint_error_rad == pytest.approx(q - drive)
    assert tracking.describe().endswith("q4-0.300")
    # Wrist roll changes a joint without translating the midpoint.
    roll = q.copy()
    roll[-1] += 0.2
    assert dual.Tracking.sample(44, roll, q, 0).describe() == "(0,0,0)q6+0.200"
    assert dual.Tracking.sample(45, q, q, 0).describe() == "~0"
    for bad in ([0] * 5, [0] * 8, [0, 0, 0, np.nan, 0, 0]):
        with pytest.raises(ValueError, match="tracking"):
            dual.Tracking.sample(46, q, bad, 0)
        with pytest.raises(ValueError, match="tracking"):
            dual.Tracking.sample(46, bad, drive, 0)


def test_raw_self_contact_is_preserved_but_does_not_load_own_pad_sensors():
    solver = object.__new__(Solver)
    solver.env = SimpleNamespace(dt=0.004)
    solver.arms = {name: None for name in SIDES}
    solver.pads = {f"{side}/link{i + 7}": (side, i) for side in SIDES for i in range(2)}
    solver.gripper = {f"{side}/link{i}": side for side in SIDES for i in (6, 7, 8)}
    solver._actor = str
    pairs = [
        ("left/link7", "left/link8"),
        ("left/link6", "left/link8"),
        ("left/link7", "table"),
        ("right/link7", "left/link8"),
        ("external", "right/link8"),
    ]
    headers = [
        SimpleNamespace(actor0=a, actor1=b, contact_data_offset=i, num_contact_data=1)
        for i, (a, b) in enumerate(pairs)
    ]
    data = [
        SimpleNamespace(
            impulse=[0, 0, 0.004], position=[0] * 3, normal=[0, 0, 1], separation=0
        )
        for _ in pairs
    ]
    solver.report = lambda: (headers, data)
    skin = {side: [[], []] for side in SIDES}
    contacts, pads = solver._contacts(skin)
    assert [(a, b) for a, b, *_ in contacts] == pairs
    assert pads == {"left": [1, 1], "right": [1, 1]}
    assert skin == {side: [[[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]] for side in SIDES}


class _Sensors:
    def __init__(self, actor):
        self.actor = actor
        self.calls = []
        self.rgb = bytes(640 * 480 * 3)
        self.depth = np.full((480, 640), 0.5, dtype="<f4").tobytes()
        self.setup, self.first = self._packet(0)
        self.setup["audit"] = {
            "clock_origin": 50,
            "physics_hz": 250,
            "hz": 25,
            "scene": {"sha256": "fixture"},
            "native_limit": 500,
            "links": {k: ["link6"] for k in SIDES},
            "layout": {actor: {}},
        }

    def _packet(self, step):
        arm = [0.0] * 6
        q = arm + [0.044, 0.044]
        data = []
        for i in range((step - 1) * 10 + 1 if step else 0, step * 10 + 1):
            data.append(
                {
                    "clock": 50 + i,
                    "ns": 1000 + i,
                    "contacts": [],
                    "arms": {
                        k: {"links": [_wrist(x)], "q": q, "target": q}
                        for k, x in zip(SIDES, (-0.3, 0.3), strict=True)
                    },
                    "pads": {k: [0, 0] for k in SIDES},
                    "rigid": {self.actor: {"pose": [0] * 3 + [1, 0, 0, 0]}},
                }
            )
        header = {
            "step": step,
            "head": CALIBRATION,
            "dispatcher_time": float(step + 1),
        }
        return header, (encode(data), self.rgb, self.depth, None)

    def call(self, op, **fields):
        assert op == "advance"
        assert fields["capture"] == "head"
        self.calls.append(fields["action"])
        return self._packet(fields["step"])


def test_tracking_uses_last_native_targets_through_interrupt_hold_and_dispatch(tmp_path):
    class Feedback(_Sensors):
        def _packet(self, step):
            header, (raw, rgb, depth, film) = super()._packet(step)
            samples = json.loads(raw)
            if step:
                # Only the last 4 ms sample has the applied drive setpoint.
                # It differs from both the interpolated request and final goal.
                arms = samples[-1]["arms"]
                arms["left"]["target"][0] = 0.25
                arms["left"]["q"][0] = 0.05 * step
                arms["left"]["target"][6:] = [-0.01, -0.01]
                arms["right"]["q"][5] = 0.007
            return header, (encode(samples), rgb, depth, film)

    sensors = Feedback("audit_only")
    with closing(Device(sensors, tmp_path)) as env:
        assert env.state()["sample_mode"] == "reset"
        assert env.state()["tracking"]["left"]["tick"] == 0
        move = env.parse("L JOINT -0.12 0 0 0 0 0 100 4")
        env.start(move)
        assert not env.tick()
        first = env.state()
        assert first["action"]["left_arm_joint_state"][0] < 0
        assert first["sample_mode"] == "drive"
        assert first["tracking"]["left"]["joint_error_rad"] == pytest.approx(
            (-0.2, 0, 0, 0, 0, 0)
        )
        assert first["tracking"]["right"]["joint_error_rad"][-1] == pytest.approx(0.007)
        for side in SIDES:
            segment = first["segment_sensors"][side]
            assert segment["dispatch"] == "partial"
            assert segment["tracking"] == first["tracking"][side]
            assert segment["tracking"]["tick"] == 1
        assert "partial" in env.proprioception()
        assert "partial" in env.status()
        env.interrupt()
        assert "interrupted" in env.status()
        env.hold()
        held = env.state()
        assert held["sample_mode"] == "hold" and held["segment_sensors"] is None
        assert held["tracking"]["left"]["tick"] == 2
        assert held["tracking"]["left"]["joint_error_rad"][0] == pytest.approx(-0.15)
        assert held["action"] == first["action"]
        assert first["segment_sensors"]["left"]["dispatch"] == "partial"
        text = env.proprioception()
        assert "hold @2" in text and "q1-0.150" in text
        assert "1..1 L" in text and "q1-0.200" in text and "interrupted" in text
        assert "audit_only" not in text
        env.start(env.parse("R JOINT 0 0 0 0 0 0.1 100 2"))
        assert not env.tick()
        assert env.state()["segment_sensors"]["right"]["dispatch"] == "partial"
        assert env.tick()
        finished = env.state()
        json.dumps(finished, allow_nan=False)
        assert finished["segment_sensors"]["right"]["dispatch"] == "issued"
        assert finished["tracking"]["right"]["tick"] == 4
        assert (
            finished["segment_sensors"]["left"]["tracking"]
            == finished["tracking"]["left"]
        )
        assert "dispatch issued" in env.status()
        assert "q6+0.007 issued" in env.proprioception()
        # An interrupted plan that sent no packets must leave the last one intact.
        env.start(move)
        env.interrupt()
        assert env.state() == finished
        env.hold()
        assert "hold" in env.status()
        assert "hold @5 L d~0" in env.proprioception()
        assert "q1-0.050" in env.proprioception()


def test_one_shot_preflight_both_channels_and_interrupt_continuity(tmp_path):
    commands = []
    for actor in ("audit_A", "audit_B"):
        root = tmp_path / actor
        root.mkdir()
        sensors = _Sensors(actor)
        with ExitStack() as stack:
            env = stack.enter_context(closing(Device(sensors, root)))
            camera = stack.enter_context(closing(release.Camera(root)))
            memory = MultiHand()
            state = memory.update(env, None, "", None, 0)
            camera.pump(env)
            assert isinstance(camera.frame, Picture)
            assert camera.first == camera.last == camera.frame
            assert camera.latest_step == 0 and camera.frame.ns > 0
            assert actor not in camera.frame.sensors + camera.frame.encoders + str(
                env.info
            )
            assert actor in env.state()["rigid"]
            assert env.info["offline_film"] and env.info["film_camera"] is None
            assert not env.film_due()
            with pytest.raises(RuntimeError, match="offline replay"):
                env.film()
            assert not sensors.calls
            invalid = env.parse(
                "L JOINT 0.1 0 0 0 0 0 20 20 & R MOVEJ6 380 -150 5 0 0 0 100 20"
            )
            with pytest.raises(ValueError, match="below table"):
                env.start(invalid)
            assert not sensors.calls and not env.remaining()
            move = env.parse("L JOINT 0.1 0 0 0 0 0 20 10")
            assert not env.precondition(move, state) and not env.compatible(move)
            env.start(move)
            assert env.duration(None, move) == env.remaining() == 0.4
            assert not env.tick()
            assert env.precondition(move, state)
            # A commanded move alone does not prove displacement: these fake
            # encoders never move. The other arm must also have a reading.
            first = env.state()["segment_sensors"]
            assert tuple(first) == SIDES
            assert first["left"]["velocity_m_s"] == (0, 0, 0)
            assert first["right"]["force_n"] == [0, 0]
            first_target = sensors.calls[-1]
            env.interrupt()
            env.hold()
            assert env.state()["segment_sensors"] is None
            assert "1..1 L" in env.proprioception()
            assert env.remaining() == 0
            assert sensors.calls[-1] == first_target
            assert first_target["left_ee_joint_state"] != [1]
            other = env.parse("R JOINT 0.02 0 0 0 0 0 100 1")
            assert env.compatible(other) and not env.preview(other)
            env.start(other)
            assert env.tick()
            assert (
                "3..3 L" in env.proprioception() and actor not in env.proprioception()
            )
            assert env.state()["segment_sensors"]["right"]["first_tick"] == 3
            for key in ("left_arm_joint_state", "left_ee_joint_state"):
                assert sensors.calls[-1][key] == first_target[key]
            assert not env.terminated() and env.state()["sim_time"] == pytest.approx(
                0.12
            )
            commands.append(sensors.calls)
        assert release.sample_times(root) == list(range(1000, 1031))
    assert commands[0] == commands[1]


def test_independent_perturbation_requires_push_separation_and_safety():
    def snapshot(i, touching=False, speed=0.0):
        return {
            "clock": i,
            "arms": {side: {"q": [0] * 8, "links": [_wrist(0.6)]} for side in SIDES},
            "rigid": {
                "t": {
                    "pose": [min(i, 3) * 0.001, 0, 0.7725, 1, 0, 0, 0],
                    "velocity": [speed] + [0] * 5,
                }
            },
            "contacts": [["left/link7", "t"]] if touching else [],
        }

    links = {k: ["link6"] for k in SIDES}
    pulse = release.Pulse(links)
    assert not pulse.observe([snapshot(0), snapshot(1, True), snapshot(2, True)])
    assert not pulse.observe([snapshot(3)])
    assert not pulse.observe([snapshot(9, speed=1)])
    assert pulse.observe([snapshot(10)])
    assert not pulse.observe([snapshot(11)])
    blocked = release.Pulse(links, version=1)
    assert not blocked.observe(
        [snapshot(0), snapshot(1, True), snapshot(2, True), snapshot(3)]
    )
    assert not blocked.observe([snapshot(154)]) and blocked.finished

    # The maximum duration is derived from the hardware protocol. A late
    # clearance is allowed once, but any new contact cancels that opportunity.
    def separated():
        pulse = release.Pulse(links)
        assert not pulse.observe(
            [snapshot(0), snapshot(1, True), snapshot(2, True), snapshot(3)]
        )
        return pulse

    extended = separated()
    assert extended.protocol["version"] == 2
    assert extended.protocol["max_force_offset_substeps"] == 1325
    jammed = snapshot(154)
    jammed["arms"]["left"]["links"][0][:3] = [0, -0.16, 0.7725]
    assert not extended.observe([jammed])
    assert extended.observe([snapshot(3 + 1324)])
    assert not extended.observe([snapshot(3 + 1325)])
    expired = separated()
    assert not expired.observe([snapshot(3 + 1325)]) and expired.finished
    retouched = separated()
    assert (
        not retouched.observe([snapshot(17, True), snapshot(18)]) and retouched.finished
    )
    assert not retouched.observe([snapshot(20)])
    chatter = release.Pulse(links, version=3)
    assert not chatter.observe([snapshot(0), snapshot(1, True), snapshot(2, True)])
    for i in (3, 14, 25):
        assert not chatter.observe(
            [snapshot(i), snapshot(i + 9), snapshot(i + 10, True)]
        )
    assert not chatter.observe([snapshot(36), snapshot(55)])
    assert chatter.observe([snapshot(56)])
    assert not chatter.observe([snapshot(57)])
    retouched = release.Pulse(links, version=3)
    assert not retouched.observe([snapshot(0), snapshot(1, True), snapshot(2, True)])
    assert (
        not retouched.observe([snapshot(3), snapshot(24, True)]) and retouched.finished
    )
    assert not retouched.observe([snapshot(25), snapshot(52)])
    with pytest.raises(ValueError):
        release.Pulse(links, version=0)


@pytest.mark.parametrize("pulse", [None, {"force_n": [1, 0, 0]}])
def test_idle_exposures_leave_room_for_two_recent_pictures(tmp_path, monkeypatch, pulse):
    from streamrua.v05.dojo import device

    sensors = _Sensors("anonymous")
    requests = []
    stamp = 1_000_000_000
    monkeypatch.setattr(device, "time", SimpleNamespace(monotonic_ns=lambda: stamp))

    def advance(op, **fields):
        assert fields["pulse"] == (None if requests else pulse)
        requests.append(fields["capture"])
        header, buffers = sensors._packet(fields["step"])
        if not fields["capture"]:
            buffers = (buffers[0], None, None, None)
        return header, buffers

    sensors.call = advance
    with closing(Device(sensors, tmp_path)) as env:
        if pulse:
            env.schedule_pulse(pulse)
        stamp += 119_999_999
        env.hold()
        assert not env.film_due() and env.exposure() is None
        stamp += 1
        env.hold()
        assert not env.film_due() and env.exposure().ns == stamp
        assert requests == ["", "head"]


def test_native_head_and_legacy_pair_keep_identical_head_bytes(monkeypatch):
    class Config(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    registry = {}
    monkeypatch.setitem(sys.modules, "omegaconf", SimpleNamespace(open_dict=nullcontext))
    monkeypatch.setitem(
        sys.modules, "env.camera_manager.camera_manager", SimpleNamespace(REAL_MAP=registry)
    )
    clock = iter((0, 1, 2, 3, 4, 4))
    monkeypatch.setitem(
        sys.modules,
        "env.camera_manager.capture.render_sync",
        SimpleNamespace(dispatcher_time=clock.__next__, zero_delay_active=lambda: True),
    )
    config = Config(
        cam_left_wrist={}, cam_right_wrist={}, cam_head=CALIBRATION, annotator=Config()
    )
    depth = np.ones((480, 640), dtype="<f4")
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb[0, 0] = 255
    channels = {"cam_head": dict(CALIBRATION, color=rgb, depth=depth)}
    env = SimpleNamespace(
        camera_manager=SimpleNamespace(init_config=config),
        physx_monitor_enabled=False,
        obs_manager=SimpleNamespace(
            render_for_capture=lambda: None, get_obs=lambda **kw: [{"vision": channels}]
        ),
        is_episode_end=lambda: False,
    )
    server._cameras(env)
    assert set(config) == {"cam_head", "annotator"} and config.cam_head == CALIBRATION
    assert not registry and "cam_film" not in config.annotator
    headers, blocks = [], []
    monkeypatch.setattr(native, "send", lambda conn, data: headers.append(data))
    native._deliver(
        SimpleNamespace(sendall=blocks.append), "open", SimpleNamespace(env=env), 0, mode="head"
    )
    assert headers[0]["has_image"] and not headers[0]["has_film"]
    assert "film" not in headers[0] and "film_size" not in headers[0]
    assert [bytes(block) for block in blocks] == [rgb.tobytes(), depth.tobytes()]

    size = (32, 16)
    server._cameras(env, server.Rendering(size, "oblique", True, True))
    assert config.annotator.cam_film["enabled"] and registry["v04_film"]["resolution"] == size
    channels["cam_film"] = dict(CALIBRATION, color=rgb[:16, :32])
    _, _, fields, images = server._sensors(env, size, True)
    assert fields["head"] == headers[0]["head"] and fields["film_size"] == list(size)
    assert len(images) == 3 and images[:2] == tuple(blocks)
    with pytest.raises(RuntimeError, match="fresh"):
        server._sensors(env, None, True)


@pytest.mark.parametrize("capture", ["both", "film"])
def test_live_worker_rejects_spectator_before_advancing(monkeypatch, capture):
    requests = iter(
        [
            {"op": "open", "scene": {}, "replay": False},
            {"op": "advance", "step": 1, "capture": capture},
        ]
    )
    modes = []
    monkeypatch.setattr(native, "receive", lambda conn: next(requests))
    monkeypatch.setattr(native, "_create", lambda *a: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(native, "_reset", lambda *a: (SimpleNamespace(snapshot=dict), {}))
    monkeypatch.setattr(native, "_deliver", lambda *a, mode, **kw: modes.append(mode))
    with pytest.raises(ValueError, match="head RGB-D"):
        native._session(None, None, None, 0)
    assert modes == ["head"]


def test_live_client_refuses_spectator_bytes_before_reading(monkeypatch):
    client = SimpleNamespace(conn=None, replay=False)
    monkeypatch.setattr(native_session, "send", lambda *a: None)
    monkeypatch.setattr(
        native_session, "receive", lambda conn: {"op": "open", "has_film": True}
    )
    monkeypatch.setattr(native_session, "read_exact", lambda *a: pytest.fail("unexpected read"))
    with pytest.raises(RuntimeError, match="spectator channel"):
        native_session.Session.call(client, "open")


def test_live_bind_needs_no_tripod_and_pose_replay_accepts_legacy_metadata(
    tmp_path, monkeypatch
):
    sensors = _Sensors("fixture")
    sensors.close = lambda: None
    monkeypatch.setattr(release, "VIEWS", {})
    monkeypatch.setattr(release, "Session", lambda root, scene: sensors)
    with ExitStack() as stack:
        env, _, _ = release.bind("d2", tmp_path, 0, stack)
        env.start(env.parse("L JOINT 0.01 0 0 0 0 0 100 1"))
        assert env.tick()
        env.hold()
    assert release.sample_times(tmp_path) == list(range(1000, 1021))
    receipts = (tmp_path / "exposures.jsonl").read_text().splitlines()
    assert len(receipts) == 3 and all(json.loads(r)["film_sha256"] is None for r in receipts)
    path = tmp_path / "dojo.json"
    audit = json.loads(path.read_text())
    assert audit["film_camera"] is None and audit["head_camera"] == CALIBRATION
    rgb = bytes(3 * SIZE[0] * SIZE[1])

    class Replay:
        def __init__(self, root, scene, view, *, replay):
            assert replay and root == tmp_path and scene == audit["scene"]
            self.setup = {"audit": audit}

        def call(self, op, *, sample, index, view):
            assert op == "render" and tuple(sample["arms"]) == SIDES
            assert set(sample["rigid"]) == {"fixture"}
            header = {"step": index, "film_size": SIZE, "film": CALIBRATION}
            return header, (None, None, None, rgb)

        def close(self):
            pass

    monkeypatch.setattr(release, "Session", Replay)
    tripod = ((0, 0, 1.265), (0, 0, 0))
    for legacy in (False, True):
        if legacy:
            path.write_text(json.dumps(dict(audit, film_camera=CALIBRATION)))
        frames = release.render_samples(tmp_path, [0, 7, 20], tripod)
        assert [(i, im.size) for i, im in frames] == [(0, SIZE), (7, SIZE), (20, SIZE)]


def test_audit_rejects_discontinuous_clock_and_mismatched_receipts(tmp_path):
    (tmp_path / "dojo.json").write_text('{"clock_origin":50}')
    with gzip.open(tmp_path / "solver.jsonl.gz", "wb") as out:
        out.write(encode([{"clock": 50, "ns": 12}]))
        out.write(encode([{"clock": 50 + i, "ns": 12 + i} for i in range(10)]))
    with pytest.raises(ValueError, match="discontinuous"):
        release.sample_times(tmp_path)
    (tmp_path / "states.jsonl").write_text(
        '{"step":0,"state":{"solver_sha256":"wrong"}}\n'
    )
    with pytest.raises(ValueError, match="receipt"):
        release.sample_times(tmp_path)


def test_pose_replay_verifies_double_cover_and_detects_wrong_link():
    p = [0.2, -0.1, 0.81, 1, 0, 0, 0]
    Solver._verify([p], [[*p[:3], -1, 0, 0, 0]])
    with pytest.raises(RuntimeError, match="disagrees"):
        Solver._verify([p], [[0.21, *p[1:]]])


def _facing_x5(x, y):
    """Horizontal TCPs at (+/-x, -200-/+y, 160), pointing at one another."""
    joints = {}
    for side, sign in zip(SIDES, (1, -1), strict=True):
        point = np.array([dual.SHIFT[side] - sign * x, -200 + sign * y, 160]) / 1000
        angles = pose.inverse(point, np.diag([sign, sign, 1]), np.zeros(6))
        joints[side] = np.r_[angles, 0.0, 0.0]
    return joints


def _x5_refs(end, sides=SIDES):
    return {s: (end[s][None, :6], [10 / 54]) for s in sides}


def test_pair_sweeps_between_safe_endpoints_without_moving_or_retiming():
    heading = dict.fromkeys(SIDES, 0.0)
    first, last = _facing_x5(8, 22), _facing_x5(8, -22)
    for side in SIDES:
        assert max(abs(first[side] - last[side])) < pose.MAX_TICK_JOINT_RAD
    for q in (first, last):
        dual.check_pair(q, q, _x5_refs(q), heading)
    for moving in (SIDES, ("left",), ("right",)):
        with pytest.raises(ValueError, match="inter-arm clearance.*tick 1"):
            dual.check_pair(first, first, _x5_refs(last, moving), heading)
    for side in SIDES:
        np.testing.assert_array_equal(first[side], _facing_x5(8, 22)[side])
    # X5A fingertips project 12.57 mm beyond TCP. 26 mm leaves 0.86 mm.
    close = _facing_x5(13, 0)
    dual.check_pair(close, close, _x5_refs(close), heading)
    for x in (12, 0):
        unsafe = _facing_x5(x, 0)
        with pytest.raises(ValueError, match="inter-arm clearance"):
            dual.check_pair(unsafe, unsafe, _x5_refs(unsafe), heading)


def test_pair_uses_individual_measured_slides_and_idle_targets():
    heading = dict.fromkeys(SIDES, 0.0)
    start = _facing_x5(8, 12)
    refs = _x5_refs(start, ("left",))
    dual.check_pair(start, start, refs, heading)
    # The same total gap only obstructs the other hand on one side.
    other = _facing_x5(8, 12)
    other["right"][6] = 0.010
    dual.check_pair(other, start, refs, heading)
    blocked = _facing_x5(8, 12)
    blocked["right"][7] = 0.010
    for measured, applied in ((blocked, start), (start, blocked)):
        with pytest.raises(ValueError, match="inter-arm clearance"):
            dual.check_pair(measured, applied, refs, heading)
    with pytest.raises(ValueError, match="inter-arm clearance"):
        dual.check_pair(
            start, start, refs, heading, drives={"left": 10 / 54, "right": 1}
        )
    with pytest.raises(ValueError, match="inter-arm clearance"):
        dual.check_pair(start, _facing_x5(8, -12), refs, heading)
    with pytest.raises(ValueError, match="Missing right"):
        dual.check_pair({"left": start["left"]}, start, refs, heading)
    with pytest.raises(ValueError, match="Unsynchronized"):
        dual.check_pair(
            start, start, dict(refs, right=(np.zeros((2, 6)), [0, 0])), heading
        )


def test_pair_respects_heading_and_synchronized_separation_before_opening():
    heading = dict.fromkeys(SIDES, 0.0)
    start, away = _facing_x5(8, 12), _facing_x5(30, 12)
    refs = {s: (np.tile(away[s][:6], (2, 1)), [10 / 54, 1.0]) for s in SIDES}
    dual.check_pair(start, start, refs, heading)
    for side in SIDES:
        heading[side] = 0.05
        start[side][0] -= heading[side]
        refs[side][0][:, 0] -= heading[side]
    dual.check_pair(start, start, refs, heading)
    with pytest.raises(ValueError, match="inter-arm clearance"):
        dual.check_pair(
            start, start, {s: (q, [1, 1]) for s, (q, _) in refs.items()}, heading
        )


def test_pair_rejection_is_atomic_before_issuing_any_motor_packet(tmp_path):
    sensors = _Sensors("unobserved")
    with closing(Device(sensors, tmp_path)) as env:
        first = env.state()
        shared = "MOVEJ6 0 -200 80 0 0 0 100 60"
        for side in ("L", "R"):
            env.start(env.parse(f"{side} {shared}"))
            env.interrupt()
        with pytest.raises(ValueError, match="inter-arm clearance"):
            env.start(env.parse(f"L {shared} & R {shared}"))
        assert env.state() == first
        assert env.remaining() == 0 and not sensors.calls
