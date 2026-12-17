"""CPU-only protocol, measurement and evidence checks. No model or episode."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from streamrua.v05.libero import motion
from streamrua.v05.libero.adapter import INSTRUCTIONS, replay_frames
from streamrua.v05.libero.score import (
    MOVING,
    _grasp,
    _measurements,
    correction,
    evaluate,
)
from streamrua.v05.libero.trace import Recorder, digest, restore
from streamrua.v05.libero.vision import VIEWS, Pinhole, describe


def test_all_axes_and_drive_fields_are_mandatory():
    line = "MOVE 345 -16 254 91 -13 14 95 70"
    move = motion.parse(line)
    assert move == motion.Move(345, -16, 254, 91, -13, 14, 95, 70)
    for i, value in enumerate(line.split()):
        with pytest.raises(ValueError):
            motion.parse(" ".join(line.split()[:i] + line.split()[i + 1 :]))
        with pytest.raises(ValueError):
            motion.parse(line.replace(value, "nan"))
    for invalid in (
        line + " 1",
        line + "\nEND",
        line[:-2] + "75",
        line.replace("95", "0"),
    ):
        with pytest.raises(ValueError):
            motion.parse(invalid)
    for hidden in ("milk", "orange", "tray", "basket", "牛奶", "橙汁", "托盘"):
        assert hidden not in INSTRUCTIONS.lower()


def test_rejection_preserves_authority_and_interrupt_freezes_drive(monkeypatch):
    def unreachable(*_):
        raise ValueError("IK")

    monkeypatch.setattr(motion, "_path", unreachable)
    controller = object.__new__(motion.Motion)
    current = np.eye(4)
    controller.path = [current]
    controller.robot = SimpleNamespace(
        integral=np.ones(6),
        site_now=lambda: (None, current),
        level=lambda: 0.6,
        grip_goal=1.0,
        hold=None,
    )
    with pytest.raises(ValueError, match="IK"):
        controller.start(None)
    assert controller.path[0] is current and controller.robot.grip_goal == 1.0
    assert np.all(controller.robot.integral == 1)
    controller.interrupt()
    assert controller.path == []
    assert controller.robot.hold is current and controller.robot.grip_goal == 0.6
    assert not np.any(controller.robot.integral)
    with pytest.raises(RuntimeError, match="No active"):
        controller.command(hold=False)


def test_cue_requires_motion_encoders():
    base, moving = np.zeros(3), np.array([0.019, 0.0, 0.0])
    assert motion.edit_due(1, True, base, moving)
    assert not motion.edit_due(1, False, base, moving)
    assert not motion.edit_due(1, True, base, moving * 0.8)
    assert not motion.edit_due(2, True, base, moving)


def test_pinhole_round_trip():
    pin = Pinhole(4.0, np.eye(4))
    depth = np.full((3, 3), 0.5)
    points = pin.cloud(depth)
    assert points[4].tolist() == pytest.approx([0, 0, 500])
    assert points[0].tolist() == pytest.approx([-125, -125, 500])
    for i, xyz in enumerate(points):
        assert pin.pixel(xyz, depth.shape) == (i % 3, i // 3)


def test_measurement_is_rederived_from_pixels(tmp_path):
    pytest.importorskip("cv2")
    folder = tmp_path / "depth"
    folder.mkdir()
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [0.45, 0, 1.0]
    pin = Pinhole(512.0, pose)
    depth = np.ones((512, 512), dtype=np.float32)
    depth[235:245, 250:264] = 0.947
    text, _, measurements = describe(0, [(pin, depth)] * 2)
    assert len(measurements) == 1
    assert measurements[0]["high"] == pytest.approx(53, abs=0.001)
    record = {"previous_step": None, "measurements": text, "patches": measurements}
    packet = {"evidence": json.dumps(record)}
    for view in VIEWS:
        packet[view] = depth
        packet[view + "_camera_to_arm"] = pose
        packet[view + "_focal"] = pin.focal
    path = folder / "000000.npz"
    np.savez(path, **packet)
    assert _measurements(tmp_path)[0]["measurements"] == text
    depth[:] = 1.0
    np.savez(path, **packet)
    with pytest.raises(ValueError, match="Optical measurements"):
        _measurements(tmp_path)


def test_only_fresh_explicit_model_correction_counts():
    a = {
        "version": 2,
        "start": 9,
        "last": 11,
        "seq": 2,
        "index": 0,
        "image_step": 6,
        "rgb": "image-1",
        "measured_xy_mm": [10, 0],
        "audit_xy_mm": [9, 0],
        "command_xy_mm": [10, 0],
    }
    b = {
        "version": 2,
        "start": 17,
        "last": 20,
        "seq": 3,
        "index": 0,
        "image_step": 12,
        "rgb": "image-2",
        "measured_xy_mm": [20, 0],
        "audit_xy_mm": [19, 0],
        "command_xy_mm": [21, 0],
    }
    pair = correction([a, b], 19)[0]
    assert pair["explicit_correction"]
    assert pair["new_offset_from_body_mm"] == [2, 0]
    assert pair["new_offset_from_measurement_mm"] == [1, 0]
    for change in (
        {"seq": 2},
        {"version": 1},
        {"rgb": "image-1"},
        {"image_step": 10},
    ):
        assert not correction([a, {**b, **change}], 19)
    for change in (
        {"command_xy_mm": [10, 0]},
        {"command_xy_mm": [2, 0]},
        {"audit_xy_mm": [12, 0]},
    ):
        assert not correction([a, {**b, **change}], 19)[0]["explicit_correction"]
    assert not correction([a, b], 14)


def test_stability_needs_both_pad_contacts_for_every_solver_sample():
    ids = {"pads": [1, 2], "mat": 3, "props": {MOVING: [4]}}

    def sample(step):
        z = 0.06 if step else 0
        item = {
            "pos": [0, 0, z],
            "mat": not step,
            "left_pad": bool(step),
            "right_pad": bool(step),
        }
        state = {
            "eef": [0, 0, z],
            "opening_mm": 43.0,
            "orientation": np.eye(3).tolist(),
            "audit": {"objects": {MOVING: item}, "slide_v": 0},
            "substeps": [{"pairs": [[1, 4], [4, 2]]} for _ in range(25)],
        }
        return {"step": step, "state": state}

    rows = [sample(s) for s in range(11)]
    assert _grasp(rows, ids)["stable"]
    rows[-1]["state"]["substeps"][1]["pairs"].pop()
    assert not _grasp(rows, ids)["stable"]
    rows[-1] = sample(10)
    rows[-1]["state"]["eef"][1] = 0.010
    assert not _grasp(rows, ids)["stable"]


def test_substep_timestamp_is_taken_after_native_return(monkeypatch):
    from streamrua.v05.libero import trace

    calls = []
    data = SimpleNamespace(
        time=1.0,
        qpos=np.zeros(9),
        ctrl=np.zeros(9),
        contact=SimpleNamespace(geom=np.array([[1, 3]])),
    )
    recorder = object.__new__(Recorder)
    recorder.sim = SimpleNamespace(data=data, arm_qpos=np.arange(7), finger_qpos=[7, 8])
    recorder.samples = []

    def native():
        data.time += 0.002
        calls.append("integrate")

    def clock():
        calls.append("host")
        return 100

    recorder.native = native
    monkeypatch.setattr(trace.time, "monotonic_ns", clock)
    recorder._substep()
    assert calls == ["integrate", "host"]
    assert recorder.samples[0]["contact_time"] == 1
    assert recorder.samples[0]["sim_time"] == 1.002
    assert recorder.samples[0]["host_ns"] == 100


def test_reconstruction_refuses_invented_pose(tmp_path):
    pytest.importorskip("mujoco")
    with pytest.raises(ValueError, match="hash mismatch"):
        restore(None, None, {"qpos": [0.0], "qpos_sha256": digest([1.0])})
    with pytest.raises(ValueError, match="strictly increasing"):
        list(replay_frames(tmp_path, [4, 4]))
    assert not evaluate(tmp_path)["success"]
