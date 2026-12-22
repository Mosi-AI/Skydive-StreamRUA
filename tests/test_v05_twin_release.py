"""Isolated counterexamples for sensor interpretation and post-run checks.

Fixtures below are arrays for unit tests, never experiments or renderer input.
No environment is constructed and no movement is scheduled.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from dataclasses import asdict

import numpy as np
import pytest

from streamrua.v05.twin.assessment import History, _microphone, _pause, _pot, pad_loads
from streamrua.v05.twin.feedback import FILE, HZ, SUBSTEPS
from streamrua.v05.twin.provenance import forward
from streamrua.v05.twin.showcase import compatible, parse_motion, parts
from streamrua.v05.twin.telemetry import dtype, read
from streamrua.v05.twin.vision import surfaces


def test_drive_profile_rejected_before_scene_creation(tmp_path, monkeypatch):
    from streamrua.v05.twin.release import bind

    with ExitStack() as stack:
        monkeypatch.setenv("STREAMRUA_ROBOTWIN_CONTROLLER", "invalid")
        with pytest.raises(ValueError, match="upstream or balanced"):
            bind("t1", tmp_path, 0, stack)
        monkeypatch.setenv("STREAMRUA_ROBOTWIN_CONTROLLER", "balanced")
        with pytest.raises(ValueError, match="upstream or balanced"):
            bind("t2", tmp_path, 0, stack, controller="invalid")
    assert not list(tmp_path.iterdir())


def _idle(count):
    from scipy.spatial.transform import Rotation

    samples = np.zeros(count, dtype(1, 0))
    samples["body"][:, 0, 3] = 1
    for i, (position, matrix) in enumerate(forward(samples["q"].astype(float))):
        samples["links"][:, :, i, :3] = position
        q = Rotation.from_matrix(matrix.reshape(-1, 3, 3).copy()).as_quat()
        samples["links"][:, :, i, 3:] = np.roll(q, 1, axis=-1).reshape(-1, 2, 4)
    return samples


def _fixture():
    n = 651
    h = History.__new__(History)
    h.data = _idle(n)
    h.times = 1_000_000_000 + np.arange(n) * 4_000_000
    h.pose = h.data["body"][:, 0]
    h.position = h.pose[:, :3]
    h.position[:, 2] = 1
    h.controls = [
        {
            "hold": True,
            "step": i, "seq": 3, "index": 0, "done": True,
            "state": {
                "eef": [-0.2, 0, 0],
                "right_eef": [0.2, 0, 0],
                "native_tcp_world_m": [[0, 0, 0], [0, 0, 0]],
                "native_gripper": [0.83, 0.17],
            },
        }
        for i in range(1 + (n - 1) // SUBSTEPS)
    ]
    h.schema = {
        "bodies": ["body"],
        "references_m": {
            "contact": [["body", [0, 0, 0]]] * 2,
            "functional": [["body", [0, 0, 0]]],
        },
    }
    h.lift = SUBSTEPS
    h.flight = slice(h.lift, None)
    h.airborne = np.arange(n) >= h.lift
    h.clearance = 0.055 * h.airborne
    h.weight = 0.2
    h.loads = np.repeat(np.where(h.airborne, 0.1, 0)[:, None], 2, axis=1)
    h.touch = h.loads > 0
    h.table = np.where(h.airborne, 0, h.weight)
    h.residual = np.zeros(n)
    h.events = [
        {"event": "final", "turn_id": 2, "step": 3, "onset_ns": h.times[50], "final_ns": h.times[75]},
        {"event": "paused", "turn_id": 2, "step": 3, "ns": h.times[75] + 1},
        {"event": "final", "turn_id": 3, "step": 22, "final_ns": h.times[550]},
        {"event": "resumed", "turn_id": 3, "step": 22, "ns": h.times[550] + 1},
    ]
    return h


def test_contact_only_is_not_bilateral_support():
    h = _fixture()
    h.position[50:, 2] += 0.001
    h.position[-30:, 1] = 0.1
    checks, _, native = _pot(h)
    assert checks["continuous_bilateral_load"]
    assert not native["left_tcp"]
    h.loads[h.flight] = [h.weight, 0]
    checks, _, _ = _pot(h)
    assert checks["continuous_bilateral_contact"] and checks["momentum_consistent"]
    assert not checks["continuous_bilateral_load"]
    h.residual[-100:] = 0.08
    assert not h.common()[0]["momentum_consistent"]


def test_real_pause_requires_progress_unchanged_drives_and_bounded_drift():
    h = _fixture()
    h.position[50:, 2] += 0.001
    h.position[-30:, 1] = 0.1
    angles = np.zeros(len(h.data))
    checks, metrics = _pause(h, angles)
    assert all(checks.values()) and metrics["hold_wall_s"] >= 1.5
    h.controls[7]["hold"] = False
    assert not _pause(h, angles)[0]["no_early_resume"]
    h.controls[7]["hold"] = True
    h.data["drive"][95, 1, 8] = 0.025
    assert not _pause(h, angles)[0]["no_early_resume"]
    h.position[240, 0] += 0.006
    assert not _pause(h, angles)[0]["pause_drift_and_tilt"]
    h.times[350:550] = h.times[350]
    h.times[550:] += 1_000_000_000
    assert not _pause(h, angles)[0]["physical_hold_1_5s"]


def _handover(donor):
    h = _fixture()
    h.events[2]["final_ns"] = h.times[160]
    h.events[2]["ns"] = h.times[160] + 1
    receiver = 1 - donor
    h.position[:170, 0] = 0.1 * (2 * donor - 1)
    h.position[200:, 0] = -h.position[0, 0]
    h.loads[:] = 0
    h.loads[25:180, donor] = h.weight
    h.loads[180:200] = h.weight / 2
    h.loads[200:, receiver] = h.weight
    h.touch = h.loads > 0
    h.pads = np.repeat((h.loads * 10)[..., None], 2, axis=-1)
    h.data["impulse"][:, 0, :4:2, 0] = h.pads[:, :, 0] / HZ
    h.data["impulse"][:, 0, 1:4:2, 0] = -h.pads[:, :, 1] / HZ
    h.data["points"][:, 0, :4] = h.pads.reshape(-1, 4) > 0
    return h


@pytest.mark.parametrize("donor", [0, 1])
def test_handover_reversal_overlap_and_loss(donor):
    h = _handover(donor)
    checks, metrics, _ = _microphone(h)
    assert all(checks.values()) and metrics["longest_overlap_ms"] == 80
    assert metrics["nearest"] == ("left", "right")[donor]
    # Both pads can touch from the same side. This is not an opposing grasp.
    h.data["impulse"][180, 0, 2 * donor + 1, 0] *= -1
    assert not _microphone(h)[0]["common_constraint_80ms"]
    h.touch[235] = False
    h.table[235] = h.weight
    checks, _, _ = _microphone(h)
    assert not checks["no_return_to_table"] and not checks["uninterrupted_contact"]
    h.touch[-10:, donor] = True
    assert not _microphone(h)[0]["receiver_only_one_second"]


def test_unloaded_acceleration_and_damping_do_not_count_as_load():
    data = np.zeros(30, dtype(1, 0))
    schema = {"gravity": [0, 0, -9.81], "pad_mass_kg": 0.5, "pad_damping": 0.05}
    data["pad_accel"][..., 2] = 1.2
    data["pad_velocity"][..., 2] = -0.07
    data["wrench"][..., 2] = 0.5 * (1.2 + 9.81 * (1 - 0.05 / HZ) - 0.05 * 0.07)
    np.testing.assert_allclose(pad_loads(schema, data), 0, atol=1e-6)
    data["wrench"][:, 0, 1, 2] += 0.2
    np.testing.assert_allclose(pad_loads(schema, data)[:, 0, 1], 0.2, atol=1e-6)


def test_unlabelled_depth_includes_achromatic_surfaces():
    pytest.importorskip("cv2")
    rgb = np.full((480, 640, 3), 90, dtype=np.uint8)
    depth = np.full((480, 640), 1000.0)
    depth[180:210, 200:320] = 920
    intrinsic = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]])
    extrinsic = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1]])
    msg = surfaces(0, rgb, depth, intrinsic, extrinsic, 0)
    assert "UV 200,180..319,209" in msg and "Z 80.0..80.0" in msg
    assert "sections" in msg and "RGB [90, 90, 90]" in msg


def test_numeric_dual_protocol_is_independent_of_layout():
    for line, selected in (
        ("MOVE L 0 1 2 3 20 4", (True, False)),
        ("MOVE6 R 0 1 2 3 4 5 30 6", (False, True)),
        ("MOVE LR 0 1 2 3 20 4 5 6 7 30 8", (True, True)),
    ):
        move = parse_motion(line, True)
        assert tuple(p is not None for p in parts(move)) == selected
        assert compatible(move, (20, 30)) and not compatible(move, (80, 80))
        json.dumps(asdict(move), allow_nan=False)
    for line in ("LIFT", "PICK R", "MOVE near 1 2 3 4 5 6", "MOVE L 1 2 3 4 nan 1"):
        with pytest.raises(ValueError):
            parse_motion(line, True)


def test_clock_and_substep_digest_detect_missing_or_changed_data(tmp_path):
    values = _idle(SUBSTEPS + 1)
    feedback = tmp_path / FILE
    feedback.write_bytes(values.tobytes())
    first = {
        "schema": "twin.asset.1", "hz": HZ, "reset_ns": 10, "object_dof": 0,
        "bodies": ["body"], "fields": [[k, t, list(d)] for k, t, d in values.dtype.descr],
    }
    with (tmp_path / "states.jsonl").open("w") as fp:
        for i, block in enumerate((values[:1], values[1:])):
            state = {
                "physics_steps": i * SUBSTEPS, "sim_time": i / 10,
                "qpos": [0] * 9, "right_qpos": [0] * 9, "qvel": [0] * 9, "right_qvel": [0] * 9,
                "solver_sha256": hashlib.sha256(block.tobytes()).hexdigest(),
            }
            if not i:
                state["instrument"] = first
            print(json.dumps({"step": i, "begin": 11 + i, "end": 11 + 50 * i, "state": state}), file=fp)
    clocks = tmp_path / "physics-clock.jsonl"
    clocks.write_text(json.dumps({"step": 1, "end_ns": list(range(20, 45))}))
    assert read(tmp_path)[1][0] == 10
    values["body"][8, 0, 2] = 0.04
    feedback.write_bytes(values.tobytes())
    with pytest.raises(ValueError, match="solver interval"):
        read(tmp_path)
    clocks.write_text(json.dumps({"step": 1, "end_ns": [20] * SUBSTEPS}))
    with pytest.raises(ValueError, match="timestamps"):
        read(tmp_path)


def test_pause_distinguishes_a_completed_segment_from_an_interruption():
    h = _fixture()
    h.events[1]["reason"] = "pause"
    h.controls[3].update(hold=False, done=True)
    h.data["velocity"][25:61, 0, 2] = 0.02
    angles = np.zeros(len(h.data))
    _, natural = _pause(h, angles)
    assert natural["stop_cause"] == "segment_completed"
    assert natural["stopped_ns"] == h.times[61]
    assert natural["first_hold_sample_ns"] == h.times[76]
    h.controls[3]["done"] = False
    h.events.append({
        "event": "interrupt", "reason": "pause", "step": 3, "seq": 3,
        "index": 0, "ns": h.times[75],
    })
    _, interrupted = _pause(h, angles)
    assert interrupted["interrupt_ns"] == h.times[75]
    assert interrupted["stop_cause"] == "pause_interrupt"
    h.events[-1]["reason"] = "operator stop"
    assert _pause(h, angles)[1]["stop_cause"] == "other_interrupt"


def test_audio_evidence_excludes_unplayed_output(tmp_path):
    import wave

    from streamrua.v05.twin.assessment import _playback

    answers = tmp_path / "answers"
    answers.mkdir()
    values = np.zeros(960, "<i2")
    values[160:] = 700
    with wave.open(str(answers / "8.wav"), "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        target.writeframes(values.tobytes())
    play = {
        "samples": len(values), "turn_id": 2, "reply_id": 8, "cancelled": True,
        "intervals": [[1_000_000_000, 1_060_000_000, len(values)]],
    }
    stats = _playback(tmp_path, play, 1_030_000_000)
    assert stats["cancelled_overlapping_pcm"] and stats["first_voiced_ns"] == 1_010_000_000
    assert stats["pcm_samples_after_onset"] == 480
    assert stats["pcm_blocks_starting_after_onset"] == 1
    assert stats["onset_to_last_pcm_ms"] == pytest.approx(29.9375)
    assert not _playback(tmp_path, play, 1_070_000_000)["cancelled_overlapping_pcm"]
    assert not _playback(tmp_path, dict(play, samples=0, intervals=[]), 1_030_000_000)["voiced"]
    with pytest.raises(ValueError, match="Unaccounted"):
        _playback(tmp_path, dict(play, samples=9999), 1_030_000_000)
