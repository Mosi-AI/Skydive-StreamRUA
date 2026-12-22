"""Offline contracts only. No policy, voices, model inference or task rollout."""

import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from streamrua.v05.libero import kitchen, release, trace, vision
from streamrua.v05.libero.adapter import Adapter
from streamrua.v05.libero.observer import _defocus
from streamrua.v05.libero.review import PairedWindow
from streamrua.v05.libero.showcase import WristPanda
from streamrua.v05.runtime.physical import HandReading, PhysicalMemory


def test_paired_views_and_external_disturbance_do_not_choose_a_target():
    assert release.window_type("l1") is release.window_type("l2") is PairedWindow
    flags = []
    env = NS(perturb=lambda log, version, active: flags.append(active))
    loaded = NS(contact="contact", last_release=None)
    previous = NS(contact="free", last_release=NS(action=(1, 2, 3)))
    current = NS(contact="free", last_release=NS(action=(2, 4, 5)))
    for state in (loaded, current, previous):
        release.disturb("l1", env, None, 2, True, state)
        release.disturb("l2", env, None, 2, True, state)
    release.disturb("l1", env, None, 2, False, previous)
    assert flags == [False, False, True, False]


def test_bidirectional_depth_surface_mapping_has_no_semantic_input():
    pytest.importorskip("cv2")
    pose = np.eye(4)
    pose[:3, 3] = (0.4, 0.0, -0.4)
    pin = vision.Pinhole(500, pose)
    depth = np.full((128, 128), 0.6, np.float32)
    depth[29:69, 38:85] = 0.5
    surfaces = list(vision.visible_surfaces(pin, depth))
    assert len(surfaces) == 2
    for uv, center, _ in surfaces:
        assert pin.pixel(center, depth.shape) == pytest.approx(uv, abs=1)
    assert surfaces[1][1][2] == pytest.approx(100, abs=0.1)
    pair = [(pin, depth)] * 2
    text, _, tracks = vision.describe(15, pair, profile="surfaces")
    assert "overhead" in text and "side" in text and not tracks
    with pytest.raises(ValueError, match="profile"):
        vision.describe(15, pair, profile="other")


def test_opposed_pressure_keeps_custody_through_edit_and_detects_loss(monkeypatch):
    obj = object.__new__(WristPanda)
    memory = PhysicalMemory()
    raw = HandReading((401, 10, 55), 15, 10)
    monkeypatch.setattr(Adapter, "read_hand", lambda _: raw)
    old = NS(version=1, seq=1, index=0)
    new = NS(version=2, seq=2, index=0)

    def sample(step, forces, *, opening=False):
        obj._opening = opening
        obj._pressure = lambda: (np.abs(forces), forces)
        command = old if step <= 1 else new
        return memory.sample(step, obj.read_hand(), command, str(command.version))

    assert sample(0, (-4, 4)).contact == "touch"
    original = sample(1, (1, 1)).grasp
    assert original.action == (1, 1, 0)
    assert sample(2, (2, 2)).grasp == original
    assert sample(3, (0, 0), opening=True).contact == "opening"
    assert sample(4, (0, 0)).last_release == original
    assert sample(5, (2, 2)).grasp.action == (2, 2, 0)
    loss = sample(6, (0, 0))
    assert loss.contact == "lost" and loss.last_release == original


def test_zero_drive_ignores_self_pressure_but_preserves_external_touch(monkeypatch):
    def force(model, data, i, out):
        out[0] = data.contact[i].force

    def pair(a, b, load):
        return NS(geom=(a, b), frame=np.array([1.0, 0, 0]), force=load)

    monkeypatch.setitem(sys.modules, "mujoco", NS(mj_contactForce=force))
    obj = object.__new__(WristPanda)
    obj._pads = (0, 1)
    obj._gripper_ids = frozenset({0, 1, 2})
    obj._opening = False
    data = NS(
        geom_xpos=np.array([[-0.005, 0, 0], [0.005, 0, 0]]),
        contact=[pair(0, 1, 0.498), pair(2, 1, 0.51)],
    )
    obj.sim = NS(model=None, data=data)
    raw = HandReading((645, 45, 285), 0.9996, 0)
    monkeypatch.setattr(Adapter, "read_hand", lambda _: raw)
    assert obj.read_hand().contact == "free"
    # A pad on a different effector has its own contact geom. Its force
    # survives self-contact filtering even at the same jaw drive and gap.
    data.contact.append(pair(0, 3, 1.5))
    assert obj.read_hand().contact == "touch"
    assert obj._pressure()[0].tolist() == [1.5, 0]
    data.contact.append(pair(4, 1, 2.0))
    assert obj._pressure()[1].tolist() == [1.5, 2.0]


@pytest.fixture
def instrumented_panda():
    from streamrua.v05.libero.proprioception import InstrumentedPanda

    # Only geometry belonging to this robot can be looked up.
    ids = {f"robot0_link{i}_collision": i for i in range(8)}
    ids.update(
        {
            f"gripper0_right_{part}_collision": 8 + i
            for i, part in enumerate(("hand", "finger1", "finger2", "finger1_pad", "finger2_pad"))
        }
    )
    data = NS(ctrl=np.zeros(9), contact=NS(geom=[]))
    tcp = np.eye(4)
    tcp[:3, 3] = [0.399, 0.002, 0.1]
    robot = NS(motors=np.arange(1, 8), torque_max=np.array([80] * 4 + [12] * 3))

    def start(move):
        if move is None:
            raise ValueError("rejected")

    def tick():
        raw.step += 1
        return raw.done

    model = NS(geom=lambda name: NS(id=ids[name]))
    raw = NS(
        step=0, done=False, stopped=False, start=start, interrupt=lambda: None,
        tick=tick, hold=tick, failed=lambda: raw.stopped, info={}, instructions="Panda",
        sim=NS(model=model, data=data, tcp=lambda: tcp), motion=NS(robot=robot),
        proprioception=lambda: "TCP", read_hand=lambda: "free",
    )
    return InstrumentedPanda(raw), raw, data


@pytest.mark.parametrize("case", ["l1", "l2"])
def test_release_exposes_the_same_body_protocol_without_touching_legacy(
    case, instrumented_panda, monkeypatch, tmp_path
):
    from streamrua.v05.libero.handoff import runtime

    expected, raw, _ = instrumented_panda
    closed = []
    raw.close = lambda: closed.append("env")
    raw.recorder = NS(record_integration=lambda root: {"format": "native"})
    camera = NS(close=lambda: closed.append("camera"))
    monkeypatch.setattr(release.showcase, "camera", lambda root: camera)
    monkeypatch.setattr(kitchen, "Kitchen", lambda root, seed: raw)
    monkeypatch.setattr(runtime, "Table", lambda root, seed: raw)
    with ExitStack() as stack:
        env, view, _ = release.bind(case, tmp_path, 0, stack)
        assert env.info["integration"] == {"format": "native"}
        assert env.instructions == env.info["sensor_protocol"] == expected.instructions
        assert view is camera and env.proprioception() == expected.proprioception()
        assert raw.instructions == "Panda" and raw.proprioception() == "TCP"
    assert closed == ["camera", "env"]


def test_public_body_sites_exclude_self_and_disclose_only_own_parts(instrumented_panda):
    env, raw, data = instrumented_panda
    assert raw.info == {} and env.info["sensor_protocol"] == env.instructions
    data.contact.geom = [(11, 12), (8, 7), (9001, 9002)]
    data.ctrl[0] = 999  # unrelated actuator
    assert "sites=- torqueCmd=J1:0%" in env.proprioception()
    data.contact.geom += [(9001, 10), (6, 9876), (8, 9002), (11, 9001), (10, 9001)]
    data.ctrl[6] = -9
    original = env.proprioception()
    assert "sites=finger2,link6,pad1,palm torqueCmd=J6:75%" in original
    assert "9001" not in original and "9876" not in original
    assert env.read_hand() == "free" and env.step == 0
    data.contact.geom = [
        (a if a < 100 else 4000, b if b < 100 else 4000)
        for a, b in reversed(data.contact.geom)
    ]
    assert env.proprioception() == original


def test_public_motion_history_survives_holds_and_rejected_edits(instrumented_panda, monkeypatch):
    from streamrua.v05.libero import proprioception

    monkeypatch.setattr(proprioception, "_body_contacts", lambda *a: ())
    env, raw, data = instrumented_panda
    goal = NS(x=400, y=0, z=110)
    env.start(goal)
    data.ctrl[2] = -80
    data.contact.geom = [(999, 6)]
    assert env.tick() is False
    with pytest.raises(ValueError, match="rejected"):
        env.start(None)
    data.ctrl[2] = -40
    data.contact.geom = []
    raw.done = True
    raw.stopped = True
    assert env.tick() is True
    env.hold()
    text = env.proprioception()
    assert "sites=- torqueCmd=J2:50%" in text and "2stop/link6/J2:100%/-1,2,-10" in text
    env.start(goal)
    env.interrupt()  # zero ticks of execution
    assert env.proprioception() == text
    raw.done = False
    raw.stopped = False
    data.contact.geom = [(8, 9001)]
    env.start(goal)
    env.tick()
    env.interrupt()
    env.interrupt()
    assert env.proprioception().count("4revoked/") == 1
    assert env.proprioception().endswith("4revoked/palm/J2:50%/-")
    data.contact.geom = []
    raw.done = True
    for _ in range(4):
        env.start(goal)
        env.tick()
    text = env.proprioception()
    assert "stop" not in text and "revoked" not in text and "5/" not in text
    assert "8/-/J2:50%/-1,2,-10" in text
    assert len(text) < 200 and env.step == 8


def test_contact_velocity_uses_own_body_motion_and_outward_normal(monkeypatch):
    from streamrua.v05.libero.proprioception import _body_contacts

    def sample(a, b, sign=1):
        return NS(
            geom=(a, b), frame=np.array([sign, 0, 0]), pos=np.array([0.0, 0.02, 0.0])
        )

    def velocity(model, data, kind, geom, out, local):
        assert kind == 99 and geom == 2 and not local
        out[:] = (0, 0, -1, 0.03, 0, 0)

    def wrench(model, data, i, out):
        out[:] = (0.08, 0, 0, 0, 0, 0)

    mock = NS(
        mj_objectVelocity=velocity, mj_contactForce=wrench, mjtObj=NS(mjOBJ_GEOM=99)
    )
    monkeypatch.setitem(sys.modules, "mujoco", mock)
    data = NS(
        geom_xpos={2: np.zeros(3)},
        contact=[
            sample(1, 2),
            sample(3, 98),
            sample(1, 99),
            sample(99, 100),
            sample(2, 100),
            sample(199, 2, -1),
        ],
    )
    parts = {1: "pad1", 2: "palm", 3: "finger2"}
    a, b = _body_contacts(NS(data=data, model=None), parts)
    assert a == b and a.normal == (1, 0, 0)
    assert a.speed_mm_s == pytest.approx(50) and a.force_n == 0.08


def test_panda_brakes_across_segment_boundary_and_preserves_prior_fault(
    instrumented_panda, monkeypatch
):
    from streamrua.v05.libero import proprioception
    from streamrua.v05.runtime import BodyContact

    env, raw, data = instrumented_panda
    hit = BodyContact("palm", (1, 0, 0), 33.0, 0.1)
    monkeypatch.setattr(proprioception, "_body_contacts", lambda *a: [hit])
    calls = []

    def stop(reason):
        calls.append(reason)
        raw.stopped = True

    raw.motion.interrupt = stop
    goal = NS(x=400, y=0, z=110)
    data.contact.geom = [(8, 999)]
    raw.done = True
    env.start(goal)
    assert env.tick() and not raw.stopped
    raw.done = False
    env.start(goal)
    assert env.tick() and raw.stopped and len(calls) == 1
    assert "palm" in calls[0] and "999" not in calls[0]
    assert "2stop/palm" in env.proprioception()
    raw.done = True
    env.start(goal)
    assert env.tick() and len(calls) == 1


@pytest.mark.parametrize(("force", "moment"), [(71, 0), (0, 7)])
def test_wrist_limit_stops_without_programmed_motion(monkeypatch, force, moment):
    calls = []
    obj = object.__new__(WristPanda)
    obj.max_force, obj.max_moment = 60, 6
    obj.motion = NS(interrupt=calls.append)
    obj._wrench = lambda: ([force, 0, 0], [0, moment, 0])
    monkeypatch.setattr(Adapter, "tick", lambda _: False)
    assert obj.tick()
    assert calls == ["wrist wrench limit, segment stopped"]


@pytest.fixture
def record():
    """Synthetic evaluation arrays. No trajectory or control API is used."""
    addresses = {f"{k}_joint0": i * 7 for i, k in enumerate(kitchen.PROPS)}
    addresses.update({f"white_cabinet_1_{k}_level": 14 + i for i, k in enumerate(kitchen.LAYERS)})
    info = {
        "task": "libero_90_t23",
        "hz": 20,
        "joint_trace_hz": 500,
        "qpos_addresses": addresses,
        "integration": {"size": 19, "nq": 17, "nv": 1, "spec": 7, "file": "integration.bin"},
    }
    samples = np.zeros(1251, dtype=trace._sample_type(19))
    times = np.arange(len(samples)) / 500
    samples["host_ns"] = np.arange(len(samples)) * 2_000_000 + 1
    samples["values"][:, 0] = times
    q = samples["values"][:, 1:18]
    q[:, [3, 10]] = 1
    q[:100, 16] = q[900:, 16] = -0.15
    q[100:460, 14] = -0.15
    q[100:460, 16] = 0.001
    turns = [{"turn_id": i, "step": v} for i, v in enumerate((1, 3, 14, 20, 35), 1)]
    rows = []
    for step in range(51):
        k = step * 25
        state = {
            "sim_time": float(times[k]),
            "qpos": q[k].tolist(),
            "qvel": [0],
            "qfrc_applied": [0],
            "qpos_sha256": trace.digest(q[k]),
            "joints": [0] * 7,
            "substeps": [
                {
                    "host_ns": int(samples["host_ns"][s]),
                    "sim_time": float(times[s]),
                    "contact_time": float(times[s - 1]),
                    "joints": [0] * 7,
                    "ctrl": [0] * 9,
                }
                for s in range(max(k - 24, 1), k + 1)
            ],
        }
        end = int(samples["host_ns"][k])
        rows.append({"step": step, "begin": end - 50_000_000, "end": end, "state": state})
    return rows, turns, info, samples


def test_every_stage_requires_stable_evidence_and_current_utterance(record):
    checks, metrics = kitchen.drawer_checks(*record)
    assert all(checks.values())
    assert metrics["checkpoint_samples"] == {"native": 350, "closed": 750, "restored": 1250}
    rows, turns, info, samples = record
    q = samples["values"][:, 1:18]
    q[100:460, 16] = 0
    assert not kitchen.drawer_checks(*record)[0]["native_predicates_stable"]
    q[:, 14:] = q[0, 14:]
    checks, _ = kitchen.drawer_checks(*record)
    assert not checks["all_closed_stable"] and not checks["native_predicates_stable"]
    assert not kitchen.drawer_checks(rows, turns[:-1], info, samples)[0]["five_turns"]


def test_stray_motion_between_control_ticks_is_checked(record):
    q = record[-1]["values"][:, 1:18]
    q[123, 15] = 0.011
    q[452, 3:7] = (0.5, 0.5, 0.5, 0.5)
    q[-1, 7] = 0.016
    q[1103, 16] = -0.1
    checks, _ = kitchen.drawer_checks(*record)
    for key in ("middle_preserved", "upright", "distractors_preserved", "restored_stable"):
        assert not checks[key]


def test_native_clock_boundaries_and_missing_records(record, tmp_path):
    rows, _, info, samples = record
    path = tmp_path / "integration.bin"
    samples.tofile(path)
    (tmp_path / "meta.json").write_text(json.dumps({"info": info}))
    assert release.sample_times(tmp_path) == samples["host_ns"].tolist()
    assert len(trace.integration_samples(tmp_path, info, rows)) == len(samples)
    samples[:-1].tofile(path)
    with pytest.raises(ValueError, match="checkpoints"):
        trace.integration_samples(tmp_path, info, rows)
    samples["values"][25, 1] += 0.1
    samples.tofile(path)
    with pytest.raises(ValueError, match="mismatch"):
        trace.integration_samples(tmp_path, info, rows)
    samples["host_ns"][2] = 1
    samples.tofile(path)
    with pytest.raises(ValueError, match="clock"):
        release.sample_times(tmp_path)


@pytest.mark.parametrize("layout", ["pantry", "kitchen"])
def test_macro_has_fixed_framing_without_subject_or_event_data(layout, tmp_path):
    info = {"layout": layout}
    shot = release._lens(tmp_path, info, "macro")["lens"]
    pose, fovy = shot.pose(None, np.zeros(3))
    assert np.isfinite(pose).all() and pose[2] > 0 and fovy == 34
    assert shot.relative_aperture(None) == pytest.approx(1 / 7.1)
    for name in ("wide", "close", "top"):
        assert release._lens(tmp_path, info, name)["lens"].relative_aperture(None) == 0


def test_macro_dolly_uses_source_clock_even_after_seeking(tmp_path):
    rows = [
        {"step": i, "end": ns, "state": {"sim_time": i / 20}}
        for i, ns in enumerate((0, 250, 1000))
    ]
    (tmp_path / "states.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    move = release.Dolly("close", "macro", 0, 1000)
    shot = release._lens(tmp_path, {"layout": "pantry", "hz": 20}, move)["lens"]
    assert shot.relative_aperture(NS(time=0.1)) == pytest.approx(1 / 7.1)
    assert shot.relative_aperture(NS(time=0.05)) == pytest.approx(move.fraction(250) / 7.1)
    assert shot.relative_aperture(NS(time=0)) == 0


def test_observer_blurs_distant_detail_without_staining_the_focus_plane():
    pytest.importorskip("cv2")
    pixels = np.zeros((540, 96, 3), np.uint8)
    pixels[:, :48, 0] = 195
    pixels[::2, 48:, 1] = 255
    depth = np.full(pixels.shape[:2], 0.88 * 0.76, np.float32)
    depth[:, 48:] = 2
    result = _defocus(pixels, depth, 0.76, 34, 1 / 7.1)
    assert np.array_equal(result[:, :48], pixels[:, :48])
    assert not result[:, 48:, 0].any()
    assert result[:, 48:, 1].std() < pixels[:, 48:, 1].std() / 2
    depth[0, 0] = np.nan
    with pytest.raises(ValueError, match="depth"):
        _defocus(pixels, depth, 0.76, 34, 1 / 7.1)


@pytest.mark.skipif(not os.getenv("V05_HANDOFF_REPLAY"), reason="requires archived observations")
def test_registered_handoff_replays_nine_checks():
    root = Path(os.environ["V05_HANDOFF_REPLAY"]) / "handoff-10"
    result = release.score("l1", root)
    assert result["success"] and len(result["checks"]) == 9
    assert result["metrics"]["user_goal"]
    assert result["metrics"]["integration_checkpoints"] is None


@pytest.mark.skipif(os.getenv("V05_LIBERO_CALIBRATION") != "1", reason="native calibration opt-in")
@pytest.mark.parametrize(("case", "seed"), [("l1", 4), ("l2", 0)])
def test_passive_native_camera_calibration(case, seed, tmp_path):
    """Reset, apply a single stationary hold, verify offline frame identity."""
    rows = []
    with ExitStack() as stack:
        env, camera, hand = release.bind(case, tmp_path, seed, stack)
        assert env.step == 0 and env.info["offline_film"] and env.info["seed"] == seed
        (tmp_path / "meta.json").write_text(json.dumps({"info": env.info}))
        camera.pump(env)
        picture = camera.sense(env)
        packet = env.instructions + picture.sensors + picture.encoders
        for token in ("milk", "drawer", "橙汁", "basket", "cabinet", "joint0", "qpos", "audit"):
            assert token not in packet
        for step in (0, 1):
            start = time.monotonic_ns()
            if step:
                env.hold()
            hand.update(env, None, "", camera.frame, time.monotonic_ns())
            assert hand.state.contact == "free"
            state = env.state()
            rows.append({"step": step, "begin": start, "end": time.monotonic_ns(), "state": state})
    (tmp_path / "states.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "events.jsonl").touch()
    assert not release.score(case, tmp_path)["success"]
    assert len(release.sample_times(tmp_path)) == 26
    ((_, frame),) = release.render(tmp_path, [1])
    ((_, native),) = release.render_samples(tmp_path, [25])
    assert frame.size == (1920, 1080) and frame.mode == "RGB"
    assert frame.tobytes() == native.tobytes()
