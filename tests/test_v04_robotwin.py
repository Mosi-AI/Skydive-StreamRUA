"""CPU-only camera, physics and evidence invariants. No scripted manipulation."""

from __future__ import annotations

import json
import math
import os
import re
import time
import wave
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from streamrua.v04.robotwin import create, evaluate
from streamrua.v04.robotwin.score import _extent, _fit


@pytest.mark.parametrize(
    "var", ["CUDA_VISIBLE_DEVICES", "VK_DRIVER_FILES", "VK_ICD_FILENAMES"]
)
def test_requires_private_software_vulkan(tmp_path, monkeypatch, var):
    monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="v04_robotwin_env"):
        create(0, tmp_path)


def test_fails_closed_on_unknown_scene_revision(tmp_path):
    with pytest.raises(ValueError, match="revision"):
        create(1, tmp_path, revision=0)
    with pytest.raises(ValueError, match="RGBD"):
        create(1, tmp_path, rgbd="unsupported")
    with pytest.raises(ValueError, match="CAPTURE"):
        create(1, tmp_path, capture="unsupported")


def test_demand_recorder_reports_only_actual_spectator_exposures(tmp_path):
    image = pytest.importorskip("PIL.Image")
    from streamrua.bench.audit import rows
    from streamrua.v04.robotwin.recording import DemandWriter
    from tools.v04_robotwin_replay import spectator_frames

    exposures = []
    env = SimpleNamespace(step=0)

    def frame():
        exposures.append(env.step)
        return image.new("RGB", (20, 20), (env.step, 0, 0))

    env.frame = frame
    env.state = lambda: {"step": env.step}
    with closing(DemandWriter(tmp_path)) as writer:
        for i in range(10):
            env.step = i
            assert writer.capture(env, end=time.monotonic_ns()) == {"step": i}
    assert exposures == [0, 9]
    assert not (tmp_path / "camera.mp4").exists()
    steps = rows(tmp_path / "steps.jsonl")
    assert [r["state"]["step"] for r in steps] == list(range(10))
    assert all(r["rgb"] is None for r in steps[1:])
    stills = spectator_frames(tmp_path, steps, "demand")
    assert sorted(stills) == [0, 9] and stills[0] != stills[9]
    with pytest.raises(ValueError, match="Missing live"):
        spectator_frames(tmp_path, steps, "live")
    with pytest.raises(ValueError, match="Invalid final"):
        spectator_frames(tmp_path, steps[:-1], "demand")
    steps[3]["rgb"] = steps[0]["rgb"]
    with pytest.raises(ValueError, match="Undeclared"):
        spectator_frames(tmp_path, steps, "demand")


def test_touching_regions_and_wrapped_hue():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from streamrua.v04.robotwin.vision import components, describe

    # Red straddles zero hue. The cyan swatch is flush with it, then splits
    # into two surfaces at a depth edge. The last column is invalid.
    rgb = np.zeros((10, 25, 3), dtype=np.uint8)
    rgb[:, :4] = [247, 7, 11]
    rgb[:, 4:8] = [247, 11, 7]
    rgb[:, 8:] = [23, 170, 225]
    depth = np.full(rgb.shape[:2], 800.0)
    depth[:, 16:] += 60
    depth[:, 24] = np.nan
    labels = components(rgb, depth)
    assert not labels[:, 24].any()
    assert len(set(labels.ravel())) == 4
    assert labels[0, 0] == labels[0, 7] != labels[0, 8]
    assert labels[0, 8] != labels[0, 16]
    k = np.diag([100.0, 100.0, 1.0])
    e = np.column_stack((np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, 1.6]))
    lines = describe(rgb, depth, k, e, 0.74)
    assert len(lines) == 3
    assert "Z 60.0..60.0 top XY 32.0,-40.0" in lines[0]
    assert "RGB [23, 170, 225]" in lines[1]
    assert "UV 16,0..23,9" in lines[2]
    depth[:] = 0
    assert not describe(rgb, depth, k, e, 0.74)


def test_single_rgbd_reads_optical_z_once_and_ignores_world_channels():
    np = pytest.importorskip("numpy")
    from streamrua.v04.robotwin.vision import head_rgbd

    calls = []
    planes = {
        "Color": np.array([[[1, 0, 0, 1], [0, 0.5, 0, 0.5]]], dtype=np.float32),
        "Position": np.array(
            [[[np.nan, np.nan, -0.5, 1], [np.nan, np.nan, -1, 1]]], dtype=np.float32
        ),
    }

    def fetch(name):
        calls.append(name)
        return planes[name].copy()

    camera = SimpleNamespace(
        take_picture=lambda: calls.append("exposure"),
        get_picture=fetch,
        get_intrinsic_matrix=lambda: np.eye(3),
        get_extrinsic_matrix=lambda: np.eye(4)[:3],
    )
    task = SimpleNamespace(
        scene=SimpleNamespace(update_render=lambda: calls.append("render")),
        cameras=SimpleNamespace(
            static_camera_name=["head_camera"], static_camera_list=[camera]
        ),
    )
    rgb, depth, _, _ = head_rgbd(task)
    assert calls == ["render", "exposure", "Color", "Position"]
    np.testing.assert_array_equal(rgb, [[[255, 0, 0], [0, 127, 0]]])
    np.testing.assert_allclose(depth, [[500, 1000 * 127 / 255]])
    assert not depth.flags.writeable


def test_corner_outside_box_is_not_a_valid_placement():
    box = {"center_xy_m": [0, 0], "inner_half_xy_m": [0.085, 0.076], "floor_m": 0.007}
    a = math.pi / 8
    pose = [0.058, 0, 0.032, math.cos(a), 0, 0, math.sin(a)]
    assert _extent(pose) == pytest.approx([0.025 * math.sqrt(2)] * 2 + [0.025])
    edge, floor = _fit(pose, box)
    assert edge < 0
    assert floor == pytest.approx(0)


def test_missing_episode_is_not_success():
    assert evaluate([], [], False)["passed"] is False


def test_direction_check_reads_only_explicit_speech_afterward():
    from tools.v04_robotwin_verify import speech_order

    assert speech_order(["Left box", "wait, RIGHT"], "en", False)
    assert speech_order(["放右边", "等一下放左边"], "zh", True)
    assert not speech_order(["left", "right"], "en", True)
    assert not speech_order(["left", "right or left"], "en", False)
    assert not speech_order(["left", "alright"], "en", False)
    assert not speech_order(["放左边"], "zh", False)


def test_input_audit_fails_on_future_correction_or_contact_label(tmp_path):
    from tools.v04_robotwin_verify import input_checks

    folder = tmp_path / "q001"
    folder.mkdir()
    path = folder / "input.json"
    doc = {"version": 1, "prompt": "request one", "observation": "measured gap"}
    path.write_text(json.dumps(doc))
    assert input_checks(tmp_path, ["REQUEST ONE", "request two"]) == 1
    with pytest.raises(ValueError, match="future"):
        input_checks(tmp_path, ["request", "one"])
    path.write_text(json.dumps({**doc, "observation": "finger_impulse_Ns"}))
    with pytest.raises(ValueError, match="Actor"):
        input_checks(tmp_path, ["request one", "request two"])


def test_inventory_keeps_incomplete_spoken_trials_and_excludes_replays(tmp_path):
    from tools.v04_robotwin_verify import inventory

    missing = "20261201-120000-robotwin-en-serial-startup"
    (tmp_path / missing).mkdir()
    (tmp_path / "20261201-120100-robotwin-check-replay").mkdir()
    (tmp_path / "trial").mkdir()
    (tmp_path / "trial" / "config.json").write_text(
        json.dumps({"command": "run", "scene": "robotwin"})
    )
    assert inventory(tmp_path) == {missing, "trial"}


def test_camera_alignment_uses_the_actual_control_boundaries():
    from tools.v04_robotwin_host import check_projection

    camera = {
        "film_projection_from_table_m": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
        "projections": True,
    }
    state = {
        "eef": [6, 9, 1],
        "film_tcp_px": [2, 3],
        "objects": {"cube": [4, 2, 2, 1, 0, 0, 0]},
        "bins": {"box": {"center_xy_m": [10, 4], "floor_m": 2}},
    }
    frame = {
        "step": 0,
        "tcp_px": [6, 9],
        "objects_px": {"cube": [2, 1]},
        "bins_px": {"box": [5, 2]},
    }
    frames = [frame, None, None, {**frame, "step": 1}]
    steps = [{"state": state}] * 2
    assert check_projection(frames, steps, camera)["measurements"] == 8
    frames[-1]["tcp_px"] = [6.01, 9]
    with pytest.raises(ValueError, match="Projection drift at step 1"):
        check_projection(frames, steps, camera)


def test_conservative_bimanual_clearance_requires_every_link_pair():
    np = pytest.importorskip("numpy")
    from tools.v04_robotwin_workspace import separated

    a = np.array([[[0, 0, 0], [0.1, 0.1, 0.1]], [[0, 0, 0.1], [0.1, 0.1, 0.2]]])
    b = a[:1] + np.array([0.106, 0, 0.1])
    assert separated(a, b) and separated(b, a)
    assert not separated(a, b - [0.002, 0, 0])
    assert not separated(a, a)


def test_convex_distances_resolve_conservative_bimanual_bounds():
    import itertools

    np = pytest.importorskip("numpy")
    spatial = pytest.importorskip("scipy.spatial")
    mplib = pytest.importorskip("mplib")
    from mplib.pymp.collision_detection import fcl

    from tools.v04_robotwin_workspace import convex, mesh_clear

    # Mixed input winding. A 20 mm cube inside loose, overlapping link bounds.
    points = np.asarray(list(itertools.product((-0.01, 0.01), repeat=3)))
    cube = convex(points, spatial.ConvexHull(points).simplices)

    def at(x):
        pose = mplib.Pose([x, 0, 0], [1, 0, 0, 0])
        aabb = np.array([[[-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]]])
        return aabb, [[fcl.CollisionObject(cube, pose)]]

    assert mesh_clear(at(0), at(0.026))
    assert not mesh_clear(at(0), at(0.024))
    assert not mesh_clear(at(0), at(0.019))
    assert mesh_clear(at(0), at(0.019), mask=np.array([[False]]))


def test_counterbalanced_order_covers_both_speech_directions():
    from collections import Counter

    from tools.v04_robotwin_report import command, schedule

    plan = list(schedule())
    assert len(plan) == 32
    for key in ("mode", "lang", "reverse", "context", "replicate"):
        assert sorted(Counter(trial[key] for trial in plan).values()) == [16, 16]
    assert sum(trial["supplement"] for trial in plan) == 8
    assert set(Counter(command(trial) for trial in plan).values()) == {2}
    assert all(trial["supplement"] for trial in plan[24:])
    assert all(not trial["supplement"] for trial in plan[:24])


def test_short_speech_studies_change_only_the_declared_options():
    from tools.v04_robotwin_report import command, mirrors, schedule

    with pytest.raises(ValueError, match="Separate"):
        list(schedule(steering=True, reuse=True))
    for reuse in (False, True):
        trials = list(schedule(steering=not reuse, reuse=reuse))
        assert len(trials) == 8 and len(set(map(command, trials))) == 8
        assert all("--brief --cancel-at final" in command(t) for t in trials)
        for a, b in zip(trials[::2], trials[1::2]):
            changed = {key for key in a if a[key] != b[key]}
            if reuse:
                assert changed == {"reuse_frame_enabled"}
                assert "--gentle" in command(a) and "--gentle" in command(b)
                assert a["reuse_frame_enabled"] == (a["seed"] < 2)
            else:
                assert changed == {"context", "anchor_enabled"}
                assert a["anchor_enabled"] == (a["seed"] % 2 == 1)
                assert "--gentle" not in command(a) and "--gentle" not in command(b)
    originals = [t for t in schedule(reuse=True) if t["reuse_frame_enabled"]]
    assert len(originals) == 4
    for source, mirrored in zip(originals, mirrors(), strict=True):
        assert {**source, "reverse": not source["reverse"]} == mirrored


def test_full_sentence_design_balances_positions_and_adjacent_modes():
    from itertools import pairwise

    from tools.v04_robotwin_report import command, schedule

    plan = list(schedule(delivery=True))
    assert len(plan) == 16 and len(set(map(command, plan))) == 16
    blocks = []
    for i in range(0, len(plan), 4):
        block = plan[i : i + 4]
        assert len({(x["lang"], x["seed"], x["reverse"]) for x in block}) == 1
        for x in block:
            cmd = command(x)
            assert (
                "--gentle" in cmd
                and "--brief" not in cmd
                and "--cancel-at final" in cmd
            )
            assert (
                ("--anchor" in cmd)
                == ("--reuse-frame" in cmd)
                == (x["context"] == "steer")
            )
        blocks.append([(x["mode"], x["context"]) for x in block])
    assert all(len(set(column)) == 4 for column in zip(*blocks, strict=True))
    assert len({pair for b in blocks for pair in pairwise(b)}) == 12


def test_delivery_comparisons_keep_failures_and_exclude_mismatched_audio():
    from tools.v04_robotwin_report import delivery_contrasts

    def control(ms, passed=True, audio="same"):
        return {
            "v2": {"takeover_ms": ms, "audible_to_control_ms": ms + 2},
            "passed": passed,
            "transcripts": ["old", "new"],
            "utterances": [audio],
        }

    block = {
        "stream/steer": control(6),
        "serial/steer": control(10),
        "stream/session": control(8),
        "serial/session": control(12),
    }
    failed = {**block, "stream/steer": control(11, passed=False)}
    changed = {**block, "stream/steer": control(5, audio="another")}
    output = delivery_contrasts({(0, 1): block, (1, 1): failed, (2, 1): changed})
    steer = output["streaming_under_steer"]
    assert (steer["measured"], steer["both_passed"]) == (2, 1)
    assert steer["all_measured_median_pct"] == 15
    assert steer["both_passed_median_pct"] == 40
    assert steer["both_passed_audible_median_pct"] == pytest.approx(33.333)
    assert "takeover_reduction_pct" not in steer["pairs"][-1]
    assert output["streaming_under_session"]["both_passed"] == 3


def test_historical_camera_is_tied_to_its_original_depth_and_clock(tmp_path):
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from streamrua.v04.perception import View, Views
    from tools.v04_robotwin_replay import _input, verify_reuse

    # A small calibration pattern tests image provenance without a simulator.
    pattern = np.arange(480 * 640 * 3, dtype=np.uint8).reshape(480, 640, 3)
    picture = image.fromarray(pattern)
    depth = np.arange(480 * 640, dtype=float).reshape(480, 640)
    (tmp_path / "depth").mkdir()
    np.save(tmp_path / "depth/7.npy", depth)
    previous = 7, 1000, picture, depth
    env = SimpleNamespace(
        step=12,
        info={"adapter_revision": 2},
        proprioception=lambda: "live encoders",
    )
    doc = {
        "seq": 2,
        "resume_seq": 1,
        "version": 2,
        "view": 1,
        "anchor": True,
        "step": 12,
        "image_step": 7,
        "observation": env.proprioception(),
    }
    with closing(Views(tmp_path)) as views:
        views.window.append(View(7, 1000, picture, "earlier observation"))
        views.write(doc, history=False, reduce=True).result()
    folder = tmp_path / "q002"
    recorded = json.loads((folder / "input.json").read_text())
    assert _input(env, folder, recorded, picture, previous) is previous
    reused = {**recorded, "wire_image": None, "reuse_image_seq": 1}
    prior = {
        "seq": 1,
        "step": 7,
        "captured": 1000,
        "initial_step": None,
        "image_sha256": recorded["image_sha256"],
    }
    verify_reuse({"reuse_frame": True}, reused, prior)
    assert _input(env, folder, reused, picture, previous) is previous
    with pytest.raises(ValueError, match="preceding"):
        verify_reuse(
            {"reuse_frame": True}, reused, {**prior, "wire_image": "steer.png"}
        )
    with pytest.raises(ValueError, match="preceding"):
        verify_reuse({"reuse_frame": True}, reused, {**prior, "captured": 999})
    with pytest.raises(ValueError, match="historical"):
        _input(env, folder, {**recorded, "captured": 1001}, picture, previous)
    with pytest.raises(ValueError, match="delivered"):
        _input(env, folder, {**recorded, "wire_sha256": "changed"}, picture, previous)
    with pytest.raises(ValueError, match="depth"):
        _input(env, folder, recorded, picture, (7, 1000, picture, depth + 1))
    assert not (tmp_path / "depth/12.npy").exists()


def test_native_sensors_and_hold(tmp_path, monkeypatch):
    if not os.getenv("ROBOTWIN_HOME"):
        pytest.skip("source tools/v04_robotwin_env.sh for native CPU tests")
    import numpy as np
    from envs._base_task import Base_Task
    from sapien.physx import PhysxCpuSystem

    from streamrua.actions import robotwin
    from streamrua.v04.robotwin.environment import project
    from streamrua.v04.robotwin.vision import head_rgbd

    def forbidden(*args, **kwargs):
        raise AssertionError("A planner or scoring target reached the control loop")

    monkeypatch.setattr(robotwin._Evidence, "__init__", forbidden)
    monkeypatch.setattr(Base_Task, "grasp_actor", forbidden)
    with closing(create(0, tmp_path)) as env:
        assert isinstance(env.task, Base_Task)
        assert isinstance(env.task.scene.physx_system, PhysxCpuSystem)
        assert "llvmpipe" in env.info["render_device"].lower()
        assert env.step == 0
        before = env.state()
        assert before["action"] is None and not before["terminal"]
        assert not hasattr(env, "instructions")
        expected = env.task.get_obs()["observation"]["head_camera"]["rgb"]
        np.testing.assert_array_equal(np.asarray(env.image()), expected)
        rgb, depth, k, extrinsic = head_rgbd(env.task)
        np.testing.assert_array_equal(rgb, expected)
        np.testing.assert_array_equal(depth, env._depth)
        np.testing.assert_array_equal(k, env._intrinsic)
        np.testing.assert_array_equal(extrinsic, env._extrinsic)
        assert not depth.flags.writeable
        np.testing.assert_array_equal(np.load(tmp_path / "depth/0.npy"), env._depth)
        film = env.frame()
        assert film.size == (640, 360) and env.image().size == (640, 480)
        film.paste((0, 0, 0), (0, 0, *film.size))
        assert env.frame().tobytes() != film.tobytes()
        verify_studio(env, tmp_path, expected)
        np.testing.assert_allclose(
            project(np.array(env.info["film_projection_from_table_m"]), before["eef"]),
            before["film_tcp_px"],
        )
        with (
            patch.object(env._evidence, "state", side_effect=forbidden),
            patch.object(
                type(env.task.pieces["red"]), "get_pose", side_effect=forbidden
            ),
        ):
            text = env.observe()
            assert text.count("UV ") >= 4
            assert not re.search(
                r"\b(red|jade|violet|move|impulses?)\b", text, flags=re.IGNORECASE
            )
            assert env.observe() == text
            with patch.object(env, "_sense", side_effect=forbidden):
                assert text.startswith(env.proprioception() + "\n")
        started = time.monotonic_ns()
        with patch.object(
            env.task, "take_dense_action", wraps=env.task.take_dense_action
        ) as drive:
            env.hold()
            assert drive.call_count == 25
            assert all(
                call.args[0]["right_arm"] is None for call in drive.call_args_list
            )
        ended = time.monotonic_ns()
        after = env.state()
        json.dumps(after, allow_nan=False)
        assert after["step"] == 1 and after["physics_steps"] == 25
        assert after["time_s"] == 0.1 and not after["terminal"]
        assert len(after["qpos"]) == len(after["right_qpos"]) == 9
        assert len(after["action"]["gripper_ramp"]) == 25
        assert after["action"]["q_start"] == after["action"]["q_target"]
        assert all(
            len(samples) == 25 for samples in after["impulses_250hz_Ns"].values()
        )
        clock = json.loads((tmp_path / "physics-clock.jsonl").read_text())
        times = clock["end_ns"]
        assert clock["step"] == 1 and len(times) == 25
        assert times == sorted(set(times)) and started <= times[0] < times[-1] <= ended
        with pytest.raises(RuntimeError, match="evaluate"):
            env.score("ignored")


def verify_studio(env, tmp_path, expected):
    import imageio_ffmpeg
    import numpy as np

    from streamrua.v04.robotwin.environment import capture, project
    from tools.v04_robotwin_replay import Studio

    before = env.state()
    with ExitStack() as stack:
        studio = Studio(stack, env, tmp_path, raster_height=1440, full_detail=True)
        assert len(studio.visuals.components) == 16 and len(studio.visuals.meshes) == 8
        studio.times = [time.monotonic_ns()]
        studio.draw(0)
    assert env.state() == before
    assert capture(env.task.scene, env.task.film).tobytes() == env.frame().tobytes()
    np.testing.assert_array_equal(
        env.task.get_obs()["observation"]["head_camera"]["rgb"], expected
    )
    frame = json.loads((tmp_path / "frames.jsonl").read_text())
    np.testing.assert_allclose(
        frame["tcp_px"], np.array(before["film_tcp_px"]) * 3, atol=0.001
    )
    for name, pose in before["objects"].items():
        np.testing.assert_allclose(
            frame["objects_px"][name], project(studio.matrix, pose[:3]), atol=0.001
        )
    for name, box in before["bins"].items():
        xy = project(studio.matrix, [*box["center_xy_m"], box["floor_m"]])
        np.testing.assert_allclose(frame["bins_px"][name], xy, atol=0.001)
    with closing(
        imageio_ffmpeg.read_frames(
            str(tmp_path / "studio.mp4"), input_params=["-threads", "1"]
        )
    ) as reader:
        assert next(reader)["size"] == (1920, 1080)
        assert sum(1 for _ in reader) == 1


def test_native_recording_catches_lost_contact_and_timing(tmp_path):
    """Negative controls on an existing real recording, in memory only."""
    if not os.getenv("STREAMRUA_ROBOTWIN_EPISODE"):
        pytest.skip("set STREAMRUA_ROBOTWIN_EPISODE to a verified two-instruction run")
    from streamrua.actions.speech import RATE, read_pcm
    from streamrua.bench.audit import read, rows
    from streamrua.v04.metrics import measure
    from tools.v04_robotwin_host import FPS, audio, timeline
    from tools.v04_robotwin_replay import (
        _sources,
        _visits,
        check_clocks,
        spectator_frames,
    )
    from tools.v04_robotwin_report import (
        audible_packet,
        conversation,
        episode,
        transport,
    )
    from tools.v04_robotwin_verify import latency_fields, speech_order

    root = Path(os.environ["STREAMRUA_ROBOTWIN_EPISODE"])
    config, _ = _sources(root)
    reverse = config["reverse"]
    steps = rows(root / "steps.jsonl")
    mode = read(root / "environment.json").get("capture", "live")
    assert len(spectator_frames(root, steps, mode)) == (
        2 if mode == "demand" else len(steps)
    )
    events = rows(root / "events.jsonl")
    starts = _visits(root, events)
    assert starts
    score = evaluate(steps, events, reverse)
    assert score == read(root / "summary.json")
    assert score["passed"] and score["bilateral_substeps"] == score["transfer_substeps"]
    audit = episode(root)
    assert audit["passed"] and audit["stale_starts"] == 0
    assert speech_order(audit["transcripts"], audit["lang"], reverse)
    metrics = measure(root)
    assert latency_fields(audit, metrics) >= 15
    metrics["turns"][1]["request_to_control_ms"] += 1
    with pytest.raises(ValueError, match="Timing"):
        latency_fields(audit, metrics)
    assert (
        audit["v2"]["clip_to_recognition_ms"]
        >= audit["v2"]["audible_to_recognition_ms"]
        > 0
    )
    assert (
        audit["v2"]["first_delta_ms"]
        <= audit["v2"]["first_move_ms"]
        <= audit["v2"]["takeover_ms"]
    )
    assert audit["v2"]["takeover_ms"] <= audit["turn_ms"]
    clip = read(root / "speech.json")["utterances"][-1]
    onset = audible_packet(root, clip)
    traffic = transport(steps, starts, clip, onset, reverse)
    assert traffic == audit["transport"]
    first = score["takeover_step"]
    assert traffic["audible_step"] <= traffic["asr_final_step"] < first
    assert (traffic["prior_ticks_left_at_takeover"] > 0) == audit["v2"]["interrupted"]
    if (
        audit["v2"]["interrupted"]
        and max(i for i in starts if i < first) <= audit["speech_step"]
    ):
        from tools.v04_robotwin_handover import describe

        handover = describe(root)
        assert handover["new_first_tick"] == first
        assert handover["before_takeover"]["step"] == first - 1
        assert handover["at_clip_start"]["step"] == audit["speech_step"]
        assert handover["ticks_left"] + handover["before_takeover"][
            "executed_ticks"
        ] == int(handover["old_command"].split()[-1])
        assert handover["fresh_at_edit"] == (
            handover["readback_at_edit_ms"] is not None
        )
    altered = {
        **starts,
        first: {**starts[first], "interrupted": not starts[first]["interrupted"]},
    }
    with pytest.raises(ValueError, match="Interruption"):
        transport(steps, altered, clip, onset, reverse)
    clock = rows(root / "physics-clock.jsonl")
    check_clocks(steps, clock)
    with pytest.raises(ValueError, match="intervals"):
        check_clocks(steps, clock[:-1])
    clock[0]["end_ns"][0] = clock[0]["end_ns"][1]
    with pytest.raises(ValueError, match="Nonmonotonic"):
        check_clocks(steps, clock)
    job = next(e for e in events if e["kind"] == "dispatch" and e["version"] == 2)
    camera = read(root / f"q{job['seq']:03d}/input.json")
    assert conversation(events, camera) == audit["v2"]["resumed_thread"]
    assert not conversation(events, {**camera, "resume_seq": job["seq"]})
    begin = steps[0]["end"]
    source = [
        {
            "host_ns": step["end"],
            "step": step["frame"],
            "physics_step": step["state"]["physics_steps"],
            "tcp_px": step["state"]["film_tcp_px"],
        }
        for step in steps
    ]
    mapped = timeline(source, begin, events[-1]["logged"])
    assert mapped[0]["step"] == 0 and mapped[-1]["step"] == len(steps) - 1
    assert all(item["source_ns"] <= item["host_ns"] for item in mapped)
    with pytest.raises(ValueError, match="Nonmonotonic"):
        timeline([source[0], *source], begin, events[-1]["logged"])
    clips = audio(root, tmp_path, begin, len(mapped))
    with wave.open(str(tmp_path / "voice.wav")) as recorded:
        assert recorded.getframerate() == RATE and recorded.getnframes() == round(
            len(mapped) * RATE / FPS
        )
        for clip in clips:
            recorded.setpos(clip["start_sample"])
            assert recorded.readframes(clip["samples"]) == read_pcm(root / clip["file"])
    assert not evaluate(steps, events, not reverse)["passed"]
    sample = steps[score["takeover_step"]]["state"]["impulses_250hz_Ns"]["red"][10]
    old, sample[1] = sample[1], 0
    failed = evaluate(steps, events, reverse)
    assert not failed["passed"] and not failed["checks"]["continuous_contact"]
    sample[1] = old
    last = steps[-1]["state"]
    old, last["opening_mm"] = last["opening_mm"], 0.0
    assert not evaluate(steps, events, reverse)["checks"]["release_in_revised_bin"]
    last["opening_mm"] = old
    latest = [e for e in events if e["kind"] == "request"][-1]
    latest["speech_start"] = steps[1]["end"]
    assert not evaluate(steps, events, reverse)["passed"]
    assert not evaluate(steps[:50] + steps[51:], events, reverse)["passed"]
