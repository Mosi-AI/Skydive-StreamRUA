"""Opt-in CPU calibrations. No utterance, policy, network, or experimental seat."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("STREAMRUA_TEST_TWIN_CPU") != "1",
    reason="Set STREAMRUA_TEST_TWIN_CPU=1 in the pinned RoboTwin CPU environment",
)


@pytest.mark.parametrize("lateral", [False, True])
def test_joint_wrench_resolves_normal_and_frictional_support(lateral):
    """A free calibration mass rests on two beams, or between compressed shoes."""
    import sapien

    # isort: split
    import _streamrua_wrench

    from streamrua.v05.twin.assessment import pad_loads
    from streamrua.v05.twin.telemetry import dtype

    scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
    scene.set_timestep(0.004)
    material = scene.create_physical_material(1.0, 0.8, 0)
    shoes = []
    for sign in (-1, 1):
        builder = scene.create_articulation_builder()
        base = builder.create_link_builder()
        base.set_name("base")
        pad = builder.create_link_builder(base)
        pad.set_name("pad")
        pad.set_joint_name("spring")
        pad.set_joint_properties(
            "prismatic", limits=[[-0.05, 0.05]],
            pose_in_parent=sapien.Pose(), pose_in_child=sapien.Pose(),
        )
        shape = np.array([0.005, 0.02, 0.02])
        pad.add_box_collision(half_size=shape, density=1 / 8 / shape.prod(), material=material)
        art = builder.build(fix_root_link=True)
        art.set_root_pose(sapien.Pose([sign * (0.0245 if lateral else 0.014), 0, 0]))
        art.get_active_joints()[0].set_drive_properties(2000, 30)
        shoes.append((art, art.links[1]))
    box = scene.create_actor_builder()
    half = np.array([0.02, 0.018, 0.01])
    mass = 0.03
    box.add_box_collision(half_size=half, density=mass / 8 / half.prod(), material=material)
    box.set_initial_pose(sapien.Pose([0, 0, 0.001 if lateral else 0.030]))
    block = box.build()
    records = np.zeros(200, dtype=dtype(1, 0))
    schema = {
        "gravity": sapien.physx.get_scene_config().gravity.tolist(),
        "pad_damping": shoes[0][1].linear_damping,
        "pad_mass_kg": shoes[0][1].mass,
    }
    for row in records:
        scene.step()
        for index, (arm, finger) in enumerate(shoes):
            sample = _streamrua_wrench.read(arm, [finger.index])[finger.index]
            row["wrench"][0, index] = sample[:6]
            row["pad_accel"][0, index] = sample[6:]
            row["pad_velocity"][0, index] = finger.linear_velocity
    loads = pad_loads(schema, records)[-50:, 0].mean(axis=0)
    assert block.pose.p[2] > -0.02
    assert loads.sum() == pytest.approx(mass * 9.81, abs=0.002)
    if lateral:
        # Normal impulses alone would report no support from the vertical sides.
        assert min(abs(loads)) > 0.01
    else:
        assert min(loads) > 0.05


@pytest.mark.parametrize("case", ["t1", "t2"])
@pytest.mark.parametrize("controller", ["upstream", "balanced"])
def test_offline_runtime_holds_and_archives_without_a_policy(
    tmp_path, monkeypatch, case, controller
):
    # Neither startup nor the independent score may import the film renderer.
    monkeypatch.setitem(sys.modules, "streamrua.v05.twin.studio", None)
    from streamrua.v05.evidence import Log, Picture, now
    from streamrua.v05.protocol import Action
    from streamrua.v05.release.run import Trial
    from streamrua.v05.runtime.freshness import recent
    from streamrua.v05.twin import release
    from streamrua.v05.twin.station import Table
    from streamrua.v05.twin.telemetry import read

    def no_observer(*args):
        pytest.fail("The online scene attempted to create a spectator camera")

    monkeypatch.setattr(Table, "camera", no_observer)
    monkeypatch.delenv("STREAMRUA_ROBOTWIN_CONTROLLER", raising=False)
    if controller == "balanced":
        monkeypatch.setenv("STREAMRUA_ROBOTWIN_CONTROLLER", controller)
    with ExitStack() as stack:
        env, camera, hand = release.bind(case, tmp_path, 0, stack)
        assert env.task.film is None and env._projection is None
        assert env.info["capture_protocol"] == "robotwin.head_rgbd_only.1"
        assert env.info["offline_film"]
        assert not {
            "studio_meshes_sha256", "film_projection_from_table_m", "film_size"
        } & env.info.keys()
        with pytest.raises(RuntimeError, match="No live observer"):
            env.frame()
        profile = env.info["arm_controller"]
        assert profile["name"] == controller
        ratio = 1.5 if controller == "balanced" else 1.0
        for arm in env.arms:
            values = profile["drives"][arm.side]
            assert len(values) == 9
            for i, (k, d, limit, mode) in enumerate(values):
                gain = ratio if i < 7 else 1.0
                assert k == pytest.approx(1000 * gain)
                assert d == pytest.approx(200 * gain**0.5)
                assert limit == np.finfo("f").max and mode == "force"
        log = stack.enter_context(closing(Log(tmp_path)))
        trial = Trial(
            tmp_path, "twin", env, None, None, log, camera, hand=hand, arbiter=None,
            case=case, clips=(None,) * 3, duration=10, platform=release,
        )
        # No policy, simulated reply or microphone. Exercise only idle ticks.
        trial.current = SimpleNamespace(ended=True)
        trial.listening = 1
        initial = now()
        trial._record(True, initial, initial)
        camera.pump(env)
        picture = trial._exposure().picture
        prompt = trial._prompt(picture, reason="prefill", restored=True)
        assert isinstance(camera.first, Picture) and isinstance(camera.frame, Picture)
        assert camera.frame.ns == picture.ns == camera.last.ns
        assert camera.latest_step == 0 and "user" in prompt and "+Y" in prompt
        assert release.LAYOUTS[case].folder not in prompt and "link_1" not in prompt
        assert "GUARD" in prompt and "MOVE6 LR" in prompt
        line = "MOVE R 0 0 150 0 50 2"
        parsed = list(trial._program().feed("REPLACE\nGUARD " + line + "\nOBSERVE\n", final=True))
        move = parsed[1][2]
        assert env.effectors(move) == ("right",)
        assert env.duration(None, move) == 0.2
        assert not env.compatible(move)
        assert trial._blocked(Action(0, 0, 0, line, move))
        assert not trial._blocked(Action(0, 0, 0, "GUARD " + line, move))
        assert not trial._admitted(Action(0, 0, 0, "GUARD " + line, move))
        assert not env.remaining()
        json.dumps(asdict(move), allow_nan=False)
        for _ in range(9):
            trial._advance()
        assert trial.hand.state.step == env.step == 9
        for arm in env.arms:
            registers = arm.task.arm.get_active_joints()
            assert profile["drives"][arm.side] == [
                [j.get_stiffness(), j.get_damping(), j.get_force_limit(), j.get_drive_mode()]
                for j in registers
            ]
        assert camera.latest_step >= 3
        assert recent(camera.frame, env.step, now())
        assert all(hand.contact == "free" for hand in trial.hand.state.effectors.values())
        from streamrua.v05.twin.station import Touch

        touch = Touch(env.arms)
        left, mate, right, _ = touch.channels
        for other, expected in ((mate, (0, 0)), (right, (1, 1)), (object(), (1, 0))):
            contact = SimpleNamespace(
                bodies=[SimpleNamespace(entity=e) for e in (left, other)],
                points=[SimpleNamespace(impulse=np.array([0.004, 0, 0]))],
            )
            touch.observe([contact])
            np.testing.assert_allclose(touch.history[-1].sum(axis=1), expected)
    controls, times, states = read(tmp_path)
    assert len(controls) == 10 and len(times) == len(states) == 226
    assert release.sample_times(tmp_path) == times.tolist()
    assert np.all(np.diff(times) > 0)
    assert np.array_equal(states["drive"][0], states["drive"][-1])
    assert all(row["hold"] for row in controls)
    assert controls[0]["state"]["arm_controller"] == profile
    assert controls[0]["state"]["capture_protocol"] == env.info["capture_protocol"]
    assert controls[0]["state"]["object_assets_sha256"] == env.info["object_assets_sha256"]
    assert all(
        not {"film_tcp_px", "right_film_tcp_px", "studio_meshes_sha256"} & row["state"].keys()
        for row in controls
    )
    # Offline attribution must come from the record, never from this process.
    monkeypatch.setenv("STREAMRUA_ROBOTWIN_CONTROLLER", "invalid")
    report = release.score(case, tmp_path)
    assert report["metrics"]["arm_controller"] == profile
    json.dumps(report, allow_nan=False)
    assert not report["success"] and not report["native"]["success"]
    assert report["checks"]["wrench_calibrated"]
    assert not report["checks"]["lifted"]


def test_reshoot_requires_the_correct_assets_for_each_capture_protocol(monkeypatch):
    """Validate manifests without constructing a renderer or physics scene."""
    from streamrua.v05.twin import studio, telemetry

    objects = {"prop": "original"}
    meshes = {"link.glb": "original"}
    monkeypatch.setattr(telemetry, "asset_digests", lambda layout: objects)
    monkeypatch.setattr(studio, "assets", lambda: meshes)
    fingerprint = hashlib.sha256(json.dumps(meshes, sort_keys=True).encode()).hexdigest()
    monkeypatch.setattr(studio, "PANDA_VISUALS_SHA256", fingerprint)
    base = {"object_assets_sha256": objects}
    legacy = dict(base, studio_meshes_sha256=meshes)
    head = dict(base, capture_protocol=studio.HEAD_ONLY)
    verify = studio._verify_assets
    verify(legacy, legacy, None)
    verify(head, head, None)
    for info, state in (
        (legacy, base), (base, legacy), (base, base), (base, head), (head, legacy),
        (head, dict(head, film_tcp_px=[0, 0])),
        (dict(head, film_size=[640, 360]), head),
        (head, dict(head, capture_protocol="unknown")),
        (head, dict(head, object_assets_sha256={})),
    ):
        with pytest.raises(ValueError):
            verify(info, state, None)
    monkeypatch.setattr(studio, "assets", lambda: {"link.glb": "changed"})
    for record in (legacy, head):
        with pytest.raises(ValueError, match="meshes"):
            verify(record, record, None)


def test_sealed_numeric_commands_reproduce_every_solver_block(tmp_path):
    """Use only the recorded command journal and the actual native actuators."""
    from streamrua.v05.release.score import admission
    from streamrua.v05.twin.feedback import rows
    from streamrua.v05.twin.release import bind
    from streamrua.v05.twin.telemetry import read

    path = os.getenv("STREAMRUA_TWIN_RECORDING")
    if not path:
        pytest.skip("Set STREAMRUA_TWIN_RECORDING to a sealed release attempt")
    root = Path(path)
    case = json.loads((root / "ticket.json").read_text())["settings"]["study_case"]
    ticket, _ = admission(case, root)
    assert ticket["scene"] == "twin"
    seed = ticket["settings"]["inputs"]["seed"]
    controls, _, _ = read(root)
    # Legacy recordings used the upstream drive settings exclusively.
    profile = controls[0]["state"].get("arm_controller", {"name": "upstream"})
    journal = defaultdict(list)
    for event in rows(root / "events.jsonl"):
        journal[event["step"]].append(event)
    with ExitStack() as stack:
        env, _, _ = bind(case, tmp_path, seed, stack, controller=profile["name"])
        # No microphone, live camera pumping, network or wall-clock deadlines.
        # All 25 solver substeps still execute in the recorded order.
        env.task.runtime = replace(env.task.runtime, pacing="burst")
        commands = {}
        for row in controls:
            if row["step"]:
                for event in journal[env.step]:
                    kind = event["event"]
                    if kind == "line":
                        commands[event["seq"], event["index"]] = env.parse(
                            event["line"].removeprefix("GUARD ")
                        )
                    elif kind == "start":
                        env.start(env.parse(event["absolute"]))
                    elif kind == "interrupt":
                        env.interrupt()
                    elif kind == "blend":
                        seq = event["successor_seq"]
                        hint = commands[seq, event["successor"]] if seq is not None else None
                        joined = env.preview(hint)
                        assert joined == event["accepted"]
                if row["hold"]:
                    env.hold()
                else:
                    done = env.tick()
                    assert done == row["done"]
            assert row["step"] == env.step
            assert env.state()["solver_sha256"] == row["state"]["solver_sha256"], env.step


def _slider(side, x, y, measured, commanded, *, radius=None):
    """In-memory clearance fixture. Two independently sliding tetrahedral pads."""
    import sapien

    from streamrua.v05.twin.feedback import JOINTS, LINKS

    class Kinematics:
        def compute_forward_kinematics(self, q):
            self.q = q

        def get_link_pose(self, index):
            pad = index - (len(LINKS) - 2)
            if pad < 0:
                return sapien.Pose([side + 1, 0, 0])  # non-intersecting bases
            offset = (1 - 2 * pad) * self.q[7 + pad]
            u, v = self.q[:2]
            if radius is not None:
                u, v = radius * np.cos(u), radius * np.sin(u)
            return sapien.Pose([u, v + offset, 0.1 * pad])

    tetrahedron = SimpleNamespace(
        scale=1.0,
        vertices=np.vstack([np.zeros(3), np.eye(3)]) * 0.001,
        triangles=np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]),
        local_pose=sapien.Pose(),
    )
    joints = [
        SimpleNamespace(
            name=name,
            drive_target=[v],
            parent_link=True,
            pose_in_parent=sapien.Pose([0.12, 0, 0]),
            pose_in_child=sapien.Pose(q=np.array([1, 0, 0, -1 if i == 8 else 1]) / np.sqrt(2)),
        )
        for i, (name, v) in enumerate(zip(JOINTS, [x, y, *([0] * 5), *commanded], strict=True))
    ]
    body = SimpleNamespace(
        pose=sapien.Pose(), qpos=np.array([x, y, *([0] * 5), *measured]),
        get_joints=lambda: joints,
        get_active_joints=lambda: joints,
        find_link_by_name=lambda name: SimpleNamespace(
            index=LINKS.index(name), get_collision_shapes=lambda: (tetrahedron,)
        ),
    )
    return SimpleNamespace(task=SimpleNamespace(arm=body, pin=Kinematics()), _travel=0.04)


@pytest.mark.parametrize("active", [0, 1])
@pytest.mark.parametrize("finger", [0, 1])
def test_pair_guard_checks_independent_pad_envelopes_and_held_pose(active, finger):
    from streamrua.shared.robotwin.control import Interval
    from streamrua.v05.twin.guard import PairCheck

    def check(actual, drive, target, gap, parked_error=0):
        pad = np.eye(2)[finger]
        moving = _slider(active, -0.03, 0, actual * pad, drive * pad)
        parked = _slider(1 - active, 0, (1 - 2 * finger) * gap, (0, 0), (0, 0))
        parked.task.arm.get_active_joints()[0].drive_target[0] = parked_error
        start = moving.task.arm.qpos[:7].copy()
        held = parked.task.arm.qpos[:7].copy()
        held[0] = parked_error
        pair = [
            Interval(start, np.zeros(7), target / moving._travel),
            Interval(held, held, 0, True),
        ]
        arms = [moving, parked]
        if active:
            arms.reverse()
            pair.reverse()
        PairCheck(arms).check([pair])

    # A 12 mm measured separation persists despite a zero drive. The second
    # case intersects only in the interior of the possible pad positions.
    for args in (
        (0.012, 0, 0, 0.012),
        (0.012, 0, 0, 0.006),
        (0, 0.012, 0, 0.006),
        (0, 0, 0.012, 0.006),
        (0.012, 0, 0, 0.012, 0.02),
    ):
        with pytest.raises(ValueError, match="inter-arm collision"):
            check(*args)
    # Preserve genuine close passes. Unequal measured offsets must not be
    # mirrored onto the other finger, and the guard must never assume a grip.
    check(0.012, 0, 0, 0.014)
    check(0.012, 0, 0, -0.006)
    check(0, 0, 0, 0.006)


def test_pair_guard_distinguishes_synchronous_crossings_from_shared_workspace():
    from streamrua.shared.robotwin.control import Interval
    from streamrua.v05.twin.guard import PairCheck

    def check(right_goal):
        arms, pair = [], []
        for i, (start, goal) in enumerate([(-0.025, 0.025), (-0.005, right_goal)]):
            arms.append(_slider(i, start, 0, (0, 0), (0, 0)))
            q = arms[-1].task.arm.qpos[:7].copy()
            last = q.copy()
            last[0] = goal
            pair.append(Interval(q, last, 0))
        PairCheck(arms).check([pair])

    # Both endpoint pairs are clear. The moving pads meet at substep 5/25.
    with pytest.raises(ValueError, match="collision at segment tick 1"):
        check(-0.055)
    # The arms visit the same coordinates at different times without touching.
    check(0.045)


def test_pair_guard_checks_the_arc_instead_of_the_endpoint_chord():
    from streamrua.shared.robotwin.control import Interval
    from streamrua.v05.twin.guard import PairCheck

    # A pad rotating on a 200 mm radius reaches the obstacle at substep 12.
    # The endpoint boxes and the straight chord between them miss it.
    zero = (0, 0)
    moving = _slider(0, -0.12, 0, zero, zero, radius=0.2)
    fixed = _slider(1, 0.2, 0, zero, zero)
    start = moving.task.arm.qpos[:7]
    end = start.copy()
    end[0] = 0.13
    held = fixed.task.arm.qpos[:7]
    pair = [Interval(start, end, 0), Interval(held, held, 0, True)]
    with pytest.raises(ValueError, match="collision at segment tick 1"):
        PairCheck([moving, fixed]).check([pair])
