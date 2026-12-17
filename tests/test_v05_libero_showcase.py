"""Protocol and evidence tests. No action is applied to a physical scene."""

import hashlib
import json
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace as NS
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from streamrua.v05.libero import fixture, score, showcase
from streamrua.v05.libero.motion import Move


def test_fixtures_share_scene_and_strict_absolute_protocol(monkeypatch, tmp_path):
    cls = showcase.Conversation
    monkeypatch.setattr(showcase, "Conversation", lambda root: root)
    line = "MOVE 450 0 210 90 0 0 40 100"
    for key in ("juice", "milk"):
        assert showcase.create(tmp_path, key) == tmp_path
        assert showcase.read_action(line, key) == cls.parse(line)
        assert key not in cls.instructions.lower()
        for bad in ("GUARD " + line, line.rsplit(" ", 1)[0], "LOCAL 1 " + line[5:]):
            with pytest.raises(ValueError):
                showcase.read_action(bad, key)
    with pytest.raises(ValueError):
        showcase.create(tmp_path, "other")


def test_static_camera_layout_leaves_native_free_objects_unchanged():
    xml = """<mujoco><asset>
    <texture name="tex-table"/><material name="table_texture"/>
    <material name="walls_mat"/></asset><visual/>
    <worldbody><geom name="floor"/><body name="item"><freejoint/></body></worldbody></mujoco>"""
    world = ET.fromstring(fixture.scene_xml(xml, pantry=True)).find("worldbody")
    assert world.find("body[@name='item']/freejoint") is not None
    assert world.find(f".//joint[@name='{fixture.JOINT}']") is None
    assert world.find("camera[@name='bench_front']").get("fovy") == "42"
    assert world.find("camera[@name='bench_top']") is not None


def test_cue_requires_authorized_horizontal_travel_and_open_hand():
    pose = np.eye(4)
    env = object.__new__(showcase.Conversation)
    env._turn = env._anchor = None
    env.sim = NS(tcp=lambda: pose, finger_width=lambda: 0.078)
    robot = NS(level=lambda: -1, grip_goal=-1)
    env.motion = NS(robot=robot, path=[1, 2, 3], index=1, status="segment finished")
    assert env.remaining() == pytest.approx(0.05) and not env.failed()
    assert not env.cue(1, 0, True)
    pose[2, 3] += 0.10
    assert not env.cue(1, 0, True)
    pose[0, 3] = 0.026
    assert env.cue(1, 0, True)
    assert not env.cue(2, 0, False)
    pose[0, 3] = 0.11
    assert not env.cue(2, 0, True)
    pose[1, 3] = -0.036
    assert not env.cue(2, 0, True)
    pose[1, 3] = -0.04
    assert env.cue(2, 0, True)
    assert not env.cue(3, 0, True)
    move = Move(450, 0, 210, 90, 0, 0, 40, 100)
    assert env.compatible(move)
    assert not env.compatible(replace(move, grip=0))
    robot.grip_goal = 1
    assert env.remaining() == pytest.approx(0.5)
    assert not env.compatible(move) and not env.compatible(replace(move, grip=0))
    assert not env.cue(2, 0, True)
    env.motion.status = "torque limit, segment stopped"
    assert env.failed()


def test_duration_includes_rotation_and_finger_travel():
    pytest.importorskip("rua_harness")
    env = object.__new__(showcase.Conversation)
    a = Move(450, 0, 210, 90, 0, 0, 250, 100)
    assert env.duration(a, replace(a, x=700)) == pytest.approx(1.25)
    assert env.duration(a, replace(a, yaw=60)) == pytest.approx(1.25)
    assert env.duration(a, replace(a, grip=0)) == pytest.approx(0.5)


def test_camera_step_live_encoder_and_first_solver_sample(tmp_path):
    img = Image.new("RGB", (1024, 512))
    frame = NS(image=img, sensors="depth", ns=10, step=0, patches=[])
    env = NS(
        sim=None,
        step=3,
        cameras=NS(initial=lambda sim: frame),
        proprioception=lambda: "gap",
    )
    with closing(showcase.camera(tmp_path)) as view:
        assert view.latest_step == -1
        view.pump(env)
        assert view.latest_step == 0
        assert view.sense(env).encoders == "Live tick 3. gap"
        assert view.first.step == 0
    sample = {
        "eef": [0.5, -0.1, 0.3],
        "opening_mm": 73,
        "substeps": [{"host_ns": 7}, {"host_ns": 9}],
    }
    assert showcase.motion_vector(sample) == [500, -100, 300, 73]
    assert showcase.solver_ns(sample) == 7


def test_offline_camera_clock_and_pixels(monkeypatch, tmp_path):
    im = Image.new("RGB", (1024, 512))
    rgb = hashlib.sha256(im.tobytes()).hexdigest()
    frame = {
        "native_pair_verified": True,
        "step": 0,
        "rgb": rgb,
        "measurements": "visible",
        "freeze_ns": [11, 12],
        "analysis_ns": [13, 14],
    }
    monkeypatch.setattr(score, "_measurements", lambda root: {0: frame})
    folder = tmp_path / "queries/0001"
    folder.mkdir(parents=True)
    im.save(folder / "image.png")
    event = {
        "event": "dispatch",
        "seq": 1,
        "version": 1,
        "step": 4,
        "image_step": 0,
        "sent_ns": 15,
        "captured_ns": 11,
    }
    query = dict(
        event,
        created_ns=15,
        sensors="visible",
        prompt="visible",
        rgb=rgb,
        first_rgb=None,
        kind="speech",
    )
    (folder / "input.json").write_text(json.dumps(query))
    assert showcase._optics(tmp_path, [event], 5)["image_age_ticks"] == {1: 4}
    frame["analysis_ns"][-1] = 16
    with pytest.raises(ValueError, match="Visual packet"):
        showcase._optics(tmp_path, [event], 5)
    frame["analysis_ns"][-1] = 14
    im.putpixel((0, 0), (0, 1, 2))
    im.save(folder / "image.png")
    with pytest.raises(ValueError, match="Visual packet"):
        showcase._optics(tmp_path, [event], 5)


def test_solver_grasp_between_absent_boundary_contacts_is_counted():
    geoms = {
        "pads": [2, 3],
        "gripper": [2, 3, 4],
        "table": 9,
        "props": {"target": [5], "basket_1": [6], "other": [7]},
    }
    item = {"pos": [0, 0, 0], "touching": [], "in_basket": False}
    audit = {
        "objects": {"target": item, "other": item, "basket_1": item},
        "contact_pairs": [],
    }
    state = {
        "eef": [0, 0, 0.2],
        "opening_mm": 80,
        "audit": audit,
        "substeps": [{"pairs": [[2, 7], [7, 3]]}],
    }
    row = {"state": state, "owner": 2, "version": 3, "step": 40}
    result = showcase._physical([row], geoms, "target")
    assert result["wrong_body_grasp_samples"] == result["premature_grasp_samples"] == 1
    assert result["first_bilateral_step"] == 40 and not result["physical_pass"]
    audit["contact_pairs"] = [[2, 5]]
    with pytest.raises(ValueError, match="contact manifold"):
        showcase._physical([row], geoms, "target")


def test_onset_uses_sound_clock_instead_of_delayed_packet_processing():
    rows = []
    for i, x in enumerate((0, 0.03, 0.04, 0.02, 0.01)):
        state = {
            "eef": [x, 0, 0],
            "opening_mm": 80,
            "audit": {
                "objects": {"one": {"pos": [1, 0, 0]}, "two": {"pos": [-1, 0, 0]}}
            },
        }
        rows.append(
            {"end": i * 10, "owner": 1 if i < 3 else 2, "hold": i == 0, "state": state}
        )
    events = [
        {"event": "onset", "version": v, "step": 4, "onset_ns": ns}
        for v, ns in ((2, 15), (3, 35))
    ]
    edits = showcase._edits(rows, events, ("one", "two"))
    assert [e["onset_step"] for e in edits] == [1, 3]
    assert all(e["during_approach"] for e in edits)
    rows[3]["hold"] = True
    assert showcase._edits(rows, events, ("one", "two")) == edits[:1]
