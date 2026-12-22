"""Array fixtures and optional read-only inspection of real archived sessions."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from streamrua.actions.robotwin import _hand_rotation
from streamrua.shared.robotwin import evaluate as original
from streamrua.v05.twin import showcase as show
from streamrua.v05.twin.d435 import PERIOD, message, verify
from streamrua.v05.twin.profile import curve, join, path, rotation
from streamrua.v05.twin.review import cue_step, requests


def test_no_bootstrap_without_layout_and_trace(tmp_path):
    with pytest.raises(ValueError):
        show.create(tmp_path, "invalid")
    assert not show.evaluate(tmp_path)["success"]
    assert not list(tmp_path.iterdir())


def test_interrupted_velocity_cannot_escape_drive_audit():
    from streamrua.shared.robotwin.transition import reference
    from streamrua.v05.twin.review import _registers
    from streamrua.v05.twin.samples import DTYPE

    values = np.zeros(26, dtype=DTYPE)
    initial = np.full(7, 0.2, dtype="f")
    values[0]["qd"][0, :7] = initial
    drive = {
        "hold": False,
        "q_start": [0.0] * 7,
        "q_target": [0.01] * 7,
        "qd_target": [0.1] * 7,
        "qd_initial": initial.tolist(),
        "gripper_ramp": [(0.01 + 0.5 * float(np.float32(0.04))) / 0.06] * 25,
    }
    values["drive"][:, 0, :7] = np.linspace(0, 0.01, 26)[:, None]
    values["drive"][:, 0, 7:] = 0.02
    values["drive_velocity"][1:, 0, :7] = [
        reference(initial, [0.1] * 7, i) for i in range(25)
    ]

    def check():
        _registers(drive, 0, True, True, values[0], np.full(25, 50.0), values[1:])

    check()
    values["drive_velocity"][1, 0, 2] *= -1
    with pytest.raises(ValueError, match="Joint velocity"):
        check()
    values["drive_velocity"][1, 0, 2] *= -1
    values["drive"][18, 0, 8] = 0.035
    with pytest.raises(ValueError, match="jaw"):
        check()


def test_solver_clock_and_binary_digest(tmp_path):
    import hashlib

    from streamrua.v05.twin.samples import BODIES, DTYPE, read

    raw = np.zeros(26, dtype=DTYPE)
    raw["links"][..., 3] = 1
    raw["body"][..., 3] = 1
    raw.tofile(tmp_path / "feedback.bin")
    controls = []
    for step, begin, end in ((0, 0, 1), (1, 1, 26)):
        state = {
            "step": step,
            "physics_steps": end - 1,
            "first_solver_ns": step or None,
            "solver_sha256": hashlib.sha256(raw[begin:end].tobytes()).hexdigest(),
            "objects": {k: [0.0, 0.0, -0.74, 1.0, 0.0, 0.0, 0.0] for k in BODIES},
            "right_eef": [0.0, 0.1, 0.2],
            "eef": [0.1, 0.2, 0.3],
            "opening_mm": 50.0,
            "right_opening_mm": 80.0,
        }
        for field in ("qpos", "right_qpos", "qvel", "right_qvel"):
            state[field] = [0.0] * 9
        controls.append({"step": step, "state": state})
    assert show.motion_vector(state) == [
        100.0,
        200.0,
        300.0,
        50.0,
        0.0,
        100.0,
        200.0,
        80.0,
    ]
    assert show.solver_ns(state) == 1
    assert len(read(tmp_path, controls, list(range(26)))) == 26
    state["first_solver_ns"] = 2
    with pytest.raises(ValueError, match="Inconsistent"):
        read(tmp_path, controls, list(range(26)))
    state["first_solver_ns"] = 1
    raw[11]["links"][0, 0, 0] = 0.03
    raw.tofile(tmp_path / "feedback.bin")
    with pytest.raises(ValueError, match="Inconsistent"):
        read(tmp_path, controls, list(range(26)))


@pytest.mark.parametrize(
    "key,line",
    [
        ("redirect", "MOVE 100 0 90 0 50 20"),
        ("redirect", "MOVE6 -100 20 90 15 -20 45 50 20"),
        ("team", "MOVE LR 80 10 80 -10 50 -100 10 80 20 36 20"),
        ("team", "MOVE6 L 80 10 80 -10 0 0 50 20"),
        ("team", "MOVE6 R 80 10 80 -10 0 0 36 20"),
    ],
)
def test_literal_pose_protocol(key, line):
    move = show.read_action(line, key)
    assert move.ticks == 20
    assert show.compatible(move, [50, 36])
    assert not show.compatible(move, [45, 40])
    for bad in (
        line + " 1",
        line + "\nEND",
        line[:-2] + "0",
        line[:-2] + "500",
        line.replace(" 10 ", " nan ") + " nan",
    ):
        with pytest.raises(ValueError):
            show.read_action(bad, key)
    with pytest.raises(ValueError):
        show.read_action(line, "team" if key == "redirect" else "redirect")


def test_join_preserves_geometry_time_and_drive():
    def move(x=90, y=0, grip=50):
        return show.read_action(f"MOVE {x} {y} 90 0 {grip} 20", "redirect")

    xyz = np.array([0, 0, 0.09])
    actual = _hand_rotation(0)
    origins = [(xyz, actual, 0.5), None]
    slopes = join(origins, move(), move(135))
    assert slopes == pytest.approx((0.025, 0.05))
    assert not join(origins, move(), move(45))
    assert not join(origins, move(), move(135, 90))
    assert not join(origins, move(), move(135, grip=100))
    p, v = curve(20)
    tail, w = curve(14, v[6], slopes[0], p[6])
    assert len(tail) == 15 and tail[0] == p[6] and tail[-1] == 1
    np.testing.assert_allclose(w[[0, -1]], [v[6], slopes[0]])
    assert np.all(np.diff(tail) > 0)
    for line in ("MOVE 90 0 90 40 50 20", "MOVE6 90 0 90 10 20 30 50 20"):
        cmd = show.read_action(line, "redirect")
        for progress in tail:
            pos, rot = path(cmd, xyz, actual, progress)
            np.testing.assert_allclose(pos, [0.09 * progress, 0, 0.09])
        assert (rot.inv() * rotation(cmd)).magnitude() < 1e-10
    with pytest.raises(ValueError):
        curve(10, 1, 1, 0.95)


def test_external_voice_trigger_uses_gap_resistance_and_active_motion():
    cue = show.Cue(True)
    other = show.Reading(0, 105, 80, 80)

    def ask(x, z, *, gap=50, drive=40, active=True):
        return cue.due((other, show.Reading(x, z, gap, drive)), 1, 0, active)

    assert not ask(0, 25, drive=50)
    assert not ask(20, 100, drive=50)
    assert not ask(0, 25)
    assert not ask(0, 90)
    assert not ask(10, 100)
    assert not ask(14, 100, active=False)
    assert ask(17, 100)
    assert not ask(23, 100)
    assert not cue.due((other, other), 2, 5, False)
    assert not cue.due((other, show.Reading(0, 30, 50, 40)), 2, 8, False)
    assert cue.due((other, other), 2, 6, False)
    assert not cue.due((other, other), 2, 7, False)


def test_camera_readback_and_fresh_encoder(tmp_path):
    pytest.importorskip("cv2")
    (tmp_path / "depth").mkdir()
    k, e = np.eye(3), np.eye(4)[:3]
    color = np.ones((480, 640, 4), np.float32)
    position = -color

    class Sensor:
        def get_picture(self, name):
            return color if name == "Color" else position

        def take_picture(self):
            self.sent = True

        def get_intrinsic_matrix(self):
            return k

        def get_extrinsic_matrix(self):
            return e

    sensor = Sensor()
    cameras = SimpleNamespace(
        static_camera_name=["head_camera"], static_camera_list=[sensor]
    )
    task = SimpleNamespace(
        cameras=cameras,
        scene=SimpleNamespace(update_render=lambda: None),
        render_freq=0,
    )
    env = SimpleNamespace(
        task=task,
        step=0,
        _rgb=np.zeros((480, 640, 3), np.uint8),
        _depth=np.ones((480, 640)),
        _intrinsic=k,
        _extrinsic=e,
        _table_z=0.74,
        first_exposure=(1, 2),
        proprioception=lambda: "joints",
    )
    camera = show.camera(tmp_path)
    try:
        assert camera.latest_step == -1
        assert camera.pump(env)
        first = camera.sense(env)
        env.step = PERIOD - 1
        assert not camera.pump(env)
        cached = camera.sense(env)
        assert first.step == cached.step == 0 and first.encoders != cached.encoders
        env.step = PERIOD
        assert camera.pump(env) and sensor.sent
    finally:
        camera.close()
    assert camera.latest_step == PERIOD
    final = camera.sense(env)
    assert first.rgb != final.rgb
    path = tmp_path / "queries" / "0001"
    path.mkdir(parents=True)
    doc = {
        "step": PERIOD,
        "image_step": PERIOD,
        "captured_ns": final.ns,
        "rgb": final.rgb,
        "sensors": final.sensors,
        "created_ns": final.ns + 1000000000,
    }
    (path / "input.json").write_text(json.dumps(doc))
    metadata = {"intrinsic_cv": k, "extrinsic_cv": e, "table_z_m": 0.74}
    controls = [{"end": 1}] * (PERIOD + 1)
    assert verify(tmp_path, metadata, controls)["exposures"] == 2
    doc["sensors"] = "changed"
    (path / "input.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        verify(tmp_path, metadata, controls)


@pytest.mark.parametrize("key", ["redirect", "team"])
def test_original_gallery_optics_cue_and_score(key):
    """Only archived bytes. No task construction or physics integration."""
    base = os.environ.get("STREAMRUA_TWIN_GALLERY")
    if not base:
        pytest.skip("Requires original RoboTwin artifacts")
    pytest.importorskip("cv2")
    from PIL import Image

    team = key == "team"
    meta = json.loads(
        (
            Path(__file__).resolve().parents[1] / "assets/tasks" / (key + ".json")
        ).read_text()
    )
    root = Path(base) / ("dual" if team else "") / meta["episode"]
    info = json.loads((root / "environment.json").read_text())
    controls = []
    with (root / "steps.jsonl").open() as stream:
        for i, raw in enumerate(stream):
            row = json.loads(raw)
            row.update(step=i, version=row["requested"])
            controls.append(row)
            if row["line"]:
                show.read_action(row["line"], key)
    events = []
    for u in json.loads((root / "speech.json").read_text())["utterances"]:
        events.append(
            {"event": "speech", "version": u["version"], "start_ns": u["start"]}
        )
        events.append(
            {
                "event": "final",
                "version": u["version"],
                "text": u["text"],
                "onset_ns": u["onset_ns"],
                "final_ns": u["final"],
            }
        )
    edits = requests(controls, events, team)
    score = original(controls, edits, team, dual_arm=team, team=team)
    assert score["passed"]
    assert cue_step(controls, team) == score["speech_step"]
    previous = {}
    for query in sorted(root.glob("q*/input.json")):
        raw = json.loads(query.read_text())
        image = raw["image_step"]
        depth = np.load(root / "depth" / f"{image}.npy", allow_pickle=False)
        with Image.open(query.with_name("input.png")) as pic:
            # A restored dialogue pairs the first image with the current one.
            rgb = np.asarray(pic.convert("RGB"))[:, -640:]
        text = message(
            image,
            rgb,
            depth,
            np.array(info["intrinsic_cv"]),
            np.array(info["extrinsic_cv"]),
            0.74,
        )
        if raw["anchor"]:
            # Older anchored requests contained only fresh encoders.
            assert previous[image] == (rgb.tobytes(), text)
        else:
            assert all(line in raw["observation"] for line in text.splitlines()[1:])
            previous[image] = (rgb.tobytes(), text)
