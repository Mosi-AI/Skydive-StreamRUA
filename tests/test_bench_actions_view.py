"""CPU-only, synthetic recorder evidence. No simulator, model or external requests."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import struct
import subprocess
import zlib
from dataclasses import asdict

import pytest

from streamrua.actions import audit
from streamrua.actions.base import Move, prompt
from streamrua.bench.recorder import ffmpeg, hashes, save
from tools import bench_actions_view as numeric
from tools import bench_view as viewer

PRIVATE = "private-canary"
ORIGIN = 19_271_402_700_880_035
RGB = [bytes([x, 85, 61]) * (16 * 16) for x in (45, 55, 65, 75, 85)]
LINES = ["MOVE 100 0 120 10 100 5", "MOVE -100 0 165 -10 98 2"]


def ns(ms):
    return ORIGIN + ms * 1_000_000


def png(pixels):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    rows = b"".join(b"\0" + pixels[i : i + 48] for i in range(0, len(pixels), 48))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0))
        + chunk(b"tEXt", b"Comment\0" + PRIVATE.encode())
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


@pytest.fixture(scope="module")
def movie(tmp_path_factory):
    if not shutil.which(ffmpeg()):
        pytest.skip("Local FFmpeg required for video verification")
    path = tmp_path_factory.mktemp("camera") / "camera.mp4"
    subprocess.run(
        [
            ffmpeg(),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "16x16",
            "-r",
            "20",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-metadata",
            "comment=" + PRIVATE,
            str(path),
        ],
        input=b"".join(RGB),
        check=True,
    )
    return path.read_bytes()


def recording(tmp_path, movie, *, source="script", private=False, wrong_image=False):
    """Two requests, with one old tick between the edit and handover."""
    root = tmp_path / PRIVATE
    root.mkdir()
    info = {
        "hz": 20,
        "native": True,
        "limits": [[-500, 500], [-500, 500], [0, 350]],
        "assistance": PRIVATE,
    }
    tasks = {
        tag: f"Pick up the {noun} carton, carry it into the basket, release it there, and "
        "withdraw the open gripper clear of the basket. Leave the other carton untouched."
        for tag, noun in zip("AB", ("orange juice", "milk"))
    }
    if private:
        tasks["B"] = "My personal instruction " + PRIVATE
    save(
        root / "config.json",
        {
            "policy": "actions",
            "schema": 4,
            "case": "switch",
            "scene": "libero",
            "backend": None,
            "provider": "chat",
            "model": str(root),
            "budget": 20,
            "max_views": 3,
            "trigger_mm": 1,
        },
    )
    save(root / "environment.json", {"info": info, "instructions": tasks})
    save(
        root / "model.json",
        {
            "provider": "chat",
            "model": str(root),
            "repository": str(root),
            "secret": PRIVATE,
        },
    )
    (root / "camera.mp4").write_bytes(movie)
    events = []

    def event(kind, step, at, **data):
        events.append(dict(kind=kind, step=step, logged=ns(at), **data))

    history = []
    event("reset", 0, 10)
    for seq, tag in enumerate("AB", 1):
        step, at = (0, 20) if seq == 1 else (1, 120)
        start, delta = (0, 50) if seq == 1 else (2, 230)
        text, line = tasks[tag], LINES[seq - 1]
        event(
            "request",
            step,
            at,
            version=seq,
            owner=seq - 1,
            expected=tag,
            text=text,
            source=source,
            received=ns(at),
        )
        history.append({"text": text, "started": []})
        query = root / f"q{seq:02d}"
        query.mkdir()
        data = png(RGB[0 if wrong_image else step])
        (query / "input.png").write_bytes(data)
        metadata = {"seq": seq, "version": seq, "view": 1}
        save(
            query / "input.json",
            dict(
                **metadata,
                step=step,
                observation=PRIVATE,
                prompt=prompt(info, PRIVATE, history, True),
                image_sha256=hashlib.sha256(data).hexdigest(),
                rgb=hashlib.sha256(RGB[step]).hexdigest(),
            ),
        )
        event("dispatch", step, at + 1, **metadata, started=ns(at + 1))
        worker = {"version": seq, "id": seq, "stale": False}
        event("worker", step, at + 2, **worker, event="begin", received=ns(at + 2))
        event(
            "worker",
            start,
            delta,
            **worker,
            event="delta",
            text=f"  {line}\nOBSERVE\n",
            received=ns(delta),
        )
        move = asdict(Move.parse(line, info["limits"]))
        for index, row in enumerate((line, "OBSERVE")):
            event(
                "line",
                start,
                delta,
                version=seq,
                seq=seq,
                index=index,
                line=row,
                move=move if not index else None,
                received=ns(delta),
            )
        event(
            "worker", start, delta + 1, **worker, event="finish", received=ns(delta + 1)
        )
        # The first recording format stored the numeric line alone.
        target = {"target": move} if seq == 2 else {}
        event(
            "start",
            start,
            delta + 2,
            version=seq,
            seq=seq,
            index=0,
            line=line,
            stream_open=False,
            **target,
        )
        history[-1]["started"].append(line)
    event(
        "scored",
        4,
        420,
        expected="B",
        score={"passed": False, "target": "B", "private": PRIVATE},
    )
    steps = []
    for i, x in enumerate((0, 0.01, 0.02, 0.01, 0)):
        owner = 0 if not i else 1 if i < 3 else 2
        state = {
            "step": i,
            "terminal": (i == 4),
            "eef": [x, 0, 0.12],
            "yaw": 0,
            "width": 0.08,
            "arm_joints_rad": [0.01 * i] * 7,
            "gripper_qpos": [0.04, -0.04],
            "action": [0.11 * i] * 7 if i else None,
            "distances": {"A": 0.1 - x, "B": 0.1 + x},
            "private": str(root),
        }
        steps.append(
            {
                "frame": i,
                "state": state,
                "rgb": hashlib.sha256(RGB[i]).hexdigest(),
                "owner": owner,
                "requested": min(i, 2),
                "done": i == 4,
                "line": LINES[owner - 1] if i else None,
                "seq": owner or None,
                "index": 0 if i else None,
                "begin": ns(i * 100),
                "end": ns(i * 100 + 10),
            }
        )
    for name, rows in (("events", events), ("steps", steps)):
        (root / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    audit.export_text(root)
    save(root / "summary.json", audit.assess(root))
    hashes(root)
    return root


@pytest.mark.parametrize("single", [False, True])
def test_cli_exports_verified_ticks_and_original_pixels(tmp_path, movie, single):
    root = recording(tmp_path, movie)
    dest = tmp_path / ("one.html" if single else "offline")
    viewer.main([str(root), "--single-file" if single else "--export", str(dest)])
    html = (dest if single else dest / "index.html").read_text()
    data = re.search(
        r'<script type="application/json" id="data">(.*?)</script>', html
    ).group(1)
    [episode] = json.loads(data)
    assert PRIVATE not in html and str(tmp_path) not in html and str(ORIGIN) not in html
    assert episode["passed"] is False and episode["physical"] is False
    assert episode["ticks"][2]["owner"] == 1 and episode["ticks"][2]["requested"] == 2
    assert episode["ticks"][3]["move"] == 1
    assert episode["ticks"][3]["joints"] == [0.03] * 7 + [0.04, -0.04]
    assert episode["ticks"][3]["action"] == [0.33] * 7
    assert episode["timeline"][1]["control_ms"] == 180
    assert episode["timeline"][1]["turn_step"] == 4
    first, second = episode["moves"]
    assert (first["start"], first["end"], first["target"]["ticks"]) == (1, 2, 5)
    assert (second["start"], second["line"], second["target"]["yaw"]) == (
        3,
        LINES[1],
        -10,
    )
    query = episode["calls"][1]
    assert query["raw"] == "  " + LINES[1] + "\nOBSERVE\n" and query["step"] == 1

    def media(url):
        if single:
            return base64.b64decode(url.split(",", 1)[1], validate=True)
        return (dest / url).read_bytes()

    assert media(query["src"]) == viewer.safe_image(png(RGB[1]))
    assert PRIVATE.encode() not in media(query["src"]) + media(episode["video"])
    assert audit.verify_episode(root)["frames"] == 5


@pytest.mark.parametrize(
    "source,private", [("stdin", False), ("web", True), ("script", True)]
)
def test_no_free_form_export_even_if_in_environment(tmp_path, movie, source, private):
    root = recording(tmp_path, movie, source=source, private=private)
    assert viewer.episode(root, 1, {})["timeline"][1]["text"] is None
    for single in (True, False):
        dest = tmp_path / "share.html"
        with pytest.raises(ValueError, match="free-form"):
            viewer.export_gallery([root], dest, single_file=single)
        assert not dest.exists()


def test_reject_live_even_with_public_text(tmp_path, movie):
    root = recording(tmp_path, movie)
    cfg = root / "config.json"
    cfg.write_text(json.dumps(dict(json.loads(cfg.read_bytes()), case="live")))
    manifest = root / "hashes.json"
    manifest.write_text(
        json.dumps(
            {
                **json.loads(manifest.read_bytes()),
                cfg.name: hashlib.sha256(cfg.read_bytes()).hexdigest(),
            }
        )
    )
    with pytest.raises(ValueError, match="live"):
        viewer.gallery([root], exporting=True)


def test_verify_refuses_incorrect_image_even_with_valid_manifest(tmp_path, movie):
    root = recording(tmp_path, movie, wrong_image=True)
    with pytest.raises(ValueError, match="pixels"):
        viewer.gallery([root])


def test_audit_required_before_export(tmp_path, movie):
    root = recording(tmp_path, movie)
    (root / "q02/output.txt").write_text(PRIVATE)
    with pytest.raises(ValueError, match="verification failed") as exc:
        viewer.gallery([root], single_file=True)
    assert PRIVATE not in str(exc.value)


def test_video_clock_validates_rate_and_presentation_order(movie):
    numeric.camera_clock(movie, 5, 20)
    for n, hz in [(5, 25), (4, 20)]:
        with pytest.raises(ValueError):
            numeric.camera_clock(movie, n, hz)
    offset = movie.index(b"elst") + 16
    shifted = movie[:offset] + bytes([movie[offset] ^ 1]) + movie[offset + 1 :]
    with pytest.raises(ValueError):
        numeric.camera_clock(shifted, 5, 20)


def test_fast_rua_literal_and_servo_are_distinct():
    info = {"arm_frame": {}}
    goto = "robot.goto((0.476,-0.238,0.105), yaw=0, grip='open', speed=0.15)"
    close = "robot.gripper('close')"
    for raw in [
        goto + "\nOBSERVE",
        goto + "\n" + close + "\nEND",
        "robot.look('agentview')",
        close,
    ]:
        assert numeric.safe_output(raw, info) == raw
    target = {
        "x": -124,
        "y": -238,
        "z": 108.6,
        "yaw": 90,
        "grip": 0,
        "ticks": 14,
        "arm": {
            "x": 0.476,
            "y": -0.238,
            "z": 0.105,
            "pitch": 90,
            "yaw": 0,
            "roll": 0,
            "grip": 0,
        },
        "rotation": [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
    }
    assert numeric.target({"line": close, "target": target}, info) == target
    with pytest.raises(KeyError):
        numeric.target({"line": close}, info)
    for unsafe in [
        goto + " # " + PRIVATE,
        close + "\n/home/user",
        "robot.gripper('private')",
        "robot.goto(unknown())",
        "</script>",
        "robot.goto((1,",
    ]:
        assert numeric.safe_output(unsafe, info) is None


def test_telemetry_numeric_allowlist():
    state = {"eef": [0, 0.1, 0.2], "yaw": 0, "width": 0.075}
    for backend, count in (("mujoco", 16), ("isaac", 14)):
        joints = (
            [0] * count
            if count == 16
            else {
                f"{side}_{part}_joint_state": [0] * n
                for side in ("left", "right")
                for part, n in (("arm", 6), ("ee", 1))
            }
        )
        tick = numeric.feedback(
            dict(state, joints=joints, action=joints), "robodojo", backend
        )
        assert tick["action"] == tick["joints"] == joints
    command = {
        "q_start": [0] * 7,
        "q_target": [1] * 7,
        "qd_target": [2] * 7,
        "gripper_target": 0.5,
        "gripper_ramp": [0.5] * 25,
        "extra": PRIVATE,
    }
    twin = dict(state, opening_mm=75, qpos=[0] * 9, action=command)
    tick = numeric.feedback(twin, "robotwin", None)
    assert tick["action"]["q_target"] == [1] * 7
    assert PRIVATE not in json.dumps(tick)
    for bad in [True, "/tmp/private", float("nan"), float("inf")]:
        command["q_target"][0] = bad
        with pytest.raises(ValueError):
            numeric.feedback(twin, "robotwin", None)
