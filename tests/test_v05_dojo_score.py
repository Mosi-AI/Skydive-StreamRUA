"""Tests for offline predicates only. Tiny boundary cases, no task scripts."""

from __future__ import annotations

import hashlib
import json
import math

import pytest
from PIL import Image

from streamrua.shared.dojo.audit import _PoseReference
from streamrua.shared.dojo.pose import segment
from streamrua.v05.dojo.audit import JointReference, _commands, timeline
from streamrua.v05.dojo.motion import joint_segment, parse
from streamrua.v05.dojo.physical import BOTTLE, CAR, _carry, _centre, _flatness
from streamrua.v05.dojo.score import _verify_first, _verify_frame, evaluate
from streamrua.v05.dojo.view import SIZE


def test_reject_reencoded_frame_with_changed_pixel_or_history(tmp_path):
    image = Image.new("RGB", SIZE)
    receipt = {"film_sha256": hashlib.sha256(image.tobytes()).hexdigest()}
    frame = {"path": "pixel.png"}
    path = tmp_path / frame["path"]
    image.save(path)
    frame["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _verify_frame(tmp_path, frame, receipt)
    image.putpixel((0, 0), (1, 0, 0))
    image.save(path)
    frame["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="exposure"):
        _verify_frame(tmp_path, frame, receipt)
    first = image.crop((0, 0, 640, 480))
    first.save(tmp_path / "first.png")
    prior = {
        "rgb": hashlib.sha256(first.tobytes()).hexdigest(),
        "image_step": 0,
        "sensors": "history",
    }
    doc = {
        "previous": None,
        "image_step": 12,
        "first_rgb": prior["rgb"],
        "prompt": "history",
    }
    _verify_first(tmp_path, doc, prior)
    with pytest.raises(ValueError, match="memory"):
        _verify_first(tmp_path, dict(doc, prompt="changed"), prior)


def test_native_bottom_origin_and_unrestricted_horizontal_rotation():
    h = math.sqrt(0.5)
    lying = [0.100, -0.220, 0.79, h, -h, 0.0, 0.0]
    assert _centre(BOTTLE, lying) == pytest.approx((100, -109.7, 790))
    assert _flatness(lying) < 1e-5
    quarter = [0.100, -0.220, 0.79, 0.5, -0.5, -0.5, 0.5]
    assert _centre(BOTTLE, quarter) == pytest.approx((-10.3, -220, 790))
    assert _flatness(quarter) < 1e-5
    upright = [0.100, -0.220, 0.765, 1, 0, 0, 0]
    assert _flatness(upright) == pytest.approx(90.0)


def test_contact_window_counts_true_bilateral_substeps():
    def sample(y, z, contact=1023):
        item = {"pose": [0, y, z, 1, 0, 0, 0], "bilateral": contact, "supported": 0}
        return {"objects": {CAR: item}}

    window = [sample(0, 0, 0)] + [sample(-0.05, 0.11) for _ in range(8)]
    assert _carry(window, CAR, 1, 7, 8, 8)["held"]
    window[1] = sample(-0.05, 0.11, 0b1111)
    result = _carry(window, CAR, 1, 7, 8, 8)
    assert not result["held"] and result["missing_bilateral_substeps"] == 6
    window[1] = sample(-0.05, 0.11)
    window[5]["objects"][CAR]["supported"] = 1
    assert not _carry(window, CAR, 1, 7, 8, 8)["held"]
    window[5]["objects"][CAR]["supported"] = 0
    window[7] = sample(0.05, 0.11)
    assert not _carry(window, CAR, 1, 7, 8, 8)["held"]


@pytest.mark.parametrize(
    ("line", "plan", "check"),
    [
        ("MOVE6 140 -180 145 8 -14 -80 78 60", segment, _PoseReference),
        ("MOVEJ6 140 -180 145 8 -14 7 65 50", joint_segment, JointReference),
    ],
)
def test_independent_fk_accepts_exact_partial_prefix_only(line, plan, check):
    encoders, drive, bias = [0.0] * 6, 0.6, 0.00025
    path, jaw = plan(parse(line), encoders, drive, bias)
    audit = check(line, encoders, drive, bias)
    for i in range(3):
        assert not audit.check(path[i].tolist(), float(jaw[i]))
    with pytest.raises(ValueError):
        audit.check(path[3].tolist(), float(jaw[3]) - 0.0001)
    altered_endpoint = check(line.replace("140", "143"), encoders, drive, bias)
    with pytest.raises(ValueError):
        altered_endpoint.check(path[0].tolist(), float(jaw[0]))


def test_raw_line_matching_rejects_duplicate_start_and_different_pose(tmp_path):
    seq = tmp_path / "queries" / "0001"
    seq.mkdir(parents=True)
    line = "MOVE6 140 -180 145 8 -14 -80 78 60"
    (seq / "raw.txt").write_text("\n" + line + "\nOBSERVE\n")
    event = {"event": "start", "step": 4, "seq": 1, "index": 0, "line": line}
    assert _commands(tmp_path, [event]) == ({4: event}, {})
    with pytest.raises(ValueError, match="duplicate"):
        _commands(tmp_path, [event, dict(event, step=5)])
    with pytest.raises(ValueError, match="raw"):
        _commands(tmp_path, [dict(event, line=line.replace("140", "141"))])


def test_boundary_clock_missing_solver_samples_and_discontinuous_steps():
    def row(t):
        return {
            "step": t,
            "begin": t * 100,
            "end": t * 100 + 90,
            "state": {
                "step": t,
                "time_s": t / 25,
                "physx_step": t * 10 + 81,
                "terminal": False,
                "objects": {
                    i: {"pose": [0, 0, 0, 1, 0, 0, 0], "bilateral": 0, "supported": 0}
                    for i in range(11)
                },
                "profile_ns": {
                    "physics_begin": 101,
                    "physics_end": 160,
                    "encoder_samples": list(range(105, 155, 5)),
                },
            },
        }

    obs = row(1)
    timeline([row(0), obs])
    obs["state"]["profile_ns"]["encoder_samples"][2] = 110
    with pytest.raises(ValueError, match="clock"):
        timeline([row(0), obs])
    with pytest.raises(ValueError, match="discontinuity"):
        timeline([row(0), row(2)])


def test_failed_partial_record_preserves_progress(tmp_path):
    event = {"event": "final", "text": "已收到的语音"}
    (tmp_path / "events.jsonl").write_text(json.dumps(event))
    (tmp_path / "states.jsonl").write_text("")
    result = evaluate(tmp_path)
    assert result["success"] is False and "invalid" in result
    assert result["recognized"] == [event["text"]]
