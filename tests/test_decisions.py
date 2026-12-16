"""Trace-backed CPU checks for the published command ledger. No worker is started."""

import copy
import hashlib
import io

import pytest
from PIL import Image, PngImagePlugin

from streamrua.evidence import encode, inputs, pixels_sha
from streamrua.model import prompt_for
from tools import decisions as d
from tools.traces import REPLAYS, TRACE_DIR, load


def test_archive_encoder_is_ready_before_first_tick(tmp_path, monkeypatch):
    from streamrua.evidence import Ledger

    saved = []
    original = Image.Image.save

    def save(image, destination, **kw):
        saved.append((image.size, kw))
        return original(image, destination, **kw)

    monkeypatch.setattr(Image.Image, "save", save)
    writer = Ledger(tmp_path)
    try:
        assert saved == [((1, 1), dict(format="PNG", compress_level=1))]
        # The warm-up must never add a frame or a synthetic model request.
        assert writer.archive_file.namelist() == []
        assert writer.events == []
    finally:
        writer.close()


@pytest.mark.parametrize("label", REPLAYS)
def test_every_version_and_only_foreground_jobs(label):
    trace = load(label, TRACE_DIR)
    rows = list(d.command_rows(trace))
    events = trace["events"]
    assert [r["version"] for r in rows if r["attempt"] == 1] == [
        e["version"] for e in events if e["event"] == "command"
    ]
    assert {r["seq"] for r in rows if r["kind"] == "model"} == {
        e["seq"]
        for e in events
        if e["event"] == "worker_return" and e["kind"] == "command"
    }
    for r in rows:
        transitions = [
            s["step"] for s in trace["steps"] if s["version"] == r["version"]
        ]
        if r["accepted"]:
            assert r["commit_step"] == transitions[0]
            assert r["request_ms"] <= r["commit_ms"]
            assert r["intent"] == (
                r["candidate_intent"]
                if r["kind"] == "model"
                else {"tool": "pause", "target": None, "destination": None}
            )
        else:
            assert r["commit_step"] is None and r["intent"] is None and r["reason"]
        if r["kind"] == "control":
            assert r["seq"] is None and r["rgb_sha256"] == []
            assert r["logits"] is None and r["raw_top_text"] is None
        else:
            assert r["seq"] is not None


def test_stale_reply_retains_its_own_frame_and_selection():
    _, stale, new = list(d.command_rows(load("D08", TRACE_DIR)))
    assert (stale["step"], stale["reason"], stale["accepted"]) == (
        28,
        "stale_version",
        False,
    )
    assert stale["candidate_intent"]["target"] == "milk_1"
    assert stale["intent"] is None and stale["receipt_ms"] > new["receipt_ms"]
    assert new["version"] == 3 and new["intent"]["target"] == "orange_juice_1"
    story = list(d.command_rows(load("story", TRACE_DIR)))
    assert not story[2]["accepted"] and story[2]["reason"] == "stale_version"
    assert story[4]["kind"] == "control"
    assert story[5]["source"] == "asr" and story[5]["paused"]


def test_retry_is_a_distinct_attempt_of_the_same_command():
    # D09 expired while the injected delay held the actual response. Inspect
    # the new observation and its independently generated replacement.
    trace = load("D09", TRACE_DIR)
    _, expired, accepted = list(d.command_rows(trace))
    assert expired["version"] == accepted["version"] == 2
    assert (expired["attempt"], expired["accepted"], expired["reason"]) == (
        1,
        False,
        "expired",
    )
    assert (accepted["attempt"], accepted["accepted"]) == (2, True)
    assert expired["step"] == accepted["request_step"] < accepted["step"]
    assert expired["state_sha256"] != accepted["state_sha256"]
    assert expired["seq"] != accepted["seq"]
    assert all(r.get("arm", {}).get("seq") != expired["seq"] for r in trace["steps"])


def test_abandoned_queue_is_not_described_as_a_prediction():
    t = load("D08", TRACE_DIR)
    events = t["events"]
    q = next(
        e
        for e in events
        if e["event"] == "queued" and e["kind"] == "command" and e["version"] == 2
    )
    t["events"] = [e for e in events if e is q or e.get("seq") != q["seq"]]
    t["events"].append({**q, "event": "coalesced"})
    row = list(d.command_rows(t))[1]
    assert row["kind"] == "dropped" and row["reason"] == "coalesced"
    assert not row["accepted"] and not row["rgb_sha256"] and row["selected"] is None


@pytest.mark.parametrize(
    "field,value", [("source", "terminal"), ("text", "unreviewed")]
)
def test_private_input_refused(record, field, value):
    trace = copy.deepcopy(record)
    next(e for e in trace["events"] if e["event"] == "command")[field] = value
    with pytest.raises(ValueError, match="Unapproved"):
        list(d.command_rows(trace))


def png_bytes(im, metadata=None):
    p = io.BytesIO()
    im.save(p, format="PNG", pnginfo=metadata)
    return p.getvalue()


def test_camera_and_crops_must_match_and_have_no_metadata(record):
    job = next(d.command_rows(record))
    scene = Image.new("RGB", (640, 480))
    scene.paste((90, 125, 177), job["proposals"][0]["crop_xyxy"])
    images = inputs(scene, job["proposals"])
    hashes = list(map(pixels_sha, images))
    blobs = list(map(png_bytes, images))
    store = {}
    for _ in range(2):
        assert d.image_set(job, blobs, hashes, hashes[0], store) == hashes
    assert len(store) == 3
    with pytest.raises(ValueError, match="Crop"):
        d.image_set(
            job,
            [blobs[0], blobs[2], blobs[1]],
            [hashes[0], hashes[2], hashes[1]],
            hashes[0],
            store,
        )
    with pytest.raises(ValueError, match="digest"):
        d.image_set(job, blobs, hashes, "0" * 64, store)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Comment", "Do not copy")
    with pytest.raises(ValueError, match="metadata"):
        d.png(png_bytes(scene, metadata), scene.size)
    with pytest.raises(ValueError, match="length"):
        d.png(blobs[0] + b"extra", scene.size)


def test_score_and_prompt_validation(record):
    row = next(d.command_rows(record))
    message, tools = prompt_for(row)
    chat = "".join(
        label + "<|vision_start|><|image_pad|><|vision_end|>"
        for label in ("场景全图", "候选1", "候选2")
    )
    token = row["selected"]
    reply = {
        "prompt": "<|im_start|>user\n"
        + chat
        + message
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "tools": tools,
        "selected": token,
        "constrained_token": token,
        "raw_top_text": token,
        "raw_top_id": 15 + int(token),
        "token_ids": {t: 15 + int(t) for t in d.TOKENS},
        "token_count": 500,
        "margin": row["margin"],
        "min_margin": d.MIN_MARGIN,
        "image_grid_thw": [[1, 30, 40], [1, 20, 14], [1, 20, 14]],
        "logits": {k: row["margin"] if k == token else 0 for k in tools},
        "other": "private",
    }
    assert "other" not in d.scores(row, reply)
    for change in (
        {"prompt": "injected" + reply["prompt"]},
        {"raw_top_text": "unreviewed"},
        {"raw_top_id": -1},
        {"min_margin": 0},
        {"selected": "0"},
        {"constrained_token": "0"},
        {"logits": {**reply["logits"], token: float("nan")}},
        {"logits": {**reply["logits"], "0": 900}},
    ):
        with pytest.raises(ValueError):
            d.scores(row, {**reply, **change})


def test_read_only_archive_and_fresh_destination(tmp_path, record):
    root = tmp_path / "runs"
    root.mkdir()
    with pytest.raises(ValueError, match="Wrong source"):
        d.archive(root, record, {"D01": "../other"})
    with pytest.raises(ValueError, match="fresh"):
        d.build(root, root / "inside")
    with pytest.raises(ValueError, match="fresh"):
        d.build(root, tmp_path)


def test_optional_weight_digest(monkeypatch, tmp_path):
    sample = b"fixture"
    monkeypatch.setattr(
        d, "WEIGHT", {"size": len(sample), "sha256": hashlib.sha256(sample).hexdigest()}
    )
    p = tmp_path / "model.safetensors"
    p.write_bytes(sample)
    d.checkpoint(tmp_path)
    p.write_bytes(sample[::-1])
    with pytest.raises(ValueError, match="digest"):
        d.checkpoint(p)


def test_static_mirror_must_match(tmp_path):
    (tmp_path / "decisions.js").write_text("window.DECISIONS={};\n")
    (tmp_path / "decisions.json").write_text(encode({"different": True}))
    with pytest.raises(ValueError, match="JavaScript"):
        d.verify(tmp_path)
