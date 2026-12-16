"""Round-trip real command and review pixels through the private input viewer."""

import json
import sys
import zipfile
from base64 import b64decode
from contextlib import closing
from io import BytesIO

import pytest
from PIL import Image

from streamrua import input_viewer as viewer
from streamrua.evidence import Ledger, inputs, pixels_sha, save
from tools.traces import TRACE_DIR, load


@pytest.fixture(scope="module")
def sample():
    docs = TRACE_DIR.parents[1]
    data = json.loads((docs / "data/four.json").read_text())
    trace = load("D02", TRACE_DIR)
    requests = {r["seq"]: r for r in data["episodes"]["D02"]["requests"]}

    def read(seq):
        q = requests[seq]
        req = {
            k: q[k]
            for k in (
                "seq",
                "worker",
                "step",
                "version",
                "kind",
                "instruction",
                "previous",
                "held",
                "grip_check",
            )
        }
        req["proposals"] = trace["snapshot_boxes"][str(q["step"])]
        req["audio_path"] = "private-recording.wav"
        reply = dict(
            seq=seq,
            version=q["version"],
            instruction=q["instruction"],
            prompt=q["vision"],
            token_count=q["visual_tokens"],
            image_grid_thw=q["grids"],
            rgb_sha256=q["pixels"],
            raw_top_text=q["raw"],
            constrained_token=q["allowed"],
            margin=q["margin"],
            min_margin=q["threshold"],
            selected=q["selected"],
            tools=q["choices"],
            logits=q["scores"],
            device="private-device",
        )
        if q["motion"]:
            reply["program"] = dict(
                prompt=q["motion"],
                prompt_tokens=q["prompt_tokens"],
                text=q["text"],
                stop_reason=q["stop"],
                ids=q["ids"],
            )
        with Image.open(docs / data["images"][q["pixels"][0]]["path"]) as frame:
            images = inputs(frame.convert("RGB"), req["proposals"])
        assert [pixels_sha(image) for image in images] == q["pixels"]
        return req, reply, images

    return read


def test_archive_and_online_view_share_one_command_snapshot(sample, tmp_path):
    save(tmp_path / "metadata.json", {})
    recent = viewer.Recent()
    events = load("D02", TRACE_DIR)["events"]
    with closing(Ledger(tmp_path)) as ledger:
        ledger.recent = recent
        for seq in (8, 7):  # Review returns before the full motion program.
            req, reply, images = sample(seq)
            ledger.tasks.append(
                ledger.disk.submit(ledger.archive, seq, images, req, reply)
            )
        for event in events:
            if event.get("seq") in (7, 8):
                ledger.tasks.append(ledger.disk.submit(ledger.write, event))

    assert recent.index(events) == [{"seq": 7, "first": 42}]
    assert recent.get(8) is None
    saved = viewer.capture(tmp_path)
    assert saved == dict(
        model="Fast-RUA-4B-SFT", requests=[dict(recent.get(7), first=42)]
    )
    command, review = viewer.capture(tmp_path, reviews=True)["requests"]
    assert command["instruction"] == "换成牛奶。"
    assert command["text"].startswith("G -125 -239 237\n")
    assert command["motion"] == sample(7)[1]["program"]["prompt"]
    assert review["step"] == 42 and review["review"]["step"] == 47
    assert review["review"]["choice"] == review["review"]["expected"]
    assert review["motion"] is review["text"] is None and review["ids"] == []
    for entry in (command, review):
        assert "private-" not in viewer.encode(entry)
        for image, digest in zip(entry["images"], entry["pixels"], strict=True):
            with Image.open(BytesIO(b64decode(image))) as decoded:
                assert decoded.format == "PNG" and pixels_sha(decoded) == digest


def test_only_eight_most_recent_commands_are_retained(sample):
    recent = viewer.Recent()
    req, reply, _ = sample(7)
    for seq in range(1, 11):
        recent.add(dict(req, seq=seq), dict(reply, seq=seq), (b"a", b"b", b"c"))
    recent.add(dict(req, seq=11, kind="observe"), {}, ())
    events = [
        dict(event="discard", seq=9, reason="stale_version"),
        dict(event="handover", seq=10, step=61),
    ]
    assert recent.index(events) == [
        *[dict(seq=i) for i in range(3, 9)],
        dict(seq=9, discard="stale_version"),
        dict(seq=10, first=62),
    ]
    assert recent.get(2) is recent.get(11) is None and recent.get(3)["seq"] == 3


@pytest.mark.parametrize("field", ["seq", "version", "instruction", "crop"])
def test_corrupt_capture_stops_export(sample, tmp_path, field):
    req, reply, images = sample(7)
    save(tmp_path / "metadata.json", {})
    if field == "crop":
        images[1], images[2] = images[2], images[1]
    else:
        reply[field] = None
    with closing(Ledger(tmp_path)) as ledger:
        ledger.archive(7, images, req, reply)
    with pytest.raises(ValueError, match="mismatch|Mismatched|Instruction changed"):
        viewer.capture(tmp_path)


@pytest.mark.parametrize("name", ["input.json", "output.json", "scene.png"])
def test_duplicate_archive_members_are_ambiguous_even_if_identical(
    sample, tmp_path, name
):
    req, reply, images = sample(7)
    save(tmp_path / "metadata.json", {})
    with closing(Ledger(tmp_path)) as ledger:
        ledger.archive(7, images, req, reply)
    member = "00007/" + name
    with zipfile.ZipFile(tmp_path / "inference.zip", "a") as archive:
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr(member, archive.read(member))
    with pytest.raises(ValueError, match="Duplicate"):
        viewer.capture(tmp_path)


@pytest.mark.parametrize("folder,seq", [(8, 7), (7, 7.0), (1, True)])
def test_matching_request_and_reply_must_also_match_their_directory(
    sample, tmp_path, folder, seq
):
    req, reply, images = sample(7)
    req["seq"] = reply["seq"] = seq
    save(tmp_path / "metadata.json", {})
    with closing(Ledger(tmp_path)) as ledger:
        ledger.archive(folder, images, req, reply)
    with pytest.raises(ValueError, match="Mismatched"):
        viewer.capture(tmp_path)


def test_one_sequence_cannot_have_two_directory_spellings(sample, tmp_path):
    req, reply, images = sample(7)
    save(tmp_path / "metadata.json", {})
    with closing(Ledger(tmp_path)) as ledger:
        ledger.archive(7, images, req, reply)
    with zipfile.ZipFile(tmp_path / "inference.zip", "a") as archive:
        for member in archive.namelist():
            archive.writestr("0" + member, archive.read(member))
    with pytest.raises(ValueError, match="Mismatched"):
        viewer.capture(tmp_path)


@pytest.mark.parametrize("key", ["seq", "version"])
def test_reply_ids_cannot_alias_integers(sample, key):
    req, reply, _ = sample(7)
    reply[key] = float(req[key])
    with pytest.raises(ValueError, match="Mismatched"):
        viewer.content(req, reply)


def test_private_export_never_clobbers_a_file_or_interprets_markup(
    tmp_path, monkeypatch
):
    path = tmp_path / "private.html"
    text = "</script><img src=x>用户指令"
    report = dict(model="local", requests=[dict(instruction=text)])
    monkeypatch.setattr(viewer, "capture", lambda run, reviews: report)
    monkeypatch.setattr(sys, "argv", ["inputs", str(tmp_path), "--output", str(path)])
    viewer.main()
    assert path.stat().st_mode & 0o777 == 0o600
    page = path.read_bytes()
    assert b"connect-src 'none'" in page and text.encode() not in page
    assert b"INPUT_DATA_HERE" not in page and b"REQUEST_JS_HERE" not in page
    with pytest.raises(FileExistsError):
        viewer.main()
    assert path.read_bytes() == page
    with pytest.raises(ValueError):
        viewer.html(key="live", report=report)
