"""Offline manifest and HTML checks with placeholder bytes in pytest's temp tree."""

import base64
import hashlib
import json
import re
from urllib.parse import unquote

import pytest

from tools.v05 import screening

INJECTION = '</script><img src="https://invalid.example/" onerror="fail()"> & \u2028'


def put(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(content, bytes):
        content = json.dumps(content, ensure_ascii=False).encode()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def recording(root, name, hold=False):
    code, number = name.split("-")
    folder = root / "demos" / name
    receipt = put(root / "evidence" / f"{name}.receipts.json", {})
    report = {
        "case": code,
        "attempt": int(number),
        "platform": "fixture",
        "files": 0,
        "receipt": receipt,
        "success": False,
        "task": {
            "success": True,
            "checks": {"example": True},
            "metrics": {
                "control_steps": 201,
                "native_step_limit": 200,
                "within_native_budget": False,
            },
        },
        "mechanism": {"item": False},
        "failure": {"error": INJECTION},
    }
    score = put(root / "reports" / f"{name}.json", report)
    data = {
        "case": code,
        "attempt": int(number),
        "platform": "fixture",
        "fps": 30,
        "audio_hz": 48000,
        "samples": list(range(90)),
        "receipt": receipt,
        "scored_success": False,
        "report_sha256": score,
        "movie": {"frames": 90, "sha256": put(folder / f"{code}.mp4", b"placeholder")},
        "cameras": {"wide": "source"},
        "cue_sheet": [
            {
                "start": 4800,
                "end": 9600,
                "channel": "user",
                "en": INJECTION,
                "zh": "测试",
            }
        ],
    }
    if hold:
        data.update(origin_ns=0, last_physics_ns=750_000_000, end_ns=2_950_000_000)
    edition = put(folder / "edition.json", data)
    put(
        folder / "timeline.json",
        [
            {"event": "contact", "seconds": -0.2},
            {"event": "paused", "seconds": 1.002, "source_row": 13, "step": 8},
            {"event": "decision", "seconds": 2, "applied": False, "choice": INJECTION},
            {"event": "halt", "seconds": 3.01},
        ],
    )
    angles = root / "angles" / name
    put(
        angles / "angles.json",
        {
            "edition": edition,
            "receipt": receipt,
            "fps": 30,
            "cameras": data["cameras"],
            "preview": {"audio": False},
            "sha256": {
                "wide": put(angles / "wide.mp4", b"placeholder"),
                "preview": put(angles / "preview.mp4", b"short placeholder"),
            },
        },
    )
    return {"episode": edition, "score": score, "receipt": receipt}


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(screening, "_font", lambda *args: "data:font/woff;base64,")
    root = tmp_path / "library #1 & 测试"
    source = recording(root, "qa-012")
    config = put(root / "evidence/qa-012.json", {})
    put(
        root / "evidence/attempts.json",
        {
            "count": 2,
            "attempts": [
                {
                    "id": "qa-011",
                    "index": 11,
                    "case": "qa",
                    "platform": "fixture",
                    "success": False,
                    "failure": "incomplete",
                },
                {
                    "id": "qa-012",
                    "index": 12,
                    "case": "qa",
                    "platform": "fixture",
                    "success": False,
                    "files": 0,
                    "receipt": source["receipt"],
                    "report": source["score"],
                    "config": config,
                },
            ],
        },
    )
    return root


def payload(page):
    text = page.read_text(encoding="utf-8")
    return json.loads(text.split('id="data">')[1].split("</script>")[0])


def test_local_only_bilingual_page_with_source_clocks(library, tmp_path):
    page = screening.publish(library, tmp_path / "showing")
    text = page.read_text(encoding="utf-8")
    assert page.name == "index.html"
    assert "connect-src 'none'" in text
    script = re.search(r"<script>(.*?)</script>", text, re.DOTALL)[1]
    sha = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{sha}'" in text
    assert INJECTION not in text and ".innerHTML" not in script
    assert text.count("</script>") == 2 and str(tmp_path) not in text
    data = payload(page)
    assert data["film"] is None
    (demo,) = data["demos"]
    assert demo["poster"] is None and demo["duration"] == 3
    assert demo["cues"] == [[0.1, 0.2, "user", INJECTION, "测试"]]
    assert demo["events"] == [
        [31 / 30, "paused", 8, 13, "", False, 1.002, None, False],
        [2, "decision", None, None, INJECTION, True, 2, None, False],
    ]
    assert not demo["retained"]
    assert [view for view, _ in demo["views"]] == ["edit", "wide"]
    assert demo["links"]["preview"].endswith("/preview.mp4")
    early, selected = data["records"]
    assert early["reason"] == "incomplete" and early["passed"] is False
    assert selected["passed"] is False and selected["task"] is True
    assert selected["budget"] == [201, 200, False]
    assert selected["mechanism"] == {"item": False} and selected["reason"] == INJECTION
    for link in [data["index"], *selected["links"].values(), *demo["links"].values()]:
        if link:
            assert link.startswith("./") and "#" not in link
            assert (page.parent / unquote(link)).is_file()
    with pytest.raises(FileExistsError):
        screening.publish(library, page)
    copy = screening.publish(library, page.parent / "copy.html")
    assert page.read_bytes() == copy.read_bytes()


def test_feature_chapters_selection_and_edition_binding(library, tmp_path):
    first, second = (
        recording(library, "qb-006", hold=True),
        recording(library, "qa-012"),
    )
    takes = ["qb-006", "qa-012"]
    plan = {
        "recipe": {
            "takes": takes,
            "reels": [
                {"take": takes[0], "at": 15, "n": 30},
                {"grid": [{"take": take, "at": 0} for take in takes], "n": 30},
                {"end": True, "n": 30},
            ],
        },
        "reel_start_frames": [0, 30, 60],
        "fps": 30,
        "sources": dict(zip(takes, (first, second))),
        "film": {
            "frames": 90,
            "sha256": put(library / "film/still-holding.mp4", b"placeholder"),
        },
    }
    manifest = library / "film/film.json"
    put(manifest, plan)
    page = payload(screening.publish(library, tmp_path / "main.html"))
    assert [m["id"] for m in page["demos"]] == takes
    assert page["film"]["events"] == [[0, takes[0], 0.5], [1, "grid"], [2, "end"]]
    assert page["demos"][0]["retained"] == [[0.75, 3, takes[0]]]
    assert page["film"]["retained"] == [[0.25, 1, takes[0]], [1.75, 2, takes[0]]]
    selection = tmp_path / "selection.json"
    put(selection, {"takes": [takes[1]]})
    selected = payload(screening.publish(library, tmp_path / "part.html", selection))
    assert selected["film"] is None and len(selected["demos"]) == 1
    assert len(selected["records"]) == 3
    first["receipt"] = "wrong"
    put(manifest, plan)
    with pytest.raises(ValueError, match="mismatch"):
        screening.publish(library, tmp_path / "invalid.html")


@pytest.mark.parametrize("selection", [[], ["../qa-012"], ["qa-012"] * 2, ["qa-991"]])
def test_reject_invalid_programmes(library, tmp_path, selection):
    with pytest.raises(ValueError):
        screening.publish(library, tmp_path / "out", selection)


@pytest.mark.parametrize(
    "file",
    [
        "demos/qa-012/qa.mp4",
        "angles/qa-012/wide.mp4",
        "reports/qa-012.json",
        "evidence/qa-012.json",
        "evidence/qa-012.receipts.json",
    ],
)
def test_reject_tampering(library, tmp_path, file):
    path = library / file
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="mismatch"):
        screening.publish(library, tmp_path / "page.html")
    assert not (tmp_path / "page.html").exists()


def test_no_symlink_escape(library, tmp_path):
    outside = tmp_path / "private.jpg"
    outside.write_bytes(b"private")
    (library / "demos/qa-012/poster.jpg").symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        screening.publish(library, tmp_path / "page.html")


def test_unscored_edition_cannot_supply_its_own_verdict(library, tmp_path):
    (library / "reports/qa-012.json").unlink()
    (library / "evidence/attempts.json").unlink()
    (library / "demos/qa-012/timeline.json").unlink()
    data = payload(screening.publish(library, tmp_path / "out"))
    assert not data["records"] and data["demos"][0]["passed"] is None
    assert not data["demos"][0]["events"]


def test_timeline_signal_clocks_keep_source_rows_and_log_time(library, tmp_path):
    from tools.v05.edition import timeline

    # Logs can arrive well after capture. Use large integers so that casting
    # absolute nanoseconds to JS numbers would lose precision.
    origin = 2**54 + 1
    events = [
        {"event": "speech", "ns": origin + 97_000_000, "start_ns": origin},
        {
            "event": "onset",
            "ns": origin + 160_000_000,
            "onset_ns": origin + 100_000_001,
        },
        {
            "event": "final",
            "ns": origin + 1_910_000_000,
            "final_ns": origin + 1_050_000_000,
            "intent": "task",
        },
        {
            "event": "voiced",
            "ns": origin + 2_210_000_000,
            "first_ns": origin + 2_140_000_000,
        },
    ]
    for i, event in enumerate(events):
        event.update(step=i, turn_id=1)
    rows = timeline(events, origin)
    assert len(rows) == len(events)
    for i, (item, source) in enumerate(zip(rows, events), 1):
        assert item["source_row"] == i and source.items() <= item.items()
    assert rows[2]["seconds"] == 1.91 and rows[2]["frame_at_or_after"] == 58
    folder = library / "demos/qa-012"
    edition = folder / "edition.json"
    data = json.loads(edition.read_text())
    data.update(
        origin_ns=origin,
        last_physics_ns=origin + 2_950_000_000,
        end_ns=origin + 2_950_000_000,
        timeline_sha256=put(folder / "timeline.json", rows),
    )
    angles = library / "angles/qa-012/angles.json"
    put(angles, {**json.loads(angles.read_text()), "edition": put(edition, data)})
    demo = payload(screening.publish(library, tmp_path / "show"))["demos"][0]
    assert not demo["retained"]
    assert demo["events"] == [
        [0, "speech", None, 1, "", False, 0, 1, False],
        [4 / 30, "onset", None, 2, "", False, 0.100000001, 1, False],
        [32 / 30, "asr_final", None, 3, "", False, 1.05, 1, False],
        [58 / 30, "final", 2, 3, "task", False, 1.91, 1, False],
        [65 / 30, "voiced", None, 4, "", False, 2.14, 1, False],
    ]
    rows[0]["start_ns"] += 1
    put(folder / "timeline.json", rows)
    with pytest.raises(ValueError, match="mismatch"):
        screening.publish(library, tmp_path / "changed")


def test_legacy_audio_events_mark_the_log_clock_and_never_invent_asr():
    rows = [{"event": "onset", "seconds": 0.25}, {"event": "final", "seconds": 1.25}]
    onset, decision = screening._events(rows, 30, 2)
    assert onset[-1] is True and onset[6] == 0.25
    assert decision[1] == "final" and decision[-1] is False
    with pytest.raises(ValueError, match="event frame"):
        screening._events([{**rows[0], "frame_at_or_after": 15}], 30, 2)


def test_delayed_notification_can_follow_a_cancelled_playback_in_the_log():
    rows = [
        {
            "event": "playback",
            "ns": 105_000_000,
            "seconds": 0.105,
            "source_row": 8,
            "cancelled": True,
        },
        {
            "event": "speech",
            "ns": 120_000_000,
            "seconds": 0.12,
            "source_row": 9,
            "start_ns": 20_000_000,
        },
        {
            "event": "onset",
            "ns": 121_000_000,
            "seconds": 0.121,
            "source_row": 10,
            "onset_ns": 102_000_000,
        },
    ]
    marks = screening._events(rows, 30, 1, origin=0)
    # Even when two source times map to the same output frame, order by
    # occurrence time. Never turn a cancellation into an interruption claim.
    assert [(m[1], m[3], m[6]) for m in marks] == [
        ("speech", 9, 0.02),
        ("onset", 10, 0.102),
        ("playback", 8, 0.105),
    ]
    assert marks[1][0] == marks[2][0]
