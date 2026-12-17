"""Presentation and CPU diagnostics consume captured evidence read-only."""

import json
import math

import pytest

from tools.v05 import prefix_probe


def test_floor_to_completed_sample():
    pytest.importorskip("PIL")
    from tools.v05.exposures import SEC, grid

    ticks = [i * SEC // 250 for i in range(501)]
    selected = grid(ticks, 0)
    assert len(selected) == 61 and selected[-1] == 500
    for n, idx in enumerate(selected[:-1]):
        assert ticks[idx] <= n * SEC // 30 < ticks[idx + 1]
        assert idx == math.floor(n * 250 / 30)
    with pytest.raises(ValueError):
        grid([0, 2, 2], 0)


def test_partial_line_not_counted(monkeypatch):
    calls = []
    monkeypatch.setattr(
        prefix_probe.DualPoseMove, "parse", lambda text, bounds: calls.append(text)
    )
    r = {"parts": [[1, "x"], [5, "y"]], "elapsed_ns": 11, "stop_type": "limit"}
    prefix_probe.inspect(r, {})
    assert r["first_numeric_line_ns"] is None and not calls
    r.update(stop_type="eos")
    prefix_probe.inspect(r, {})
    assert calls == ["xy"] and r["first_numeric_line_ns"] == 11
    r["parts"].append([8, "\nz"])
    prefix_probe.inspect(r, {})
    assert calls == ["xy", "xy"] and r["first_numeric_line_ns"] == 8


def test_dynamic_reading_does_not_enter_initial_prefix(tmp_path):
    (tmp_path / "meta.json").write_text(
        json.dumps({"info": {"sensor_protocol": "units"}})
    )
    doc = {
        "prompt": (
            "Earlier speech and commands that began, oldest first:\n"
            "User 1: initial\nold complete motion\n"
            "INTERRUPTED while running interrupted. Its endpoint was not reached.\n"
            "Second image is current.\nnever-use-this-suffix"
        ),
        "sensors": "new measurement",
        "encoders": "new joint reading",
    }
    static, live = prefix_probe.geometry_prefix(tmp_path, doc)
    assert "initial" in static and "interrupted" not in static
    assert "never-use-this-suffix" not in static + live
    assert "old complete motion" not in static + live
    assert all(
        x in live and x not in static
        for x in ("interrupted", doc["sensors"], doc["encoders"])
    )


def test_count_unique_wall_clock_overlap():
    pytest.importorskip("PIL")
    from tools.v05.timeline import overlaps, union

    decode = union([(2, 12), (1, 8), (9, 10), (25, 36)])
    assert decode == [(1, 12), (25, 36)]
    drives = [(0, 2), (3, 7), (7, 8), (11, 27), (34, 35)]
    assert overlaps(decode, drives) == overlaps(drives, decode) == 10
    assert overlaps([], drives) == 0
    with pytest.raises(ValueError, match="Overlapping"):
        overlaps(decode, [(7, 10), (6, 11)])
    with pytest.raises(ValueError, match="Inverted"):
        union([(2, 1)])


def test_compact_view_does_not_replay_interrupted_target(tmp_path):
    (tmp_path / "meta.json").write_text(
        json.dumps({"info": {"sensor_protocol": "protocol"}})
    )
    doc = {
        "prompt": "Earlier speech and commands that began, oldest first:\nUser 1: initial\nINTERRUPTED while running OLD. Its endpoint was not reached.\nSecond image is current.",
        "sensors": "D435 RGB-D\nUV 1,2..5,9 RGB [178, 2, 0] Z 1.0..5.0 top XY -31,28 4x5 at 4.5 deg\nUV 15,21..18,23 RGB [12, 22, 33] Z 5..6",
        "encoders": "current encoder",
    }
    static, live = prefix_probe.encoder_prefix(tmp_path, doc)
    assert "initial" in static and "OLD" not in static + live
    assert "encoder" not in static and "current encoder" in live
    assert "[178,2,0] -31,28 1.0..5.0 4x5 4.5 1,2..5,9" in live
    assert "[12,22,33] ? 5..6 ? ? 15,21..18,23" in live
    doc["sensors"] += "\nmissing"
    with pytest.raises(ValueError, match="measurement"):
        prefix_probe.encoder_prefix(tmp_path, doc)


def test_bisect_uses_preceding_exposure_not_future():
    pytest.importorskip("PIL")
    from tools.v05.display import Take, previous

    t = object.__new__(Take)
    t.zero, t.length = 2**53 + 37, 0.4
    t.stamps = [t.zero - 1, t.zero + 250_000_000]
    assert t.index(0) == t.index(0.249999999) == 0
    assert t.index(0.25) == 1
    with pytest.raises(ValueError, match="Outside"):
        t.index(0.5)
    assert previous([{"at": 5}], "at", 4.999) is None


def test_audio_respects_zero_runs_and_hashes(tmp_path):
    import hashlib
    import wave
    from types import SimpleNamespace

    np = pytest.importorskip("numpy")
    pytest.importorskip("av")
    pytest.importorskip("scipy")
    from tools.v05.encode import sound

    folder = tmp_path / "audio"
    folder.mkdir()
    events = []
    for i in (1, 2):
        path = folder / f"{i}.wav"
        with wave.open(str(path), "wb") as writer:
            writer.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            writer.writeframes(np.full(160, (i - 1) * 512, "<i2").tobytes())
        events.append(
            {
                "v": i,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "start": (i - 1) * 0.02,
            }
        )
    take = SimpleNamespace(audio=events, path=tmp_path, total=1)
    wav = sound(take)
    assert len(wav) == 1600 and not wav[:960].any() and wav[960:1440].any()
    events[1]["start"] = 0.004
    with pytest.raises(ValueError, match="overlapping"):
        sound(take)
    events[1]["start"] = 0.03
    with pytest.raises(ValueError, match="clock"):
        sound(take)
    events[1]["sha256"] = events[0]["sha256"]
    with pytest.raises(ValueError, match="utterance"):
        sound(take)


def test_raw_image_sheet_roundtrip(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    from tools.v05.timeline import sheet

    for i in range(1, 4):
        folder = tmp_path / f"queries/{i:04d}"
        folder.mkdir(parents=True)
        Image.new("RGB", (10, 5), (12, 121, 60 * i)).save(folder / "image.png")
    out = tmp_path / "sheet.webp"
    doc = sheet(tmp_path, [{"id": i} for i in (1, 2, 3)], out)
    with Image.open(out) as im:
        assert im.size == (20, 10) and doc["cols"] == 2
        assert im.getpixel((10, 4)) == (12, 121, 120)
        assert im.getpixel((0, 5)) == (12, 121, 180)
    with pytest.raises(FileExistsError):
        sheet(tmp_path, [{"id": 2}], out)


def test_refuse_replacing_film(tmp_path):
    pytest.importorskip("PIL")
    from tools.v05.pack import copy

    a, b = tmp_path / "first", tmp_path / "second"
    a.write_bytes(b"source")
    copy(a, b)
    copy(a, b)
    a.write_bytes(b"second edition")
    with pytest.raises(ValueError, match="Refusing"):
        copy(a, b)
    assert b.read_bytes() == b"source"


def test_portable_clock_provenance():
    from streamrua.v05.ledger import BASE
    from tools.v05.review import review

    docs = BASE / "docs/v05"
    records = review(docs)["records"]
    assert {x["scene"] for x in records} == set(
        json.loads((docs / "catalog.json").read_text())["available"]
    )
    for row in records:
        assert row["solver_before_reply_count"] <= len(row["first_drive_per_reply"])
        for w in row["first_drive_per_reply"]:
            assert w["line_before_reply_end_ms"] >= w["solver_before_reply_end_ms"]


def test_insert_floor_and_exact_source_rate():
    pytest.importorskip("PIL")
    from tools.v05.lenses import SEC, schedule

    zero = 2**54
    stamps = [zero + i * SEC // 250 for i in range(251)]
    schedule_rows = list(schedule(stamps, zero, 0, 10, 3))
    assert [r[:2] for r in schedule_rows] == [(3 * i, 25 * i) for i in range(10)]
    assert schedule_rows[0][2] == 0 and schedule_rows[-1][2] == 1
    with pytest.raises(ValueError, match="Out of range"):
        list(schedule(stamps, zero, 26, 4, 2))


def test_cut_order_and_real_voice_only(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("av")
    pytest.importorskip("scipy")
    from types import SimpleNamespace

    from tools.v05 import edit

    shot = edit.Shot("libero", 0, 15, 2, "track")
    with pytest.raises(ValueError, match="Overlap"):
        edit.boundaries([shot, edit.Shot("libero", 29, 1, 1, "track")])
    assert edit.boundaries([shot, edit.Shot("libero", 30, 2, 1, "track")]) == [(0, 17)]
    fixture = object.__new__(edit.Programme)
    fixture.total = 15
    fixture.first = []
    fixture.edits = []
    fixture.clips = []
    fixture.annotations = []
    fixture.samples = np.zeros(fixture.total * edit.SPF)
    fixture.shots = [shot]
    mono = np.arange(edit.AUDIO, dtype=float) / edit.AUDIO
    take = SimpleNamespace(
        total=30,
        trace={"events": []},
        audio=[{"v": 1, "start": 0.1, "end": 0.4, "sha256": "test"}],
    )
    fixture.takes = {"libero": SimpleNamespace(take=take)}
    monkeypatch.setattr(edit, "sound", lambda _: mono)
    with pytest.raises(ValueError, match="retimed"):
        fixture._layout()
    fixture.first.clear()
    fixture.edits.clear()
    fixture.shots = [edit.Shot("libero", 3, 15, 1, "voice")]
    fixture._layout()
    assert fixture.clips[0]["program_samples"] == [0, 14400]
    assert np.array_equal(fixture.samples[:14400], mono[4800:19200])
    assert not fixture.samples[14400:].any()


@pytest.mark.parametrize("corruption", ["speech", "control", "clock", "raw", "owner"])
def test_portable_crosscheck_detects_corruption(corruption):
    from streamrua.v05.ledger import BASE
    from tools.v05.review import check_sources

    record = json.loads((BASE / "docs/v05/trace/libero.json").read_text())
    if corruption == "speech":
        record["requests"][0]["prompt"] += record["speech"][-1]["asr"]
    elif corruption == "control":
        record["actions"][0]["line"] += " 1"
    elif corruption == "clock":
        record["timing"][1]["final_to_physics_ms"] -= 500
    elif corruption == "raw":
        record["requests"][-1]["parts"] = []
    else:
        record["samples"][-1][2] += 1
    with pytest.raises(ValueError):
        check_sources(record)
