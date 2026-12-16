"""Negative checks for fixture-only speech and version ownership."""

import pytest

from streamrua.camera.audit import load_public, streams
from tools.check_mixed import inputs, route


@pytest.fixture()
def recording():
    return load_public("mixed")


def test_unchanged_dialogue_reaches_four_workers(recording):
    jobs, commits = streams(recording, strict=True)
    peak = route(recording, jobs, commits)
    assert [r["worker"] for r in peak["workers"]] == [0, 1, 2, 3]
    assert peak["start"] < peak["end"]
    assert [r["version"] for r in commits.values()] == [1, 2, 4]


@pytest.mark.parametrize(
    "key,val", [("browser", True), ("voice", False), ("clock", "step")]
)
def test_private_or_nonstreaming_audio_is_never_exported(recording, key, val):
    recording["config"][key] = val
    with pytest.raises(ValueError):
        inputs(recording)


@pytest.mark.parametrize(
    "event,key,value",
    [
        ("request", "source", "web"),
        ("request", "text", "other"),
        ("request", "received_ns", -1),
        ("voice_fixture", "sha256", "0" * 64),
        ("voice_fixture", "step", 1),
        ("voice_start", "utterance", "0" * 32),
        ("voice_partial", "text", "other"),
        ("voice_end", "chunks", 1),
        ("voice_end", "audio_ms", 1),
        ("voice_final", "text", "other"),
        ("voice_final", "private_audio", "data"),
        ("voice_final", "version", 10),
    ],
)
def test_refuse_unknown_audio_or_unlinked_text(recording, event, key, value):
    row = next(e for e in recording["events"] if e["event"] == event)
    row[key] = value
    with pytest.raises(ValueError):
        inputs(recording)


def test_no_hidden_live_recordings(recording):
    recording["events"].insert(1, {"event": "voice_discard", "utterance": "private"})
    with pytest.raises(ValueError):
        inputs(recording)


def test_require_both_audio_boundaries(recording):
    rows = recording["events"]
    rows.pop(next(i for i, e in enumerate(rows) if e["event"] == "voice_end"))
    with pytest.raises(ValueError):
        inputs(recording)
