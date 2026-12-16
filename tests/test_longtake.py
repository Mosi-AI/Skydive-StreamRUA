"""Caption and timing checks on portable recordings. No model, codec or GPU run."""

import json

import pytest

from streamrua.audit import FIRST, timeline
from streamrua.scenarios import LONG_TAKES, stimuli
from tools.longtake import FIXTURE_TEXT, TITLES, Take, captions, transcript
from tools.showcase import ControlTrack
from tools.traces import TRACE_DIR, load


@pytest.mark.parametrize("case", LONG_TAKES)
def test_every_script_line_has_a_translation(case):
    assert TITLES[case][1] == LONG_TAKES[case]["name"]
    script = stimuli(case)[0]
    commands = []
    for i, item in enumerate(script, 1):
        if "text" in item:
            source, line = "script", item["text"]
        elif "control" in item:
            source, line = "control", "Pause"
        else:
            source, line = "asr", FIXTURE_TEXT
        commands.append(dict(source=source, text=line, version=i))
    transcript(commands, script)
    commands[0]["source"] = "web"
    with pytest.raises(ValueError, match="source"):
        transcript(commands, script)
    commands[0].update(source="script", text="Pause")
    with pytest.raises(ValueError, match="Edited"):
        transcript(commands, script)


def portable_take(case):
    recording = load(case, TRACE_DIR)
    take = Take.__new__(Take)
    take.name = recording["run"]
    take.rows = recording["steps"]
    take.events = recording["events"]
    take.policy = recording["metadata"].get("policy", "tools")
    take.controls = ControlTrack(take.policy, take.rows, take.events)
    take.start = take.rows[FIRST]["begin_ns"]
    take.duration = round((take.rows[-1]["end_ns"] - take.start) / 1e6)
    take.text = [e for e in take.events if e["event"].startswith("voice_")]
    take.voice = next(
        (e["at_ns"] for e in take.text if e["event"] == "voice_start"), None
    )
    take.summary = dict(
        mode=recording["metadata"]["mode"],
        changes=timeline(take.rows, take.events),
        releases=[
            e["step"]
            for e in take.events
            if e["event"] == "phase" and e["phase"] == "release"
        ],
        case_pass=True,
        final_libero_success=take.rows[-1]["libero_success"],
    )
    take.prepare(case)
    return take


# Exercise additional recordings automatically when their hashes enter the bundle.
RELEASED = json.loads((TRACE_DIR / "manifest.json").read_text())


@pytest.mark.parametrize(
    "case", ["D05", "D07"] + [c for c in LONG_TAKES if c in RELEASED]
)
def test_manifest_follows_the_recorded_clock(case):
    take = portable_take(case)
    info = take.manifest(take.duration)
    assert info["policy"] == take.policy
    for item in info["commands"]:
        row = take.rows[item["step"]]
        assert item["version"] == row["version"]
        if item["kind"] == "arm":
            assert take.policy == "arm"
            assert item["decoded_ms"] <= item["received_ms"] <= item["start_ms"]
        elif take.policy == "arm":
            assert item["kind"] == "hold"
    assert info["replicas"] == {"stream-1": 1, "stream-4": 4}[info["mode"]]
    assert info["pts_ms"][0] == 0
    assert len(info["pts_ms"]) == len(take.rows) - FIRST
    assert info["max_clock_rounding_ms"] <= 0.5
    assert info["reviews"] == sum(e["event"] == "review" for e in take.events)
    for field in ("chapters", "cues", "subtitles"):
        cues = info[field]
        assert cues[0]["start_ms"] == 0
        assert cues[-1]["end_ms"] == take.duration
        assert all(c["start_ms"] < c["end_ms"] for c in cues)
        assert all(a["end_ms"] == b["start_ms"] for a, b in zip(cues, cues[1:]))
    for chapter in info["chapters"]:
        if chapter["commit_step"] is None:
            assert case == "story" and chapter["version"] == 3
        else:
            assert take.rows[chapter["commit_step"]]["version"] == chapter["version"]
    zh = captions(info["subtitles"], "zh")
    en = captions(info["subtitles"], "en")
    if take.voice is not None:
        assert "【合成普通话】" in zh and "放进篮子" in zh
        assert "[Synthetic Mandarin]" in en and "milk in the basket" in en
        start = next(
            c["start_ms"] for c in info["subtitles"] if "[Synthetic" in c["en"]
        )
        assert start == round((take.voice - take.start) / 1e6)
        assert (
            start
            < round((take.final - take.start) / 1e6)
            <= next(c["start_ms"] for c in info["chapters"] if c["source"] == "asr")
        )
    else:
        assert info["subtitles"] == info["cues"]
    if case == "story":
        assert "v2" in en and "v3" in en and "v4" in en
        assert "v7" in en and "v8" in en
    if case == "boomerang":
        assert "from 2 to 1" in en
    if case == "inspection":
        assert "篮子留空" in zh
