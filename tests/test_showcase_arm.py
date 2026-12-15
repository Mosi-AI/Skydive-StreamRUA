"""Film overlays must follow the commands that reached the controller."""

from types import SimpleNamespace

import pytest

from streamrua.audit import FIRST
from streamrua.program import parse
from tools.showcase import ControlTrack, WINDOW, align


def handover(offset, version, seq, tool):
    return dict(
        event="handover",
        step=FIRST + offset - 1,
        version=version,
        seq=seq,
        intent=dict(tool=tool),
        at_ns=100_000_000 + offset * 50_000_000 - 1,
    )


def command(seq, index, version, text):
    return dict(
        event="arm_call",
        seq=seq,
        index=index,
        version=version,
        text=text,
        call=parse(text).data(),
        decoded_ns=95_000_000,
        at_ns=96_000_000,
    )


def motion(offset, version, line, phase="approach", grip=-1):
    ref = {key: line[key] for key in ("seq", "index", "call")} if line else None
    return dict(
        step=FIRST + offset,
        version=version,
        phase=phase,
        grip=grip,
        begin_ns=100_000_000 + offset * 50_000_000,
        arm=ref,
        waypoint=[0.15, 0.03, 0.237],
    )


def test_only_committed_calls_are_visible_even_if_a_whole_program_arrived():
    reach = command(8, 0, 1, "G 150 30 237")
    close = command(8, 1, 1, "C")
    other = command(9, 0, 2, "G 120 0 275")
    release = command(8, 2, 1, "O")
    events = [reach, close, release, other, handover(0, 1, 8, "pick_place")]
    rows = [None] * FIRST + [
        motion(0, 1, reach),
        motion(1, 1, reach),
        motion(2, 1, close, "grip", 1),
        motion(3, 1, release, "release", -1),
    ]
    track = ControlTrack("arm", rows, events)
    with pytest.raises(ValueError, match="first control step"):
        track.at(FIRST - 1)
    assert track.at(FIRST + 1)["text"] == reach["text"]
    assert [c["text"] for c in track.recent(FIRST + 2)] == [reach["text"], "C"]
    assert [c["text"] for c in track.records] == [reach["text"], "C", "O"]
    last = track.at(FIRST + 3)
    assert (last["step"], last["start_ms"], last["received_ms"]) == (FIRST + 3, 150, -4)


def test_resume_records_execution_version_and_original_program():
    line = command(8, 0, 1, "G 150 30 237")
    events = [
        line,
        handover(0, 1, 8, "pick_place"),
        handover(1, 2, None, "pause"),
        handover(2, 3, 19, "resume"),
    ]
    rows = [None] * FIRST + [
        motion(0, 1, line),
        motion(1, 2, None, "paused"),
        motion(2, 3, line),
    ]
    active, paused, resumed = ControlTrack("arm", rows, events).records
    assert paused["kind"] == "hold" and "seq" not in paused
    assert resumed["version"] == 3
    assert resumed["source_version"] == active["version"] == 1
    assert resumed["seq"] == active["seq"] == 8
    rows[FIRST + 1]["arm"] = rows[FIRST]["arm"]
    with pytest.raises(ValueError, match="paused"):
        ControlTrack("arm", rows, events)


@pytest.mark.parametrize(
    "problem", ["clock", "owner", "source", "waypoint", "stream", "gripper"]
)
def test_reject_misleading_overlay(problem):
    line = command(8, 0, 1, "C" if problem == "gripper" else "G 150 30 237")
    row = motion(0, 1, line)
    if problem == "clock":
        line["at_ns"] = row["begin_ns"] + 1
    elif problem == "owner":
        row["version"] = 2
    elif problem == "source":
        line["version"] = 2
    elif problem == "waypoint":
        row["waypoint"][0] += 0.001
    elif problem == "stream":
        row["arm"]["seq"] = 9
    with pytest.raises(ValueError):
        ControlTrack(
            "arm", [None] * FIRST + [row], [line, handover(0, 1, 8, "pick_place")]
        )


def test_legacy_tool_choice_never_turns_into_a_cartesian_call():
    events = [handover(0, 1, 8, "pick_place")]
    rows = [None] * FIRST + [motion(0, 1, None)]
    call = ControlTrack("tools", rows, events).at(FIRST)
    assert (call["kind"], call["text"]) == ("tool", "pick_place")
    with pytest.raises(ValueError, match="stream"):
        ControlTrack("arm", rows, events)
    events.append(command(8, 0, 1, "G 150 30 237"))
    with pytest.raises(ValueError, match="Tool recording"):
        ControlTrack("tools", rows, events)


def test_comparison_keeps_the_last_real_serial_frame_until_the_next_step():
    def clip(times):
        return SimpleNamespace(
            pts=[None] * FIRST + times,
            tiles=lambda: ((t, i, t) for i, t in enumerate(times, FIRST)),
        )

    serial = clip([-1500, -5, 520, 640])
    streaming = clip([-1501, -50, 20, 80, 530])
    samples = dict(align([serial, streaming]))
    assert list(samples) == [WINDOW[0], -50, -5, 20, 80, 520, 530, 640]
    assert samples[80] == ((FIRST + 1, -5), (FIRST + 3, 80))
    assert samples[520] == ((FIRST + 2, 520), (FIRST + 3, 80))
