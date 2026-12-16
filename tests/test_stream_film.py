"""Verify both presentation clocks, the speech windows and handover boundaries."""

import subprocess
import sys
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pytest

from streamrua.camera.audit import load_public
from tools.stream_audio import samples, track
from tools.stream_clock import verify


@pytest.fixture(scope="module")
def run():
    return load_public("mixed")


@pytest.mark.parametrize("real", [False, True])
def test_mixed_movie_preserves_frames_and_ownership(run, real):
    timeline = verify(run, real)
    frames = timeline["frames"]
    by_time = {f["at"]: f for f in frames}
    cues = {e["key"]: by_time[e["at"]] for e in timeline["cues"]}
    assert {f["step"] for f in frames} == {s["step"] for s in run["steps"]}
    if real:
        assert [by_time[t]["step"] for t in run["times"]] == [
            s["step"] for s in run["steps"]
        ]
    steps = [s["begin_ns"] for s in run["steps"]]
    requests = [r["received_ns"] for r in run["events"] if r["event"] == "request"]
    for f in frames:
        row = run["steps"][bisect_right(steps, f["ns"]) - 1]
        assert (row["step"], row["version"]) == (f["step"], f["arm"])
        assert f["version"] == bisect_right(requests, f["ns"])
        assert f["arm"] != 3
    assert [q["seq"] for q in cues["peak"]["lanes"]] == [12, 13, 14, 15]
    assert [q["running"] for q in cues["peak"]["lanes"]] == [
        "vision",
        "vision",
        "vision",
        "resolve",
    ]
    assert (cues["line"]["step"], cues["line"]["arm"]) == (429, 2)
    assert (cues["commit"]["step"], cues["commit"]["arm"]) == (430, 4)
    assert timeline["duration"] == frames[-1]["at"] + 50


@pytest.mark.parametrize("real", [False, True])
def test_no_dubbing_or_time_stretch(run, real):
    timeline = verify(run, real)
    audio = track(timeline)
    windows = [e for e in run["events"] if e["event"] == "voice_start"]
    assert len(windows) == 2
    for (ix, pcm), event in zip(samples(timeline), windows, strict=True):
        assert np.array_equal(audio[ix : ix + len(pcm)], pcm)
        audio[ix : ix + len(pcm)] = 0
        reference = next(f for f in timeline["frames"] if f["at"] == ix // 16)
        assert abs(reference["ns"] - event["ts"]) < 1_000_000
        # Every picture showing a partial transcript must still correspond
        # to the original sample clock, even in the slowed edition.
        for f in timeline["frames"]:
            played = f["at"] - ix / 16
            if 0 <= played <= len(pcm) / 16:
                assert abs(played - (f["ns"] - event["ts"]) / 1e6) <= 1.0
    assert not np.any(audio)


def test_method_diagram_is_synchronized():
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-B", "tools/draw_method.py", "--check"], cwd=root, check=True
    )
