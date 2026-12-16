"""Local presets use the real camera scheduler; independent replay scores later."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from streamrua.camera.__main__ import options
from tools.stream import arguments

ROOT = Path(__file__).resolve().parents[1]


def test_demo_matches_the_recording_inputs():
    trace = json.loads((ROOT / "docs/data/camera/relay/trace.json").read_bytes())
    cfg = trace["config"]
    q = options(arguments(["demo"]))
    turns = [(e["step"], e["text"]) for e in trace["events"] if e["event"] == "request"]
    assert [q.message] + [s for _, s in q.turn] == [s for _, s in turns]
    assert q.turn == turns[1:]
    assert q.port is None and not q.voice
    assert q.gpus == len(cfg["replicas"]) == 4
    assert q.vision == q.actor == "9b"
    assert q.engine == "stream"
    for key in (
        "clock",
        "strategy",
        "parallel_camera",
        "early_text",
        "preempt",
        "check",
        "review_every",
        "capture",
        "budget",
        "seed",
        "shuffle",
    ):
        assert getattr(q, key) == cfg[key]


@pytest.mark.parametrize("count", [1, 2, 4])
def test_live_starts_without_script_or_answer(count):
    q = options(arguments(["live", "--voice", "--port", "8765", "--gpus", str(count)]))
    assert q.port == 8765 and q.voice and q.gpus == count
    assert not q.message and not q.turn and not q.check
    assert q.preempt and q.early_text and q.parallel_camera
    assert q.clock == "wall" and q.review_every > 0
    assert q.vision == q.actor == "9b"


def test_defaults_are_local_and_fast_path_is_optional():
    q = options(arguments([]))
    assert q.port == 0 and not q.voice and q.strategy == "planned"
    fast = options(arguments(["demo", "--fast", "--engine", "history"]))
    assert fast.preempt and fast.strategy == "resolved" and fast.engine == "history"
    assert fast.turn == options(arguments(["demo"])).turn


@pytest.mark.parametrize(
    "argv",
    [
        ["demo", "--voice", "--port", "8765"],
        ["demo", "--port", "0"],
        ["--port", "65536"],
        ["--gpus", "0"],
        ["--engine", "remote"],
    ],
)
def test_bad_modes_do_not_start_workers(argv):
    with pytest.raises(SystemExit) as err:
        arguments(argv)
    assert err.value.code == 2


def test_mixed_demo_only_supplies_the_two_typed_requests():
    from streamrua.camera.mixed import CLIPS
    from tools.check_mixed import TEXT

    args = arguments(["demo", "--voice"])
    q = options(args)
    trace = json.loads((ROOT / "docs/data/camera/mixed/trace.json").read_bytes())
    fixed = [
        (e["step"], e["text"])
        for e in trace["events"]
        if e["event"] == "request" and e["source"] == "script"
    ]
    assert q.voice_demo and not q.voice and q.port is None
    assert q.clock == "wall" and q.message == TEXT[0]
    assert q.turn == fixed and q.check == trace["config"]["check"]
    assert [t for _, t in q.turn] == [TEXT[3]]
    assert all(s not in " ".join(args) for s in TEXT[1:3])
    assert len(CLIPS) == 2
    assert q.gpus == 4 and q.strategy == "planned"
    assert q.vision == q.actor == "9b"
    assert not options(arguments(["live", "--voice"])).voice_demo
    assert not options(arguments(["demo"])).voice_demo


def test_help_without_simulator_or_weights(tmp_path):
    r = subprocess.run(
        [str(ROOT / "run.sh"), "stream", "--help"],
        cwd=tmp_path,
        env=dict(os.environ, STREAMRUA_HOME=str(tmp_path), CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Fast-RUA-9B-SFT" in r.stdout
    assert not list(tmp_path.iterdir())
