"""Match the public player, playback clocks and actual CLI options."""

import json
from pathlib import Path

import pytest

from streamrua.bench.__main__ import arguments
from streamrua.bench.suite import expand
from tools.bench_voice_film import NS, Clock
from tools.showcase_audio import current_films

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@pytest.mark.parametrize("mode", ["guided", "host"])
def test_clock_preserves_speech_even_during_handover_and_keeps_each_state(mode):
    ns = 7_000_000_000_000
    voice = [
        {"start": ns + a * NS, "final": ns + b * NS}
        for a, b in ((0, 1100), (4040, 5490))
    ]
    times = [0, 3800, 4100, 4300, 4432, 5150, 5715, 6400, 7100]
    steps = [{"begin": ns + (t - 90) * NS, "end": ns + t * NS} for t in times]
    clock = Clock(voice, steps, [{"first_step": 1}, {"first_step": 4}], mode)
    for speech in voice:
        lo = speech["start"]
        for t in range(lo, speech["final"] + 1, 10 * NS):
            assert clock.at(t) - clock.at(lo) == (t - lo) // NS
    assert set(clock.ticks) <= set(clock.pts)
    assert all(0 < b - a <= 50 for a, b in zip(clock.pts, clock.pts[1:]))
    for i, t in enumerate(clock.ticks):
        assert clock.sample(t)[:2] == (steps[i]["end"], i)
    if mode == "host":
        assert clock.ticks == [t + 250 for t in times]
    else:
        assert clock.ticks[-1] < times[-1] + 250


def test_published_commands_and_suite_use_identical_options():
    suite = read(ROOT / "experiments/bench/actions-showcase.json")
    examples = read(DOCS / "bench/showcase/actions-evidence.json")["examples"]
    commands = expand(suite, arguments)
    assert len(commands) == len(examples) == 3
    assert {cmd[1] for cmd in commands} == set(examples)
    for cmd in commands:
        assert arguments(cmd) == arguments(examples[cmd[1]]["invocation"][2:])


def test_bilingual_chapters_match_film_ticks_and_voice_trials():
    films = current_films(DOCS)
    trials = read(DOCS / "bench/showcase/voice-runs.json")["standalone"]
    ledger = {row["recording"]: row for row in trials}
    src = (DOCS / "data/voice-index.js").read_text(encoding="utf8")
    player = json.loads(
        src.strip().removeprefix("window.StreamRUAFilms=").removesuffix(";")
    )
    assert len(films) == 2 * len(player) == 14
    played = set()
    for demo in player.values():
        base = demo["file"]
        en = base + "-en"
        zh = base + "-zh" if base.startswith("bench-") else base
        played.update((en, zh))
        film = films[en]
        assert film == films[zh]
        evidence = ledger[film["recording"]]
        assert evidence["id"] == demo["episode"]
        ticks = film["camera_pts_ms"]
        assert len(ticks) == film["steps"] + 1
        assert ticks == sorted(set(ticks)) and set(ticks) <= set(film["pts_ms"])
        assert demo["voices"] == [c["start_ms"] for c in film["audio"]]
        assert demo["revision"] == demo["voices"][-1]
        assert demo["at"] == ticks[film["takeover"]]
        assert demo["duration"] == film["duration_ms"]
        assert demo["host"] == (film["mode"] == "host")
        for key in ("edit", "takeover", "steps"):
            assert demo[key] == film[key]
        assert demo["action"] == evidence["timeline"][-1]["first_action"]
    assert played == set(films)
