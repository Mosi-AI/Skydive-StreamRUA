"""Keep the public interruption claims traceable without a GPU or model."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest

from streamrua.actions.base import Move
from streamrua.actions.rua import parse_call
from streamrua.bench.__main__ import arguments

DOCS = Path(__file__).resolve().parents[1] / "docs"
SHOW = DOCS / "bench/showcase"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def ledger():
    return read(SHOW / "actions-controls.json")


@pytest.mark.parametrize("scene", ["libero", "robotwin", "robodojo"])
def test_executed_lines_cover_the_published_timeline(scene):
    recording = read(SHOW / "actions-evidence.json")["examples"][scene]
    options = arguments(recording["invocation"][2:])
    assert options.policy == "actions" and options.scene == scene and options.voice
    assert options.model == recording["model"]
    assert options.case == "switch" and recording["score"]["passed"]
    if scene == "robodojo":
        assert options.backend == "isaac"
    metadata = read(DOCS / "data/bench-timing.json")[scene]
    assert recording["camera_sha256"] == metadata["source_camera_sha256"]
    edit = recording["timeline"][1]
    assert metadata["edit"] == edit["requested_step"]
    assert metadata["takeover"] == edit["first_step"]
    assert edit["interrupted_motion"] is True
    assert all(t["approach_matches"] for t in recording["timeline"])
    assert (
        0
        < edit["first_delta_ms"]
        <= edit["first_line_ms"]
        <= edit["control_ms"]
        <= edit["turn_ms"]
    )
    (archived,) = [
        row
        for row in read(SHOW / "voice-runs.json")["standalone"]
        if row.get("archive_sha256") == recording["archive_hash_list_sha256"]
    ]
    assert archived["accepted"] and archived["verified"]
    assert archived["fresh_replay"]["states"] == recording["steps"] + 1
    inputs = {obs["query"]: obs for obs in recording["observations"]}
    if scene == "libero":
        image = DOCS / "media/bench-libero-input.png"
        assert sha256(image.read_bytes()).hexdigest() == inputs[1]["image_sha256"]
    previous = 0
    for item in recording["executed"]:
        first, last = item["steps_inclusive"]
        assert previous + 1 == first <= last
        previous = last
        capture = inputs[item["query"]]
        row = capture["parsed"][item["line_index"]]
        assert row["index"] == item["line_index"]
        assert row["line"] == item["text"]
        assert row["line"] in capture["raw_received_text"].splitlines()
        assert row["received_ms"] <= item["start_ms"] < item["end_ms"]
        assert item["instruction"] == capture["version"]
        assert item["instruction"] == (1 if first < metadata["takeover"] else 2)
        if options.action_format == "rua":
            parsed = parse_call(row["line"])
        else:
            # Check syntax without making a claim about IK from a public excerpt.
            parsed = Move.parse(row["line"], [(-1000, 1000)] * 3)
        assert asdict(parsed) == row["move"]
        assert item["first_actuator_command"]
    assert previous == recording["steps"] == metadata["steps"]
    assert len(recording["executed"]) == archived["moves"]
    assert (
        sum(m["began_while_streaming"] for m in recording["executed"])
        == archived["moves_streamed"]
    )


def test_trials_keep_retries_and_failures_separate():
    log = ledger()
    suites = {s["suite"]: s for s in log["suites"]}
    trials = list(log["standalone"])
    for suite in suites.values():
        assert suite["planned"] == len(suite["attempts"])
        assert suite["passed"] == sum(row["accepted"] for row in suite["attempts"])
        trials.extend(suite["attempts"])
    assert len({r["id"] for r in trials}) == len(trials) == 63
    assert sum(r["verified"] for r in trials) == 50
    assert sum(r["accepted"] for r in trials) == 39
    for row in trials:
        if row["verified"]:
            assert row["fresh_replay"]["states"] == row["steps"] + 1
        if row["accepted"]:
            assert (
                row["verified"]
                and row["physical_pass"]
                and row["inference_overlap_and_stream"]
            )
            assert all(
                t["approach_matches"] for t in row["timeline"] if t.get("first_step")
            )
        else:
            assert row["reason"]
    assert not next(row for row in trials if row["id"] == "3_l3rroi")["accepted"]
    assert suites["vision-robotwin"]["passed"] == 0
    models = read(SHOW / "actions-models.json")
    for measured in models["resident"]:
        suite = suites[measured["suite"]]
        assert measured["passes"] == suite["passed"]
        assert measured["count"] == suite["planned"]
        if measured["model"] == "9b":
            assert all(r["visual_revision"] == 2 for r in suite["attempts"])
        assert measured["takeovers_while_moving"] == sum(
            t.get("interrupted_motion") is True
            for row in suite["attempts"]
            for t in row["timeline"]
        )
    original = read(SHOW / "actions-text-evidence.json")["examples"]["libero"][
        "observations"
    ][0]
    probes = models["cpu_first_turn"]
    assert len(probes) == 9
    assert {r["model"] for r in probes if r["program_allowed"]} == {
        "27b-rl",
        "27b-real",
        "27b-sft",
        "35b",
    }
    for row in probes:
        assert row["image_sha256"] == original["image_sha256"]
        assert row["prompt_sha256"] == sha256(original["prompt"].encode()).hexdigest()
        if row["program_allowed"]:
            assert parse_call(row["reply"].splitlines()[0]).grip == 1
