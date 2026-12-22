"""Release protocol and evidence isolation. No simulator or model needed here."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace as NS

import pytest

from streamrua.v05.audit import verify_files
from streamrua.v05.ledger import attempt
from streamrua.v05.release.cases import CASES
from streamrua.v05.release.run import Trial
from streamrua.v05.release.score import (
    _audit_control,
    _supervision,
    admission,
    core_digest,
    score,
)


def settings(case):
    return {"study_case": case, "inputs": asdict(CASES[case]), "protocol": 1}


def test_effort_is_an_experiment_parameter_before_admission(tmp_path, monkeypatch):
    import sys

    from streamrua.v05.release import __main__, run

    with pytest.raises(ValueError):
        run.record(tmp_path, "l2", planner_effort="invalid")
    assert not list(tmp_path.iterdir())
    observed = []
    monkeypatch.setenv("V05_REGISTRY", str(tmp_path))
    monkeypatch.setattr(run, "record", lambda *a, **k: observed.append(k))
    for args in ([], ["--planner-effort", "medium"]):
        monkeypatch.setattr(sys, "argv", ["release", "run", "t1", *args])
        __main__.main()
    assert [k["planner_effort"] for k in observed] == ["low", "medium"]
    assert all(k["fast"] for k in observed)


def test_semantic_tallies_distinguish_abstention_and_shadow():
    events = []
    for i, (verdict, drop, active) in enumerate(
        [
            ("UNKNOWN", "", True),
            ("DEVIATION", "owner_changed", True),
            ("CONFLICT", "", False),
            ("CONSISTENT", "", True),
        ]
    ):
        key = {"provider": "jev", "window_id": i}
        events.append(dict(key, event="semantic_request"))
        events.append(
            dict(
                key,
                event="semantic_observation",
                verdict=verdict,
                drop=drop,
                enabled=active,
            )
        )
    valid, counts = _supervision(events)
    assert valid and counts["semantic_responses"] == {"jev": 4}
    assert counts["semantic_accepted"] == {"jev": 2}
    assert counts["semantic_abstentions"] == {"jev": 1}
    assert counts["semantic_verdicts"] == {"CONFLICT": 1, "CONSISTENT": 1}
    assert counts["semantic_enabled"] == {"jev": 1}
    assert counts["semantic_drops"] == {"owner_changed": 1}


def test_study_admission_is_serial_immutable_and_distinct_from_historical_caps(
    tmp_path,
):
    with pytest.raises(ValueError), attempt(tmp_path, "dojo", settings("t2")):
        pytest.fail()
    with (
        pytest.raises(ValueError),
        attempt(tmp_path, "twin", {**settings("t2"), "showcase": True}),
    ):
        pytest.fail()
    with pytest.raises(TimeoutError), attempt(tmp_path, "twin", settings("t2")) as a:
        with (
            pytest.raises(BlockingIOError),
            attempt(tmp_path, "libero", settings("l1")),
        ):
            pytest.fail()
        raise TimeoutError("no device")
    assert not score("t2", a)["success"]
    with attempt(tmp_path, "twin", settings("t2")) as b:
        assert a.name == "attempt-001" and b.name == "attempt-002"
        (b / "note").write_text("original")
    assert not (tmp_path / "showcase").exists()
    assert admission("t2", b)[0]["cap"] is None
    with pytest.raises(ValueError, match="another study"):
        admission("d2", b)
    (b / "note").write_text("unregistered alteration")
    with pytest.raises(ValueError, match="Changed evidence"):
        verify_files(b)


def test_linked_study_subdirectory_cannot_redirect_registration(tmp_path):
    outer = tmp_path / "other"
    outer.mkdir()
    (tmp_path / "release").symlink_to(outer)
    with (
        pytest.raises(ValueError, match="Linked"),
        attempt(tmp_path, "libero", settings("l1")),
    ):
        pytest.fail()
    assert not list(outer.iterdir())


def test_local_release_archive_contains_the_exact_declared_inputs(tmp_path):
    import hashlib
    import json
    import zipfile

    from streamrua.bench.recorder import save
    from tools.v05.release_manifest import inventory

    with pytest.raises(RuntimeError), attempt(tmp_path, "twin", settings("t1")) as root:
        raise RuntimeError("failed before initializing the renderer")
    with zipfile.ZipFile(root / "sources.zip") as archive:
        sources = json.loads((root / "ticket.json").read_text())["sources"]
        assert set(archive.namelist()) == set(sources)
        for name, digest in sources.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
    reports = tmp_path / "reports"
    reports.mkdir()
    report = score("t1", root)
    save(reports / "t1-001.json", report)
    out = tmp_path / "public"
    inventory(tmp_path / "release", reports, out)
    (entry,) = json.loads((out / "attempts.json").read_text())["attempts"]
    assert not entry["success"] and entry["failure"] == "RuntimeError"
    assert (root / "receipts.json").read_bytes() == (
        out / "t1-001.receipts.json"
    ).read_bytes()
    assert (
        json.loads((out / "evaluator.json").read_text())["sha256"]
        == report["evaluator_sha256"]
    )
    (reports / "t1-001.json").write_text(json.dumps(dict(report, success=True)))
    with pytest.raises(ValueError, match="verdict"):
        inventory(tmp_path / "release", reports, tmp_path / "wrong-verdict")
    (reports / "t1-001.json").write_text(
        json.dumps(dict(report, evaluator_sha256="stale"))
    )
    with pytest.raises(ValueError, match="Re-score"):
        inventory(tmp_path / "release", reports, tmp_path / "other-audit")
    (reports / "t1-001.json").write_text(json.dumps(dict(report, receipt="other")))
    with pytest.raises(ValueError, match="different attempt"):
        inventory(tmp_path / "release", reports, tmp_path / "mismatch")


def test_study_declares_only_roles_independent_of_the_six_cases():
    assert {s.platform for s in CASES.values()} == {"libero", "twin", "dojo"}
    assert all(s.turns[0].event == "ready" for s in CASES.values())
    assert not set(Trial.__dict__) & {
        "_request",
        "_start",
        "_admitted",
        "_arbitrate",
        "_consume",
        "_prompt",
        "inputs",
        "_settled",
        "_more_speech",
        "_blocked",
        "_transition",
        "loop",
    }
    code = {
        "streamrua/v05/runtime/controller.py": "a",
        "streamrua/v05/release/run.py": "b",
    }
    assert core_digest(code) == core_digest(
        {**code, "streamrua/v05/libero/kitchen.py": "c"}
    )
    assert core_digest(code) != core_digest(
        {**code, "streamrua/v05/runtime/dialogue.py": "c"}
    )


def test_barge_in_uses_measured_pcm_for_the_current_turn_only():
    cue = CASES["t2"].turns[-1]
    s = NS(turn_id=2, speaker=NS(voicing=None))
    assert not Trial._trigger(s, cue, 1_000_000_000)
    s.speaker.voicing = (1, 8, 1)
    assert not Trial._trigger(s, cue, 1_000_000_000)
    s.speaker.voicing = (2, 9, 10)
    assert not Trial._trigger(s, cue, 350_000_009)
    assert Trial._trigger(s, cue, 350_000_010)


def test_control_audit_never_attributes_unissued_motion_to_the_planner(tmp_path):
    def point(x):
        return {"physical": {"tcp_mm": [0, x, 0], "gap_mm": 30}}

    line = {"seq": 1, "index": 0, "line": "B", "version": 1, "received": 9}
    events = [
        {"event": "final", "step": 0, "version": 1, "intent": "task"},
        {"event": "decision", "seq": 1, "mode": "REPLACE"},
        {**line, "event": "parsed", "ns": 9},
        {**line, "event": "line", "line": "A", "ns": 10},
        {
            "event": "start",
            "seq": 1,
            "index": 0,
            "line": "B",
            "version": 1,
            "step": 0,
            "ns": 11,
        },
        {
            "event": "execution_outcome",
            "seq": 1,
            "index": 0,
            "step": 1,
            "owner": 1,
            "ns": 14,
            "status": "ended",
            **point(2),
        },
        {"event": "worker", "seq": 1, "kind": "finish", "received": 14},
    ]
    states = [
        {
            "step": 0,
            "state": point(0),
            "begin": 1,
            "end": 1,
            "hold": True,
            "version": 0,
            "done": True,
            "seq": None,
            "index": None,
            "line": None,
            "owner": 0,
        },
        {
            "step": 1,
            "state": point(2),
            "begin": 12,
            "end": 13,
            "hold": False,
            "done": True,
            "version": 1,
            "line": "B",
            "seq": 1,
            "index": 0,
            "owner": 1,
        },
    ]
    assert not _audit_control(tmp_path, events, states)[0]["issued_by_planner"]
    events[3]["line"] = "B"
    checks, motion, _ = _audit_control(tmp_path, events, states)
    assert all(checks.values()) and motion["streamed_requests"] == [1]
    events[-1]["received"] = 13
    assert _audit_control(tmp_path, events, states)[1]["streamed_requests"] == []
    for invalid in (
        {"seq": 99},
        {"owner": 2},
        {"index": 2},
        {"step": 0},
        {"status": "interrupted"},
        {"ns": 11},
        point(0),
    ):
        forged = [*events[:-2], {**events[-2], **invalid}, events[-1]]
        assert not _audit_control(tmp_path, forged, states)[0]["issued_by_planner"]
    for remove in (2, 5):
        shortened = events[:remove] + events[remove + 1 :]
        assert not _audit_control(tmp_path, shortened, states)[0]["issued_by_planner"]
    events.append({"event": "result_confirmed", "seq": 1, "authority": "luna"})
    assert not _audit_control(tmp_path, events, states)[0]["astra_only"]


@pytest.mark.parametrize(
    "failure", ["one", "repeated", "duplicate_frame", "wrong_owner", "none"]
)
def test_single_source_concerns_never_count_as_authorized_intervention(failure):
    key = {"epoch": 3}
    owner = {"key": key, "version": 1, "kind": "shift"}
    reading = {"value": 1.0, "filtered": 1.0}
    events = [
        {
            **owner,
            "event": "risk",
            "mode": "active",
            "restart": True,
            "sources": {"path": 1.0},
            "reading": {**reading, "streak": 1, "step": 3, "ns": 11, "level": "watch"},
        },
        {
            **owner,
            "event": "risk",
            "mode": "active",
            "restart": False,
            "sources": {"depth": 1.0},
            "reading": {
                **reading,
                "streak": 2,
                "step": 4,
                "ns": 14,
                "level": "protect",
            },
        },
        {
            **owner,
            "event": "anomaly_arbitration",
            "step": 4,
            "ns": 15,
            "scope": "controller",
            "choice": "HOLD",
            "streak": 2,
            "sources": ["depth", "path"],
        },
        {
            **owner,
            "event": "intervention",
            "mode": "active",
            "level": "protect",
            "step": 4,
            "ns": 16,
        },
        {**owner, "event": "incident", "step": 4, "ns": 17, "incident_id": 1},
    ]
    if failure == "one":
        events.pop(0)
    if failure == "repeated":
        events[1]["sources"] = events[0]["sources"]
    if failure == "duplicate_frame":
        events[1]["reading"]["step"] = 3
    if failure == "wrong_owner":
        events[1]["key"] = {"epoch": 4}
    assert _supervision(events)[0] == (failure == "none")


def test_real_clock_grid_does_not_anticipate_motion_or_invent_a_trailing_pose():
    from streamrua.v05.release.media import timing

    times = [1, 8, 33_333_344, 66_666_676]
    events = [
        {"event": "speech", "start_ns": 10},
        {"event": "playback", "intervals": [[66_000_010, 99_000_010, 528]]},
    ]
    take = timing(events, times)
    assert take.samples == [1, 1, 3, 3]
    assert take.last_physics_ns == times[-1] and take.end_ns == 99_000_010
    with pytest.raises(ValueError, match="Invalid solver"):
        timing(events, [1, 1])


def test_film_shows_measured_skips_and_demands_exact_event_provenance():
    import numpy as np

    from tools.v05.edition import SPF
    from tools.v05.film import _timeline

    log = [
        {"event": "incident", "ns": 10**9},
        {"event": "other", "ns": 2 * 10**9},
        {"event": "incident", "ns": 60 * 10**9},
    ]
    roll = NS(
        frames=5000,
        camera=lambda view: None,
        cues=[],
        data={"origin_ns": 0},
        events=log,
    )
    silence = np.broadcast_to(np.float32(0), 5000 * SPF)
    roll.audio = dict.fromkeys(("user", "robot", "environment"), silence)
    first = {"take": "x", "at": 0, "n": 60, "cuts": [[0, "wide"]]}
    label = {"in": 1, "out": 50, "event": "incident", "row": 1}
    second = dict(first, at=103, n=2640, notes=[label])
    plan = {"reels": [first, second]}
    ranges, *_ = _timeline(plan, {"x": roll})
    assert ranges[1][1]["skip"] == 43 and "skip" not in second
    for row in (None, True, 0, 2, 3, 4):
        label["row"] = row
        with pytest.raises(ValueError, match="annotation|Annotation"):
            _timeline(plan, {"x": roll})
    second["at"] = 59
    with pytest.raises(ValueError, match="reverse"):
        _timeline(plan, {"x": roll})
