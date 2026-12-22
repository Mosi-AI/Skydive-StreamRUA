"""Counterexamples to authority based solely on a matching event label."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import pytest
from PIL import Image

from streamrua.v05 import provenance
from streamrua.v05.ledger import attempt
from streamrua.v05.provenance import rgb_hash
from streamrua.v05.release import score as audit
from streamrua.v05.release.cases import CASES
from streamrua.v05.runtime import jev
from streamrua.v05.runtime.physical import Physical


def packet(event, step, ns, **fields):
    return dict(event=event, step=step, ns=ns, version=1, **fields)


@pytest.mark.parametrize(
    "change", ("none", "revoked", "stale", "fragment", "false_time", "wrong_version")
)
def test_cancel_closes_a_stream_without_revoking_a_committed_prefix(
    tmp_path, monkeypatch, change
):
    @dataclass
    class Move:
        x: int

    def query(*_):
        return {
            "created_ns": 1,
            "captured_ns": 1,
            "version": 1,
            "previous": None,
            "wire_image": True,
        }, "REPLACE\n4\nEND"

    monkeypatch.setattr(provenance, "check_input", query)
    command = {"seq": 1, "index": 0, "line": "4"}
    events = [
        packet("dispatch", 0, 2, seq=1),
        packet("worker", 0, 3, seq=1, kind="begin", received=3, stale=False),
        packet(
            "worker",
            0,
            5,
            seq=1,
            kind="delta",
            received=4,
            text="REPLACE\n4",
            stale=False,
        ),
        packet("decision", 0, 6, seq=1, received=4, mode="REPLACE"),
        packet("worker", 0, 7, seq=1, kind="delta", received=7, text="\n", stale=False),
        packet("line", 0, 8, **command, received=7, move={"x": 4}),
        packet("cancel", 0, 9, seq=1),
        packet("start", 0, 10, **command, pose={"x": 4}, absolute="4"),
        packet(
            "worker", 1, 15, seq=1, kind="delta", received=13, text="END", stale=True
        ),
        packet(
            "worker",
            1,
            16,
            seq=1,
            kind="finish",
            received=14,
            stale=True,
            cancelled=True,
        ),
    ]
    states = [
        {"step": 0, "begin": 0, "end": 0, "hold": True},
        {"step": 1, "begin": 11, "end": 12, "hold": False, "owner": 1, **command},
    ]
    if change == "revoked":
        events.insert(5, {**events.pop(6), "ns": 7})
    if change == "stale":
        events[4]["stale"] = True
    if change == "fragment":
        events[5]["received"] = 4
    if change == "false_time":
        events[3]["received"] = 1
    if change == "wrong_version":
        events[2]["version"] = 2

    def audit_stream():
        return provenance.trace(tmp_path, events, states, [], lambda x: Move(int(x)))

    if change == "none":
        assert audit_stream()["executed"] == 1
    else:
        with pytest.raises(ValueError):
            audit_stream()


@pytest.mark.parametrize(
    "change",
    (
        "none",
        "seq",
        "index",
        "version",
        "hold",
        "no_admission",
        "no_tick",
        "no_end",
        "replay",
    ),
)
def test_confirmed_repair_requires_a_bound_control_sample_and_resolution(change):
    incident = {"incident_id": 1, "kind": "lost"}
    events = [
        packet("grip_interlock", 0, 1, kind="lost", physical={"contact": "lost"}),
        packet("incident", 0, 2, **incident),
        packet("recapture", 0, 3, **incident, after=0),
        packet("recovery_request", 2, 24, **incident, after=0, seq=2, attempt=1),
        packet("correction_accepted", 3, 33, **incident, seq=2),
        packet("start", 3, 34, seq=2, index=0),
        packet("correction_tick", 4, 43, **incident, seq=2, index=0),
        packet("result_confirmed", 8, 84, seq=3),
        packet("incident_end", 8, 85, **incident, status="verified", attempts=1, seq=2),
        packet("settled", 8, 86),
    ]
    states = list(controls())
    states[4].update(version=1, owner=1, seq=2, index=0, hold=False)
    if change in ("seq", "index", "version"):
        events[6][change] = 99
    if change == "hold":
        states[4]["hold"] = True
    if change == "no_admission":
        events.pop(4)
    if change == "no_tick":
        events.pop(6)
    if change == "no_end":
        events.pop(8)
    if change == "replay":
        events.insert(7, events[6].copy())
    valid, review = audit._supervision(events, states=states)
    assert valid is (change == "none")
    assert review["incidents"][0]["confirmed_after_correction"] is valid


def test_silence_and_shared_boundary_are_not_a_speech_overlap():
    robot = [(0, 10), (10, 20), (50, 60)]
    assert audit._overlap_ns(robot, [(20, 30), (40, 50)]) == 0
    assert audit._overlap_ns(robot, [(8, 18), (18, 28), (52, 57)]) == 17
    assert not audit._overlap_ns([], robot)


def test_overlapping_cancelled_audio_requires_a_matching_first_stop_signal():
    ms = 1_000_000
    event = packet(
        "playback",
        1,
        132 * ms,
        intervals=[[0, 130 * ms, 1920]],
        cancelled=True,
        error=None,
        stop_signal_ns=111 * ms,
    )
    robot = [(0, 10 * ms), (90 * ms, 100 * ms)]
    incoming = [(94 * ms, 104 * ms)]
    audio = {"onset_ns": 110 * ms}
    legacy = audit._interruption(event, robot, audio, incoming)
    assert legacy["voice_overlap_ms"] == 6 and legacy["consumed_until_ns"] == 120 * ms
    assert legacy["interrupted_output_ms"] is None
    audio["stop_signal_ns"] = 111 * ms
    result = audit._interruption(event, robot, audio, incoming)
    assert result["interrupted_output_ms"] == 26 and result["after_detection_ms"] == 10
    for override in (
        {"error": "failed"},
        {"cancelled": False},
        {"stop_signal_ns": 105 * ms},
    ):
        assert (
            audit._interruption({**event, **override}, robot, audio, incoming)[
                "interrupted_output_ms"
            ]
            is None
        )
    silent = audit._interruption(event, [], audio, incoming)
    assert silent["voice_overlap_ms"] == 0 and silent["input_stop_signal_ns"] is None


def controls():
    for step in range(9):
        hand = Physical(step, [1, 2, 3], 5, 20, "carrying", None, None)
        yield {
            "step": step,
            "begin": step * 10,
            "end": step * 10 + 2,
            "hold": True,
            "done": True,
            "version": 0,
            "owner": 0,
            "seq": None,
            "index": None,
            "line": None,
            "state": {"physical": asdict(hand)},
        }


def confirmation(tmp_path):
    states = list(controls())
    key = {
        "episode": "test",
        "version": 1,
        "epoch": 3,
        "phase": "hold",
        "owner": 0,
        "seq": 0,
        "index": -1,
    }
    hand = states[5]["state"]["physical"]
    exposures = [1, 3]
    context = {
        "request": "confirm",
        "version": 1,
        "target": "x",
        "physical": hand,
        "exposures": exposures,
        "recent_observations": [
            {
                "step": i,
                "encoder_step": i + 1,
                "sensors": str(i),
                "encoders": str(i + 1),
                "gap_mm": 5,
                "tcp_z_mm": 3,
            }
            for i in exposures
        ],
    }
    folder = tmp_path / "queries/0001"
    folder.mkdir(parents=True)
    view = {"seq": 1, "kind": "confirm", "image_step": 3, "captured_ns": 31}
    query = dict(
        **view,
        step=5,
        version=1,
        created_ns=53,
        sensors="3",
        prompt=json.dumps(context),
    )
    (folder / "input.json").write_text(json.dumps(query))
    (folder / "raw.txt").write_text("KEEP")
    events = [
        packet("dispatch", 5, 54, **view, sent_ns=53),
        packet(
            "astra_final_request",
            5,
            55,
            seq=1,
            after=0,
            exposures=exposures,
            key=key,
            target="x",
            physical=hand,
        ),
        packet("worker", 6, 63, seq=1, kind="begin", received=56, stale=False),
        packet(
            "worker", 7, 73, seq=1, kind="delta", received=66, stale=False, text="KEEP"
        ),
        packet(
            "worker",
            7,
            74,
            seq=1,
            kind="finish",
            received=69,
            stale=False,
            status="completed",
            cancelled=False,
            deltas=1,
        ),
        packet("decision", 7, 75, seq=1, mode="KEEP", received=69),
        packet(
            "result_confirmed",
            8,
            83,
            seq=1,
            key=key,
            target="x",
            authority="astra",
            physical=states[8]["state"]["physical"],
        ),
    ]
    return events, states


@pytest.mark.parametrize(
    "change",
    [
        "fault",
        "cancelled",
        "revoked",
        "unresolved",
        "invented_owner",
        "hold_drift",
        "hold_drive",
        "pending",
        "stale",
        "failed",
        "prefix",
        "reordered",
        "replayed",
        "other_frame",
        "no_pair",
        "encoder",
        "lost",
        "after_decision",
        "none",
    ],
)
def test_keep_needs_a_completed_response_to_the_same_fresh_pair(tmp_path, change):
    events, states = confirmation(tmp_path)
    finish = events[4]
    if change == "fault":
        finish["kind"] = "fault"
    if change in ("revoked", "unresolved"):
        event = "cancel" if change == "revoked" else "unresolved"
        events.insert(-1, packet(event, 7, 76, seq=1))
    if change == "invented_owner":
        for item in (events[1], events[-1]):
            item["key"].update(owner=2, seq=3, index=4)
    if change == "hold_drift":
        states[-1].update(owner=2, seq=3, index=4, version=2)
    if change == "hold_drive":
        states[-1]["done"] = False
    if change == "pending":
        line = {"seq": 0, "index": 0, "line": "A", "received": 1}
        events[:0] = [
            packet("decision", 0, 1, seq=0, mode="APPEND"),
            packet("parsed", 0, 2, **line),
            packet("line", 0, 3, **line),
        ]
        events.append(packet("discard", 8, 84, **line))
    if change in ("cancelled", "stale"):
        finish[change] = True
    if change == "failed":
        finish["status"] = "failed"
    if change == "prefix":
        events[3]["text"] = "KE"
    if change == "reordered":
        events.append(events.pop(4))
    if change == "after_decision":
        events.insert(5, events.pop(4))
    if change == "replayed":
        events.append(events[-1])
    if change == "other_frame":
        events[1]["exposures"] = [2, 3]
    if change == "no_pair":
        events.pop(1)
    if change == "encoder":
        states[2]["state"]["physical"]["gap_mm"] = 90
    if change == "lost":
        states[6]["state"]["physical"]["contact"] = "lost"
    checks, _, _ = audit._audit_control(tmp_path, events, states)
    assert all(checks.values()) == (change == "none")


def test_recovery_uses_the_two_samples_in_the_actual_astra_input(tmp_path):
    events, states = confirmation(tmp_path)
    events = events[:2]
    events[0]["kind"] = "recover"
    events[1].update(
        event="recovery_request",
        purpose="recover",
        incident_id=2,
        kind="semantic",
        attempt=1,
    )
    source = tmp_path / "queries/0001/input.json"
    query = json.loads(source.read_text())
    context = json.loads(query["prompt"])
    context.update(
        request="recover", incident={"id": 2, "kind": "semantic", "attempt": 1}
    )
    query.update(kind="recover", prompt=json.dumps(context))
    source.write_text(json.dumps(query))
    assert audit._audit_control(tmp_path, events, states)[0]["fresh_reobservation"]
    events[1]["incident_id"] = 1
    assert not audit._audit_control(tmp_path, events, states)[0]["fresh_reobservation"]


def test_keep_does_not_survive_a_changed_hand_on_the_settlement_tick(tmp_path):
    events, states = confirmation(tmp_path)
    hand = states[-1]["state"]["physical"] | {"step": 9}
    states.append(
        {**states[-1], "step": 9, "begin": 90, "end": 92, "state": {"physical": hand}}
    )
    events.append(packet("settled", 9, 93))
    assert audit._audit_control(tmp_path, events, states)[0]["astra_only"]
    hand["drive"] = 55
    assert not audit._audit_control(tmp_path, events, states)[0]["astra_only"]


def intent(states):
    def vote(options, label):
        return {k: float(k == label) for k in options}

    key = {"version": 0, "episode": "test", "epoch": 0}
    target = "x"
    common = {
        "turn_id": 1,
        "version": 0,
        "mode": "active",
        "key": key,
        "submitted_ns": 22,
    }
    bounds = vote(jev.references(target), "P0")
    return [
        dict(
            event="arbitration_request",
            step=2,
            ns=23,
            **common,
            utterance=target,
            evidence=target,
            prior_goal="",
            protocol="intent",
            physical=states[2]["state"]["physical"],
        ),
        dict(
            event="arbitration",
            step=4,
            ns=43,
            **common,
            sent_ns=24,
            received_ns=40,
            label="REPLACE",
            choice="REPLACE",
            scores=vote(jev.INTENTS, "REPLACE"),
            scope="NEW",
            scope_scores=vote(jev.SCOPE, "NEW"),
            route="PLAN",
            route_scores=vote(jev.ROUTES, "PLAN"),
            reference=["P0", "P0"],
            boundary_scores=[bounds, bounds],
            confidence=1.0,
            intent="task",
            current=key,
            queue_expired=False,
            plan_only=False,
            applied=True,
            error="",
            drop="",
        ),
        packet(
            "final",
            4,
            44,
            turn_id=1,
            intent="task",
            text=target,
            target=target,
            onset_ns=10,
            final_ns=18,
            physical=states[4]["state"]["physical"],
        ),
    ]


def test_each_transcript_needs_its_own_current_jev_decision():
    states = list(controls())
    request, answer, final = intent(states)
    assert audit._intent_evidence([request, answer, final], states)
    assert not audit._intent_evidence([final], states)
    assert not audit._intent_evidence([request, final, answer], states)
    for change in (
        {"intent": "pause"},
        {"choice": "KEEP"},
        {"drop": "expired"},
        {"received_ns": 88},
        {"current": {"version": 0, "episode": "other"}},
    ):
        assert not audit._intent_evidence([request, answer | change, final], states)
    assert not audit._intent_evidence(
        [request, answer, final | {"target": "y"}], states
    )
    changed = answer | {"current": answer["key"] | {"epoch": 1}}
    assert not audit._intent_evidence([request, changed, final], states)
    assert audit._intent_evidence(
        [request, changed | {"applied": False}, final], states
    )
    with pytest.raises(ValueError, match="distribution"):
        audit._intent_evidence([request, answer | {"label": "HOLD"}, final], states)


@pytest.mark.parametrize("choice", ["APPEND", "KEEP"])
def test_only_live_queue_permissions_can_be_inherited_across_turns(choice):
    _, result, heard = intent(list(controls()))
    result = result | {"turn_id": 2, "choice": choice, "applied": False}
    heard = heard | {"turn_id": 2, "version": 2}
    request = packet("dispatch", 5, 53, kind="speech", seq=3) | {"version": 2}
    decision = packet("decision", 6, 64, seq=3, mode=choice) | {"version": 2}
    previous = packet("start", 7, 73, seq=1, index=0)
    earlier = [result, heard, request]
    assert audit._inherited_starts([*earlier, decision, previous])
    assert not audit._inherited_starts([*earlier, previous, decision])
    assert not audit._inherited_starts([*earlier, decision | {"ns": 74}, previous])
    assert audit._inherited_starts(
        [result | {"applied": True}, heard, request, previous]
    )
    for change in [{"plan_only": True}, {"choice": "REPLACE"}, {"choice": "HOLD"}]:
        assert not audit._inherited_starts(
            [result | {"applied": True} | change, heard, request, decision, previous]
        )


def test_snapshot_sent_to_astra_matches_jev_and_the_live_hand(tmp_path):
    events, states = confirmation(tmp_path)
    source = tmp_path / "queries/0001/input.json"
    data = json.loads(source.read_text())
    context = json.loads(data["prompt"]) | {"jev_edit": "REPLACE"}
    for edit in ({}, {"jev_edit": "KEEP"}, {"target": "y"}, {"physical": {}}):
        data["prompt"] = json.dumps(context | edit)
        source.write_text(json.dumps(data))
        valid = audit._intent_evidence(intent(states) + events, states, tmp_path)
        assert valid == (not edit)


def witness(root, provider, first, key):
    """Generate a tiny sensor pair and its sealed-model metadata, without a model."""
    local = provider == "jev"
    folder = root / ("semantic" if local else "reviews") / "01"
    folder.mkdir(parents=True)
    last, stamp = first + 1, (first + 1) * 10
    pictures = {}
    for name, step in (("first", first), ("last", last)):
        path = folder / f"{name}.png"
        Image.new("RGB", (2, 2), color=(step, 0, 0)).save(path)
        pictures[name] = {"step": step, "captured_ns": step * 10, "rgb": rgb_hash(path)}
    common = {"window_id": 1, "key": key}
    vote = {
        "error": "",
        "sent_ns": stamp + 3,
        "received_ns": stamp + 4,
        "scores": {"DEVIATION": 1.0} if local else {},
    }
    record = dict(
        **common,
        **vote,
        **pictures,
        model=provider,
        purpose="semantic",
        physical={},
        raw="DEVIATION",
    )
    (folder / "review.json").write_text(json.dumps(record))
    window = dict(**common, provider=provider, mode="active", exposures=[first, last])
    source = "local_vision" if local else "vision"
    yield packet(
        "semantic_request",
        last,
        stamp + 2,
        **window,
        submitted_ns=stamp + 1,
        physical={},
    )
    yield packet(
        "semantic_observation",
        last,
        stamp + 5,
        **window,
        **vote,
        current=key,
        verdict="DEVIATION",
        enabled=True,
        drop="",
    )
    yield packet(
        "risk",
        last,
        stamp + 6,
        kind="semantic",
        mode="active",
        key=key,
        sources={source: 1.0},
        restart=local,
        reading={
            "step": last,
            "ns": stamp,
            "value": 1.0,
            "filtered": 1.0,
            "streak": 1 if local else 2,
            "level": "watch" if local else "protect",
        },
    )


@pytest.mark.parametrize(
    "change",
    [
        "orphan",
        "no_request",
        "one",
        "same_model",
        "same_window",
        "disagree",
        "insufficient",
        "drop",
        "other_owner",
        "raw",
        "overlap",
        "none",
    ],
)
def test_semantic_interlock_needs_real_agreement_from_independent_windows(
    tmp_path, change
):
    key = {"epoch": 3, "version": 1}
    owner = {"key": key, "kind": "semantic"}
    events = [
        *witness(tmp_path, "jev", 1, key),
        *witness(tmp_path, "luna", 3, key),
        packet(
            "anomaly_arbitration",
            4,
            47,
            **owner,
            choice="HOLD",
            scope="queue",
            streak=2,
            sources=["local_vision", "vision"],
        ),
        packet(
            "intervention",
            4,
            48,
            **owner,
            mode="active",
            level="protect",
            verdict="DEVIATION",
            windows=[["jev", 1], ["luna", 1]],
        ),
        packet("incident", 4, 49, **owner, incident_id=1),
    ]
    if change == "orphan":
        events = events[-1:]
    if change == "no_request":
        events.pop(3)
    if change == "one":
        events.pop(4)
    if change == "same_window":
        events[7]["windows"][1] = ["jev", 1]
    if change == "disagree":
        events[4]["verdict"] = "CONFLICT"
    if change == "drop":
        events[4]["drop"] = "expired"
    if change == "other_owner":
        events[4]["current"] = {"epoch": 4}
    source = tmp_path / "reviews/01/review.json"
    review = json.loads(source.read_text())
    if change == "same_model":
        review["model"] = "jev"
    if change == "raw":
        review["raw"] = "CONSISTENT"
    if change == "overlap":
        review["first"]["captured_ns"] = 24
    if change == "insufficient":
        review["scores"] = events[4]["scores"] = {"DEVIATION": 0.45}
    source.write_text(json.dumps(review))
    assert audit._supervision(events, tmp_path)[0] == (change == "none")


def test_incomplete_failed_trial_still_reports_its_independent_physics(
    tmp_path, monkeypatch
):
    settings = {
        "study_case": "t2",
        "inputs": asdict(CASES["t2"]),
        "protocol": 1,
        "pcm_sha256": [],
    }
    with pytest.raises(TimeoutError), attempt(tmp_path, "twin", settings) as root:
        (root / "meta.json").write_text('{"info":{}}')
        (root / "states.jsonl").write_text(json.dumps(next(controls())) + "\n")
        (root / "events.jsonl").write_text('{"event":"final","turn_id":1}\n')
        raise TimeoutError("voice interrupted")
    result = {"success": True, "checks": {"independent": True}}
    monkeypatch.setattr(
        audit, "adapter", lambda case: SimpleNamespace(score=lambda case, path: result)
    )
    report = audit.score("t2", root)
    assert report["task"] == result
    assert report["failure"] and not report["success"]
    assert "speech" in report["evidence_errors"]
    assert not report["mechanism"]["intent_authority"]
