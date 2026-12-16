"""Test extra cases with the released D05 trace and explicit mutation fixtures."""

import copy

import pytest
from streamrua.audit import timeline
from streamrua.bonus import (
    BONUS,
    _boomerang,
    _in_motion,
    _inspection,
    _lift_and_hold,
    checks,
)
from streamrua.physics import JUICE, MILK
from streamrua.scenarios import CASES, stimuli
from tools.traces import TRACE_DIR, load


@pytest.mark.parametrize("case", BONUS)
def test_long_take_is_separate_from_the_ten_cases(case):
    events, faults, live = stimuli(case)
    assert case not in CASES and len(CASES) == 10
    assert not faults and not live
    assert events == BONUS[case]["events"]
    assert len(events) == BONUS[case]["expect"]["last_version"]
    events[0]["text"] = "Other input"
    assert stimuli(case)[0][0]["text"] != events[0]["text"]


@pytest.mark.parametrize("case", BONUS)
def test_partial_order_cannot_claim_success(case):
    assert checks(case, [], [], [], []) == {"complete_trips": False}


@pytest.mark.parametrize("body", [JUICE, MILK])
def test_each_trip_requires_both_pads_until_supported_release(body):
    rows = load("D05", TRACE_DIR)["steps"]
    lift = next(r["step"] for r in rows if r["target"] == body and r["phase"] == "lift")
    release = next(
        r["step"] for r in rows if r["target"] == body and r["phase"] == "release"
    )
    assert _lift_and_hold(rows, body, lift, release)
    rows[release - 1]["contacts"][body]["right_pad"] = False
    assert not _lift_and_hold(rows, body, lift, release)


def test_a_later_lift_cannot_borrow_an_earlier_height_record():
    rows = load("D05", TRACE_DIR)["steps"]
    lift = next(
        r["step"] for r in rows if r["target"] == JUICE and r["phase"] == "lift"
    )
    release = next(
        r["step"] for r in rows if r["target"] == JUICE and r["phase"] == "release"
    )
    # Append a synthetic retry with perfect contact but no vertical clearance.
    retry = copy.deepcopy(rows[lift:release])
    for row in retry:
        row["objects"][JUICE]["pos"][2] = rows[lift]["objects"][JUICE]["pos"][2]
    assert _lift_and_hold(rows, JUICE, lift, release)
    assert not _lift_and_hold(rows + retry, JUICE, len(rows), len(rows) + len(retry))


def test_progress_must_precede_action_receipt():
    trace = load("D05", TRACE_DIR)
    rows = trace["steps"]
    change = timeline(rows, trace["events"])[1]
    assert _in_motion(rows, change, JUICE)
    change["received_action_ns"] = rows[change["step"]]["end_ns"]
    assert not _in_motion(rows, change, JUICE)


def test_boomerang_checks_both_identity_and_frame_local_label():
    turns = [
        {"seq": i, "intent": {"target": target}}
        for i, target in enumerate([JUICE, MILK, JUICE])
    ]
    results = [
        {"event": "worker_return", "kind": "command", "seq": i, "selected": token}
        for i, token in enumerate(["2", "1", "1"])
    ]
    assert _boomerang(results, turns)
    results[-1]["selected"] = "2"
    assert not _boomerang(results, turns)
    results[-1]["selected"] = "1"
    turns[-1]["intent"]["target"] = MILK
    assert not _boomerang(results, turns)


def test_display_window_requires_a_real_stable_hold():
    rows = load("D05", TRACE_DIR)["steps"]
    milk = next(r for r in rows if r["phase"] == "carry" and r["target"] == MILK)
    start = milk["step"]
    for i in range(start, start + 20):
        rows[i] = dict(
            copy.deepcopy(milk), step=i, phase="paused", version=3, velocity=[0.0] * 3
        )
    changes = [
        {},
        {},
        {"commit_step": start, "intent": {"tool": "pause"}},
        {"commit_step": start + 20, "step": start + 19, "intent": {"tool": "resume"}},
        {
            "step": start + 21,
            "commit_step": start + 24,
            "intent": {"tool": "return_held"},
            "prior_same_owner": True,
            "received_action_ns": rows[start + 24]["begin_ns"],
        },
    ]
    assert all(_inspection(rows, changes).values())
    rows[start + 7]["velocity"][1] = 0.01
    assert not _inspection(rows, changes)["milk_on_display"]
    rows[start + 7]["velocity"][1] = 0.0
    rows[start]["contacts"][MILK]["grasp"] = False
    assert not _inspection(rows, changes)["milk_on_display"]
