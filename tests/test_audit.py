"""Recompute the acceptance criteria from portable traces and reject mutations."""

import copy
import hashlib
import json

import pytest
from streamrua.audit import (
    FIRST,
    check_case,
    ownership,
    physical_outcome,
    stalls,
    stats,
    timeline,
    trajectory,
)
from streamrua.experiment import MODES, order, schedule
from streamrua.physics import CARTONS, JUICE, MILK
from streamrua.scenarios import stimuli
from tools.traces import LABELS, TRACE_DIR, load


def test_nearest_rank_and_timeouts_do_not_disappear():
    assert stats(range(1, 21)) == dict(n=20, p50=10, p95=19, max=20)
    assert stats([1] * 18 + [float("inf")] * 2) == dict(
        n=20, p50=1, p95="inf", max="inf"
    )
    assert stats([]) == dict(n=0, p50=None, p95=None, max=None)


def test_comparison_balanced_and_identical_trigger():
    assert stimuli("D10") == stimuli("D01")
    assert stimuli("D01-late")[-1] is True
    assert not stimuli("D10")[1] and not stimuli("D10")[-1]
    assert "xy_progress_m" not in stimuli("D01-late")[0][1]
    assert "xy_progress_m" in stimuli("D01")[0][1]
    assert len(set(schedule(20))) == 160
    for m in MODES:
        for i in range(4):
            assert sum(order(n)[i] == m for n in range(1, 21)) == 5


@pytest.mark.parametrize("label", LABELS)
def test_recorded_episodes_reproduce_audit(label):
    t = load(label, TRACE_DIR)
    meta = t["metadata"]
    rows = t["steps"]
    events = t["events"]
    assert sum(x["event"] == "reset" for x in events) == 1
    assert all(
        r["step"] == k and r["end_ns"] >= r["begin_ns"] for k, r in enumerate(rows)
    )
    assert all(a["end_ns"] <= b["begin_ns"] for a, b in zip(rows, rows[1:]))
    assert not ownership(rows, events)
    assert not stalls(rows[FIRST:])
    outcome = {k: physical_outcome(rows, k) for k in CARTONS}
    changes = timeline(rows, events)
    checks, _, _, _ = check_case(
        meta["case"], rows, events, changes, outcome, meta["mode"]
    )
    assert all(checks.values()), checks
    assert rows[-1]["libero_success"] == (
        label not in ("D02", "D04", "D08", "straight")
    )


def test_overlap_from_physical_log(record):
    rows, events = record["steps"], record["events"]
    c = timeline(rows, events)[1]
    commit = next(r["step"] for r in rows if r["version"] == 2)
    assert (c["step"], c["commit_step"], c["turn_step"]) == (45, 56, 59)
    assert c["commit_step"] == commit
    assert c["steps_in_forward"] == [49, 50]
    assert c["prior_same_owner"] and c["prior_phases"] == ["approach"]
    assert c["old_progress_before_receipt_m"] > 0.03
    assert c["turn_ms"] == pytest.approx(
        (rows[c["turn_step"]]["end_ns"] - c["received_ns"]) / 1e6
    )
    assert c["validation_ns"] >= c["received_action_ns"] >= c["returned_ns"]
    assert c["commit_ns"] >= c["validation_ns"]
    assert all(r["version"] == 2 for r in rows[commit:])


def test_wrong_version_and_early_commit_both_veto(record):
    rows, events = copy.deepcopy((record["steps"], record["events"]))
    commit = next(r["step"] for r in rows if r["version"] == 2)
    rows[commit + 1]["version"] = 1
    rows[48]["phase"] = "grip"
    first = next(e for e in events if e["event"] == "handover" and e["version"] == 2)
    first["validation_ns"] = first["at_ns"] + 1
    errors = ownership(rows, events)
    assert [48, "irreversible"] in errors
    assert [commit, "early_or_invalid"] in errors
    assert [commit + 1, "old_or_unapproved"] in errors


def test_discarded_decision_cannot_own_a_step(record):
    e = copy.deepcopy(record["events"])
    approved = next(x for x in e if x["event"] == "handover" and x["version"] == 2)
    e.append(dict(event="discard", seq=approved["seq"]))
    assert [approved["step"] + 1, "early_or_invalid"] in ownership(record["steps"], e)


def test_exact_stall_threshold_and_pause(record):
    rows = copy.deepcopy(record["steps"][46:50])
    for k, row in enumerate(rows):
        row.update(
            velocity=[0.005 if k == 0 else 0.00499, 0, 0],
            pending=True,
            waypoint=row["eef"],
        )
    assert stalls(rows) == [47]
    rows[2]["phase"] = "paused"
    assert stalls(rows) == []


def test_no_false_success_from_gripper_contact(record):
    rows = copy.deepcopy(record["steps"])
    assert physical_outcome(rows, MILK)["stable_in_basket"]
    rows[-10]["contacts"][MILK]["any_gripper"] = True
    assert not physical_outcome(rows, MILK)["stable_in_basket"]
    assert physical_outcome(rows, JUICE)["untouched"]
    rows[50]["contacts"][JUICE]["any_gripper"] = True
    assert not physical_outcome(rows, JUICE)["untouched"]
    for r in rows:
        r["contacts"][MILK]["left_pad"] = False
    assert not physical_outcome(rows, MILK)["lift_ok"]


def test_reordered_and_delayed_cases_have_real_worker_returns():
    t = load("D08", TRACE_DIR)
    commands = [
        e for e in t["events"] if e["event"] == "receipt" and e["kind"] == "command"
    ]
    assert [c["version"] for c in commands] == [1, 3, 2]
    assert all(r["version"] != 2 for r in t["steps"])
    t = load("D09", TRACE_DIR)
    start, end = [e for e in t["events"] if e["event"].startswith("injection_")]
    assert end["at_ns"] - start["at_ns"] >= 10**9
    returned = next(
        e
        for e in t["events"]
        if e["event"] == "worker_return" and e["seq"] == start["seq"]
    )
    delivered = next(
        e for e in t["events"] if e["event"] == "receipt" and e["seq"] == end["seq"]
    )
    assert start["seq"] == end["seq"] and start["raw_ns"] == returned["returned_ns"]
    assert returned["forward_end_ns"] <= returned["returned_ns"] < start["at_ns"]
    assert delivered["received_ns"] >= end["at_ns"]
    assert delivered["step"] - returned["input_step"] >= 15


def test_partial_voice_is_not_a_request():
    t = load("D07", TRACE_DIR)
    events = t["events"]
    cmds = [e for e in events if e["event"] == "command"]
    final = [e for e in events if e["event"] == "voice_final"]
    assert len(cmds) == 2 and len(final) == 1
    assert cmds[1]["source"] == "asr" and cmds[1]["text"] == final[0]["text"]
    assert cmds[1]["received_ns"] >= final[0]["at_ns"]
    assert any(x["event"] == "voice_partial" and x["text"] for x in events)
    assert "text" not in stimuli("D07")[0][1]


def test_measured_join_reduces_peak_jerk_vs_cut(record):
    cut = load("cut", TRACE_DIR)["steps"]
    live = record["steps"]
    assert [x["state_sha256"] for x in live[:46]] == [
        x["state_sha256"] for x in cut[:46]
    ]
    assert trajectory(live[45:61])["max_jerk"] < trajectory(cut[45:61])["max_jerk"]


def test_trace_manifest_fails_closed(tmp_path):
    label = "D01"
    path = tmp_path / (label + ".json.gz")
    raw = (TRACE_DIR / path.name).read_bytes()
    (tmp_path / "manifest.json").write_text(
        json.dumps({label: hashlib.sha256(raw).hexdigest()})
    )
    path.write_bytes(raw[:-10])
    with pytest.raises(ValueError, match="integrity"):
        load(label, tmp_path)
    with pytest.raises(ValueError, match="Unknown replay"):
        load("../unlisted", tmp_path)
