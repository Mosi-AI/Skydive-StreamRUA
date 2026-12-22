"""Synthetic predicate boundaries for independent X5 scoring. No simulator."""

from __future__ import annotations

import json

import pytest

from streamrua.v05.dojo.measure import evaluate

BASE = {"physics_hz": 250, "hz": 25, "scene": {"sha256": "unit-test"}}
LINKS = {"left": ["link6"], "right": ["link6"]}


def _contact(a, b):
    return [a, b, [0, 0, 0], [0, 0, 0.012], [0, 0, 1], 0.0]


def _push():
    audit = {
        **BASE,
        "layout": {"target_t": {"pose": [0.1, 0, 0.765, -1, 0, 0, 0]}},
        "native_limit": 600,
        "links": LINKS,
    }
    rows = []
    for i in range(131):
        pose = [0.1 if i else 0.0, 0, 0.7725, 1, 0, 0, 0]
        contacts = [_contact("table", "t")]
        if i == 1:
            contacts.append(_contact("t", "right/link7"))
        rows.append(
            {
                "clock": 100 + i,
                "ns": 10000 + i,
                "contacts": contacts,
                "rigid": {"t": {"pose": pose, "velocity": [0.0] * 6}},
                "arms": {
                    side: {"q": [0.0] * 6 + [0.044] * 2, "links": [[0, 0, 0.88, 1, 0, 0, 0]]}
                    for side in LINKS
                },
            }
        )
    return audit, rows


def test_native_pose_open_support_stability_and_disturbance_evidence(tmp_path):
    audit, rows = _push()
    audit["scene"] = {**audit["scene"], "pulse": {"force_n": [5, 0, 0]}}
    rows[2]["pulse"] = audit["scene"]["pulse"]
    report = evaluate("d1", tmp_path, audit, rows)
    assert report["success"]
    assert report["metrics"]["perturbations"][0]["index"] == 2
    assert report["metrics"]["peak_lift_mm"] == 0
    assert report["metrics"]["control_steps"] == 13
    json.dumps(report, allow_nan=False)
    rows[3]["pulse"] = {"force_n": [6, 0, 0]}
    checks = evaluate("d1", tmp_path, audit, rows)["checks"]
    assert not checks["at_most_one_perturbation"] and not checks["registered_perturbation"]


def test_end_alignment_does_not_mask_transient_lift_or_closed_hands(tmp_path):
    audit, rows = _push()
    rows[4]["rigid"]["t"]["pose"][2] += 0.011
    rows[120]["contacts"].clear()
    rows[-1]["arms"]["right"]["q"][7] = 0.018
    rows[-1]["arms"]["left"]["links"][0][0] += 0.151
    result = evaluate("d1", tmp_path, audit, rows)
    checks = result["checks"]
    assert not result["success"] and checks["alignment_xy"] and checks["alignment_rotation"]
    assert not any(
        checks[k]
        for k in ("both_back", "both_open", "no_lift", "table_support", "stable_after_separation")
    )


def _strike(key):
    x = 0.05 * key
    # Contact speed comes entirely from angular velocity about the COM.
    return {
        "pair": ["xylophone", "mallet"],
        "positions": [[x, 0, 0.78]],
        "forces": [3.0],
        "prev_positions": [[x, 0, 0.78]],
        "prev_forces": [0.5],
        "states": {
            "mallet": {
                "pos": [x - 0.01, 0, 0.798],
                "quat": [1, 0, 0, 0],
                "lin": [0, 0, 0],
                "ang": [0, 40, 0],
                "com_local": [0, 0, 0],
            }
        },
    }


def _music(tmp_path, *, turn=3):
    passive = {}
    for tag in range(8):
        # Reversed asset indices exercise the user-facing world-X convention.
        x = (8 - tag) * 0.05
        passive[f"hit_{tag}"] = [[x, 0, 0.014]]
        passive[f"bbox_{tag}"] = [
            [x + dx, dy, 0.02] for dx in (-0.012, 0.012) for dy in (0.02, -0.02)
        ]
    audit = {
        **BASE,
        "links": LINKS,
        "native_limit": 500,
        "layout": {
            "xylophone": {"pose": [0, 0, 0.765, 1, 0, 0, 0], "passive": passive},
            "mallet": {"active": {"beat": [[0.01, 0, -0.01], [0.01, 0, 0.01]]}},
        },
    }
    turns = [
        {"event": "final", "intent": "task", "turn_id": 1, "step": 0, "ns": 100, "version": 1},
        {
            "event": "final",
            "intent": "task",
            "turn_id": 2,
            "step": turn,
            "ns": 100 + 10 * turn,
            "version": 2,
        },
    ]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(t) + "\n" for t in turns))
    notes = {4: 1, 14: 3, 24: 2, 36: 1}
    rows = []
    for i in range(41):
        z = 0.778 if not i else (0.798 if i in notes else 0.830)
        contacts = [_contact("mallet", "left/link7"), _contact("left/link8", "mallet")]
        if i in notes:
            contacts.append(_contact("mallet", "xylophone"))
        rows.append(
            {
                "clock": 300 + i,
                "ns": 100 + i,
                "contacts": contacts,
                "rigid": {"mallet": {"pose": [0, 0, z, 1, 0, 0, 0]}},
                "native": [_strike(notes[i])] if i in notes else [],
            }
        )
    return audit, rows


def test_substep_impacts_use_angular_velocity_and_user_direction(tmp_path):
    audit, rows = _music(tmp_path)
    report = evaluate("d2", tmp_path, audit, rows)
    assert report["success"]
    notes = report["metrics"]["hits"]
    assert [hit["index"] for hit in notes] == [4, 14, 24, 36]
    assert [hit["key"] for hit in notes] == [1, 3, 2, 1]
    assert notes[0]["down_m_s"] == 0.4
    assert report["metrics"]["interval_lifts_mm"] == pytest.approx([32, 32, 32])
    assert [c["valid_hit_indices"] for c in report["metrics"]["contact_runs"]] == [
        [4],
        [14],
        [24],
        [36],
    ]
    json.dumps(report, allow_nan=False)


def test_diagnostic_contact_runs_report_misses_separately_from_grip(tmp_path):
    audit, rows = _music(tmp_path)
    for i in (4, 14, 24, 36):
        rows[i]["native"][0]["states"]["mallet"]["ang"] = [0, 20, 0]
    # Keep the point near the edge, while the tip is outside the true key.
    rows[4]["native"][0]["states"]["mallet"]["pos"][0] += 0.013
    rows[4]["native"][0]["forces"] = [1.7]
    rows[5]["native"] = [_strike(1)]
    rows[5]["native"][0]["prev_forces"] = [1.7]
    result = evaluate("d2", tmp_path, audit, rows)
    metrics = result["metrics"]
    assert not result["success"] and not result["checks"]["tool_retained"]
    assert not metrics["hits"] and not metrics["drop_samples"]
    assert metrics["pinch"] == {
        "first_index": 0,
        "last_index": 40,
        "two_pad_samples": {"left": 41, "right": 0},
        "max_gap_between_pinches": 0,
        "recent_at_end": True,
    }
    assert len(metrics["contact_runs"]) == 4
    run = metrics["contact_runs"][0]
    assert run["first"]["index"] == 4 and run["end_index"] == 5
    assert run["first"]["nearest_key"] == 1 and not run["valid_hit_indices"]
    assert run["first"]["tip_outside_mm"] == pytest.approx(1.0)
    assert run["first"]["force_n"] == 1.7 and run["peak_force_n"] == 3.0
    assert {key for key, ok in run["first"]["checks"].items() if not ok} == {
        "tip_inside_key",
        "head_force",
        "downward_speed",
    }
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "violation",
    [
        "force",
        "speed",
        "prior",
        "shaft",
        "zone",
        "out_of_order",
        "extra",
        "missed",
        "slip",
        "lift",
        "early",
        "drag",
    ],
)
def test_reject_insufficient_or_wrong_tool_evidence(tmp_path, violation):
    audit, rows = _music(tmp_path, turn=4 if violation == "early" else 3)
    contact = rows[4]["native"][0]
    if violation == "force":
        contact["forces"] = [2]
    elif violation == "speed":
        contact["states"]["mallet"].update(ang=[0, 0, 0], lin=[0, 0, -0.3])
    elif violation == "prior":
        contact["prev_forces"] = [0.5001]
    elif violation == "shaft":
        contact["positions"][0][1] = 0.016
    elif violation == "zone":
        contact["positions"][0][2] = 0.799
    elif violation == "out_of_order":
        rows[14]["native"] = [_strike(2)]
    elif violation == "extra":
        rows[32]["native"] = [_strike(4)]
    elif violation == "missed":
        rows[14]["native"] = []
    elif violation == "slip":
        for row in rows[10:22]:
            row["contacts"] = [c for c in row["contacts"] if "xylophone" in c]
    elif violation == "lift":
        for row in rows[5:14]:
            row["rigid"]["mallet"]["pose"][2] = 0.820
    elif violation == "drag":
        slide = _strike(2)
        slide["prev_forces"] = [0.7]
        rows[5]["native"] = [slide]
    report = evaluate("d2", tmp_path, audit, rows)
    assert not report["success"]
