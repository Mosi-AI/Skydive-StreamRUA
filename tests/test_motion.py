"""Numerical, reachability and contact invariants. Coordinates in SI units."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from streamrua.motion import DT, Intent, Join, Quintic, decode, held_object
from streamrua.physics import DOWN, JUICE, MILK


def world(row):
    sim = SimpleNamespace(data=SimpleNamespace(get_site_xmat=lambda _: DOWN.copy()))
    return SimpleNamespace(ee=np.asarray(row["eef"]), sim=sim)


@pytest.mark.parametrize("cycles", [3, 4, 5, 8, 12])
def test_quintic_matches_measured_position_velocity_and_acceleration(record, cycles):
    rows = record["steps"]
    a = np.array([rows[51][k] for k in ("eef", "velocity", "acceleration")])
    b = np.array([rows[51 + cycles][k] for k in ("eef", "velocity", "acceleration")])
    curve = Quintic(*a, *b, cycles * DT)
    np.testing.assert_allclose(curve.at(0), a, atol=1e-12)
    np.testing.assert_allclose(curve.at(cycles * DT), b, atol=1e-12)
    assert np.linalg.norm(b[1]) > 0.005


def test_join_recomputes_from_actual_commit_pose(record):
    rows = record["steps"]
    from streamrua.arm import Arm
    from streamrua.replay import arm_streams

    streams = arm_streams(record["events"])
    hands = [e for e in record["events"] if e["event"] == "handover"]
    k = hands[1]["step"]
    m = Arm(rows[12])
    m.apply(
        Intent("pick_place", JUICE, "basket"), rows[12], 1, streams[hands[0]["seq"]]
    )
    meta = m.apply(
        Intent("pick_place", MILK, "basket"), rows[k], 2, streams[hands[1]["seq"]]
    )
    assert meta["start"][0] != rows[45]["eef"]
    assert meta["start"] == [
        rows[k][key] for key in ("eef", "velocity", "acceleration")
    ]
    assert np.linalg.norm(meta["end"][1]) > 0.005
    assert max(meta["start_errors"] + meta["end_errors"]) < 1e-11
    assert 4 <= meta["cycles"] <= 12
    assert meta["peak_velocity"] <= 0.26 and meta["peak_acceleration"] <= 2.6
    # This unit fixture has a perfectly downward wrist. Full wrist feedback
    # is tested with the original MuJoCo orientation by ./run.sh replay.
    action = m.control(world(rows[k]), rows[k], False, 0.6)
    assert action[:3] == pytest.approx(rows[k + 1]["action"][:3])
    assert action[3:6] == [0.0] * 3
    assert action[-1] == rows[k + 1]["action"][-1]


def test_pending_has_no_early_steering_or_lift(gate):
    row = gate.frame.row
    a = gate.motion
    b = copy.deepcopy(a)
    old = a.control(world(row), row, False, 0.6)
    while_waiting = b.control(world(row), row, True, 0.6)
    assert old == while_waiting and np.linalg.norm(old[:2]) > 0
    assert a.target == b.target == JUICE and a.phase == b.phase == "approach"


def test_cannot_join_outside_workspace(record):
    row = dict(record["steps"][51], eef=[0.41, 0.15, 0.28])
    with pytest.raises(ValueError, match="feasible continuous connection"):
        Join(row, [0.14, 0.15, 0.26], 0.036)


@pytest.mark.parametrize("position", [[0.4, 0, 0.11], [0.12, 0, 1], [np.nan, 0, 0.11]])
def test_unreachable_target_never_changes_owner(gate, position):
    row = gate.frame.row
    row["objects"][MILK]["pos"] = position
    with pytest.raises(ValueError, match="Unreachable"):
        gate.motion.apply(Intent("pick_place", MILK, "basket"), row, 2)
    assert gate.active == 1 and gate.motion.target == JUICE


@pytest.mark.parametrize("phase,grip", [("grip", -1), ("release", 1)])
def test_pending_cannot_start_irreversible_step(gate, phase, grip):
    row = gate.frame.row
    m = gate.motion
    m.grip = grip
    row["contacts"][JUICE]["on_basket"] = True
    m.plan = m.plan[next(i for i, s in enumerate(m.plan) if s.name == phase) :]
    action = m.control(world(row), row, True, 0.6)
    assert m.guard == "irreversible_" + phase and m.phase == "boundary"
    assert m.grip == action[-1] == grip


@pytest.mark.parametrize("dest", ["origin", "basket"])
def test_release_requires_support_under_held_carton(gate, dest):
    row = gate.frame.row
    m = gate.motion
    m.grip = 1
    row["contacts"][JUICE].update(
        on_table=False, on_basket=False, grasp=True, left_pad=True, right_pad=True
    )
    m.plan = m.transport(JUICE, dest)[2:]
    action = m.control(world(row), row, False, 0.6)
    assert m.guard == "unsupported_release" and m.phase == "boundary"
    assert action[-1] == m.grip == 1


def test_distance_exhausted_is_logged_boundary_not_fake_motion(gate):
    row = gate.frame.row
    m = gate.motion
    m.plan = m.plan[1:]
    row["eef"] = list(m.plan[0].xyz)
    act = m.control(world(row), row, True, 0.6)
    assert m.guard == "braking_distance" and m.phase == "boundary"
    assert act[-1] == -1 and m.reserve["reversible_m"] < m.reserve["brake_m"]


def test_grip_needs_both_pads_and_checked_return(gate):
    row = gate.frame.row
    m = gate.motion
    m.grip = 1
    row["contacts"][JUICE].update(grasp=True, left_pad=True, right_pad=False)
    assert held_object(row) is None
    with pytest.raises(ValueError, match="Grip precondition"):
        m.apply(Intent("return_held", JUICE, "origin"), row, 2)
    row["contacts"][JUICE]["right_pad"] = True
    assert held_object(row) == JUICE
    with pytest.raises(ValueError, match="return held"):
        m.apply(Intent("pick_place", MILK, "basket"), row, 2)
    choice = decode("1", gate.frame.proposals, JUICE)
    assert choice == Intent("return_then_pick", MILK, "basket")
    m.apply(choice, row, 2)
    assert [x.name for x in m.plan[:5]] == [
        "carry",
        "lower",
        "release",
        "retreat",
        "approach",
    ]
    assert all(s.body == JUICE and s.destination == "origin" for s in m.plan[:4])
    assert m.plan[4].body == MILK


def test_candidate_indices_are_frame_local(gate):
    options = gate.frame.proposals
    assert decode("1", options, None).target == MILK
    assert decode("1", options[::-1], None).target == JUICE
    with pytest.raises(ValueError):
        decode("3", options, None)


def test_contact_flags_match_each_body_and_never_reuse_a_previous_grip():
    from streamrua.physics import contact_flags

    cartons = {"a": {10, 11}, "b": {12}}
    groups = dict(
        left_pad={1},
        right_pad={2},
        any_gripper={1, 2, 3},
        on_table={4},
        on_basket={5, 6},
    )
    # Each pad touches a different carton. A non-pad contact is insufficient too.
    pairs = [(10, 1), (2, 12), (4, 11), (12, 6), (10, 3), (8, 7)]
    actual = contact_flags(pairs, cartons, groups)
    assert not actual["a"]["grasp"] and not actual["b"]["grasp"]
    assert actual["a"]["on_table"] and not actual["b"]["on_table"]
    assert actual["b"]["on_basket"] and not actual["a"]["on_basket"]
    pairs.extend([(2, 11), (1, 10)])
    flags = contact_flags(pairs, cartons, groups)
    assert flags["a"]["grasp"] and not flags["b"]["grasp"]
    assert flags == contact_flags([(b, a) for a, b in pairs], cartons, groups)
    assert not any(contact_flags([], cartons, groups)["a"].values())
    touch = contact_flags([(12, 3)], cartons, groups)["b"]
    assert touch["any_gripper"] and not touch["grasp"]
