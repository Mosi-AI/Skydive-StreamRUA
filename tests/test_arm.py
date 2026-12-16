"""Typed arm stream tests. These synthetic calls never count as model evidence."""

import copy

import pytest

from streamrua.arm import Arm, Stream
from streamrua.motion import Intent
from streamrua.physics import JUICE, MILK
from streamrua.program import measure, parse
from streamrua.replay import arm_streams


def feed(commands, seq=9):
    stream = Stream(seq)
    for i, text in enumerate(commands):
        stream.push(dict(index=i, text=text, call=parse(text).data()))
    return stream


@pytest.mark.parametrize("source", ["web", "terminal", "duplicate_pause", "voice"])
def test_pause_cannot_be_replaced_before_the_next_control_tick(gate, record, source):
    gate.policy = "arm"
    gate.motion = Arm(record["steps"][12])
    gate.motion.apply(
        Intent("pick_place", JUICE, "basket"), gate.frame.row, 1, feed(["G 150 30 237"])
    )
    assert gate.submit("Pause", "web", expected=1, pause=True) == 2
    with pytest.raises(ValueError):
        if source == "voice":
            gate.begin_audio("next", expected=2)
        elif source == "duplicate_pause":
            gate.submit("Pause", "web", expected=2, pause=True)
        else:
            gate.submit("改拿牛奶", source, expected=2 if source == "web" else None)
    assert gate.requested == 2 and gate.active == 1
    before = gate.public()
    assert before["pausing"] and not before["can_send"]
    assert not gate.dispatcher.offers
    gate.handover()
    after = gate.public()
    assert after["phase"] == "paused" and after["active"] == 2
    assert after["can_send"] and not after["pausing"]
    assert gate.submit("改拿牛奶", "web", expected=2) == 3
    assert len(gate.dispatcher.offers) == 1


def test_live_program_is_a_snapshot_of_the_active_stream(gate, record):
    assert gate.public()["program"] is None
    gate.policy = "arm"
    gate.motion = Arm(record["steps"][12])
    stream = feed(["G 150 30 237"])
    gate.motion.apply(Intent("pick_place", JUICE, "basket"), gate.frame.row, 1, stream)
    gate.frame.row["arm"] = gate.motion.source()
    first = gate.public()["program"]
    assert first == dict(
        seq=9, lines=["G 150 30 237"], complete=False, frozen=False, applied=0
    )
    stream.push(dict(index=1, text="G 150 30 100", call=parse("G 150 30 100").data()))
    gate.submit("换成牛奶。")
    stream.push(dict(index=2, text="C", call=parse("C").data()))
    view = gate.public()["program"]
    assert first["lines"] == ["G 150 30 237"]
    assert view["lines"] == ["G 150 30 237", "G 150 30 100"]
    assert view["frozen"] and len(stream.lines) == 3
    gate.frame.row["arm"] = None
    assert gate.public()["program"]["applied"] is None
    gate.motion.apply(
        Intent("pick_place", MILK, "basket"),
        gate.frame.row,
        2,
        feed(["G -125 -239 237", "G -125 -239 100", "C"], seq=10),
    )
    assert gate.public()["program"]["seq"] == 10
    assert gate.public()["program"]["applied"] is None


@pytest.mark.parametrize(
    "text",
    [
        "robot.goto((0,0,0))",
        "C;O",
        "O\nC",
        "G 1.1 2 3",
        "G -400 23 210",
        "G 0 0 400",
        "G 10 10 -30",
        "G 0 0 240 extra",
        "Ｃ",
        "CLOSE",
        "__import__('os')",
        "G 150 30 237\nO",
    ],
)
def test_only_explicit_bounded_syntax(text):
    with pytest.raises(ValueError):
        parse(text)


def test_arm_without_a_program_cannot_generate_a_plan(record):
    start = record["steps"][12]
    arm = Arm(start)
    with pytest.raises(ValueError, match="alone"):
        arm.apply(Intent("pick_place", JUICE, "basket"), start, 1)
    assert not arm.plan and not arm.owner


def test_geometry_cannot_select_or_correct_a_point(record):
    start = record["steps"][12]
    arm = Arm(start)
    first = Intent("pick_place", JUICE, "basket")
    with pytest.raises(ValueError, match="visual"):
        arm.apply(first, start, 1, feed(["G -125 -239 237"]))
    stream = feed(["G 151 31 242"])
    arm.apply(first, start, 1, stream)
    assert len(arm.plan) == 1
    assert arm.plan[0].xyz == (0.151, 0.031, 0.242)
    reached = dict(start, eef=list(arm.plan[0].xyz))
    with pytest.raises(RuntimeError, match="underrun"):
        arm.advance(reached)


def test_no_hidden_grip_when_it_is_missing(record):
    start = record["steps"][12]
    arm = Arm(start)
    arm.apply(
        Intent("pick_place", JUICE, "basket"), start, 1, feed(["G 150 30 237", "O"])
    )
    with pytest.raises(ValueError, match="Open without"):
        arm.advance(dict(start, eef=list(arm.plan[0].xyz)))
    assert arm.grip == -1


def test_rejected_unbounded_or_unordered_lines():
    stream = feed(["G 100 140 245"])
    with pytest.raises(ValueError, match="sequence"):
        stream.push(stream.lines[0])
    with pytest.raises(ValueError, match="coordinates"):
        stream.push(dict(index=1, text="O", call={"op": "close"}))
    stream.push(dict(index=1, text="E", call={"op": "end"}))
    with pytest.raises(ValueError, match="after E"):
        stream.push(dict(index=2, text="C", call={"op": "close"}))
    with pytest.raises(ValueError, match="Future"):
        arm_streams([dict(event="arm_call", seq=1, at_ns=12, decoded_ns=13)])


def test_late_program_tail_cannot_replace_the_new_arm_stream(record):
    start = record["steps"][12]
    arm = Arm(start)
    first = feed(["G 150 30 237"], 1)
    arm.apply(Intent("pick_place", JUICE, "basket"), start, 1, first)
    old = record["steps"][51]
    new = feed(["G -125 -239 237", "G -125 -239 100"], 4)
    joint = arm.apply(Intent("pick_place", MILK, "basket"), old, 2, new)
    assert joint["start"] == [old[k] for k in ("eef", "velocity", "acceleration")]
    first.push(dict(index=1, text="G 150 30 100", call=parse("G 150 30 100").data()))
    assert arm.source() == dict(seq=4, index=0, call=new.lines[0]["call"])
    arm.advance(dict(old, eef=[-0.125, -0.239, 0.237]))
    assert arm.source() == dict(seq=4, index=1, call=new.lines[1]["call"])
    assert arm.target == MILK and arm.owner == 2


def test_pause_and_resume_preserve_the_generated_cartesian_goal(record):
    start = record["steps"][12]
    arm = Arm(start)
    arm.apply(Intent("pick_place", JUICE, "basket"), start, 1, feed(["G 150 30 237"]))
    src = arm.source()
    arm.apply(Intent("pause"), record["steps"][45], 2)
    assert arm.source() is None
    arm.apply(Intent("resume"), record["steps"][45], 3)
    assert arm.source() == src
    assert arm.owner == 3


def test_carton_measurements_are_anonymous_and_follow_current_crop_order(record):
    start = copy.deepcopy(record["steps"][12])
    origin = {k: v["pos"] for k, v in start["objects"].items()}
    proposals = [dict(body=MILK), dict(body=JUICE)]
    forward = measure(start, proposals, origin)
    reverse = measure(start, proposals[::-1], origin)
    assert forward["cartons"] == reverse["cartons"][::-1]
    assert list(forward) == ["ee", "cartons", "basket"]
    assert MILK not in str(forward) and JUICE not in str(forward)


def test_invalid_first_pose_never_damages_the_active_stream(record):
    arm = Arm(record["steps"][12])
    old = feed(["G 150 30 237", "G 150 30 100"], 1)
    arm.apply(Intent("pick_place", JUICE, "basket"), record["steps"][12], 1, old)
    arm.supersede()
    actual = arm.source()
    original = arm.plan
    with pytest.raises(ValueError, match="visual target"):
        arm.apply(
            Intent("pick_place", MILK, "basket"),
            record["steps"][45],
            2,
            feed(["G 150 30 237"], 2),
        )
    assert arm.plan is original and arm.source() == actual and arm.frozen == 2
    assert arm.stream is old and arm.owner == 1 and arm.target == JUICE


def test_braking_can_only_use_an_already_buffered_vertical_approach(record):
    start = record["steps"][12]
    approach = "G 150 30 237"
    for second, available in [
        ("G 150 30 100", 0.102),
        ("G 149 31 100", 0.0),
        ("G 150 30 222", 0.0),
        ("C", 0.0),
        (None, 0.0),
    ]:
        arm = Arm(start)
        stream = feed([approach, second] if second else [approach])
        arm.apply(Intent("pick_place", JUICE, "basket"), start, 1, stream)
        arm.supersede()
        if not second:
            text = "G 150 30 100"
            stream.push(dict(index=1, text=text, call=parse(text).data()))
            arm.supersede()
        assert arm.reversible_extension(arm.plan[0]) == pytest.approx(available)
        if not second:
            with pytest.raises(RuntimeError, match="underrun"):
                arm.advance(dict(start, eef=list(arm.plan[0].xyz)))


def test_renewing_exact_goal_keeps_velocity_and_replaces_source(record):
    start = record["steps"][12]
    arm = Arm(start)
    task = Intent("pick_place", JUICE, "basket")
    arm.apply(task, start, 1, feed(["G 150 30 237"], 1))
    arm.advance(record["steps"][44])
    current, age = arm.plan, arm.age
    arm.supersede()
    arm.apply(task, record["steps"][45], 3, feed(["G 150 30 237"], 5))
    assert arm.plan is current and arm.age == age and arm.join is None
    assert arm.owner == 3 and arm.source()["seq"] == 5
    assert arm.frozen is None


def test_held_carton_cannot_be_sent_to_wrong_support(record):
    start = record["steps"][12]
    row = next(s for s in record["steps"] if s["phase"] == "carry")
    arm = Arm(start)
    arm.grip = 1
    with pytest.raises(ValueError, match="Placement disagrees"):
        arm.apply(Intent("return_held", MILK, "origin"), row, 2, feed(["G -1 263 286"]))
    assert arm.owner == 0 and arm.stream is None


def test_invalid_replacement_retries_on_new_state(gate, decision, record):
    gate.policy = "arm"
    gate.motion = Arm(record["steps"][12])
    gate.motion.apply(
        Intent("pick_place", JUICE, "basket"),
        gate.frame.row,
        1,
        feed(["G 150 30 237", "G 150 30 100"], 9),
    )
    before = gate.motion.source()
    gate.submit("换成牛奶")
    job = decision(gate.dispatcher.offers[-1])
    job.stream = feed(["G 150 30 237"], job.seq)
    gate.deliver(job)
    gate.handover()
    assert gate.active == 1 and gate.requested == 2 and gate.pending is None
    assert gate.motion.source() == before
    retry = gate.dispatcher.offers[-1]
    assert retry.version == job.version and retry.seq != job.seq
    assert any(e["event"] == "invalid_action" for e in gate.log.data)
    retry.stream = feed(["G -125 -239 237"], retry.seq)
    gate.deliver(decision(retry))
    gate.handover()
    assert gate.active == 2 and gate.motion.source()["seq"] == retry.seq


@pytest.mark.parametrize("mutation", ["old", "future", "pose", "grasp", "late"])
def test_recorded_command_line_is_required_for_each_servo_step(mutation):
    from streamrua.audit import arm_ownership
    from tools.traces import load, TRACE_DIR

    trace = load("story", TRACE_DIR)
    steps, events = trace["steps"], trace["events"]
    assert not arm_ownership(steps, events)
    first, hand = [e for e in events if e["event"] == "handover"][:2]
    row = steps[hand["step"] + 1]
    k = row["step"]
    if mutation == "old":
        row["arm"]["seq"] = first["seq"]
    elif mutation == "pose":
        row["waypoint"][0] += 0.001
    elif mutation == "grasp":
        row["action"][-1] *= -1
    else:
        line = next(
            e
            for e in events
            if e["event"] == "arm_call" and e["seq"] == hand["seq"] and e["index"] == 0
        )
        line["at_ns"] = (
            row["begin_ns"] if mutation == "future" else hand["validation_ns"]
        ) + 1
    assert any(i == k for i, _ in arm_ownership(steps, events))


def test_library_and_cli_choose_model_programs():
    from inspect import signature
    from streamrua.runtime import Gate
    from streamrua.pool import Replicas
    from streamrua.experiment import experiment

    assert Gate(None, "event-1").policy == "arm"
    assert all(
        signature(c).parameters["policy"].default == "arm"
        for c in (Replicas, experiment)
    )
    with pytest.raises(ValueError):
        Gate(None, "stream-4", policy="invalid")
    with pytest.raises(ValueError):
        Replicas(2)


@pytest.mark.parametrize(
    "protocol,following,eligible",
    [
        (2, "G -1 263 286", False),
        (3, "G -1 263 286", True),
        (3, "G -1 263 115", False),
        (3, "G -125 -239 286", False),
        (3, "G 250 100 286", False),
        (3, "O", False),
        (3, None, False),
    ],
)
def test_lift_only_budgets_a_buffered_and_checked_carry(
    record, protocol, following, eligible
):
    from streamrua.motion import Segment

    row = next(s for s in record["steps"] if s["phase"] == "lift")
    arm = Arm(record["steps"][12], protocol=protocol)
    arm.stream = feed(["G -125 -239 286"] + ([following] if following else []))
    arm.index = 0
    arm.intent = Intent("pick_place", MILK, "basket")
    arm.last = segment = Segment("lift", (-0.125, -0.239, 0.286), 1, 0.028, body=MILK)
    arm.grip = 1
    arm.supersede()
    if not following:
        text = "G -1 263 286"
        arm.stream.push(dict(index=1, text=text, call=parse(text).data()))
    value = arm.reversible_budget(segment, row, 0.015)
    expected = 0.015 + ((0.124**2 + 0.502**2) ** 0.5 if eligible else 0)
    assert value == pytest.approx(expected)
    assert arm.index == 0 and arm.last is segment
    lost = copy.deepcopy(row)
    lost["contacts"][MILK]["grasp"] = False
    assert arm.reversible_budget(segment, lost, 0.015) == 0.015


@pytest.mark.parametrize(
    "following,extra",
    [
        ("G -1 263 115", 0.081),
        ("G -1 262 115", 0.0),
        ("G -1 263 200", 0.0),
        ("G -1 263 85", 0.0),
        ("O", 0.0),
    ],
)
def test_carry_budget_excludes_lowering_below_clearance(record, following, extra):
    row = next(s for s in record["steps"] if s["phase"] == "carry")
    arm = Arm(record["steps"][12])
    arm.grip = 1
    arm.apply(
        Intent("pick_place", MILK, "basket"), row, 1, feed(["G -1 263 286", following])
    )
    arm.supersede()
    assert arm.reversible_budget(arm.plan[0], row, 0.009) == pytest.approx(
        0.009 + extra
    )
    assert arm.source()["index"] == 0


def test_lowering_never_borrows_distance_to_the_support(record):
    from streamrua.motion import Segment

    lower = Segment(
        "lower", (-0.001, 0.263, 0.115), 1, 0.021, body=MILK, destination="basket"
    )
    arm = Arm(record["steps"][12])
    for height, expected in [(0.24, 0.035), (0.205, 0), (0.19, 0)]:
        row = dict(eef=[-0.001, 0.263, height])
        assert arm.reversible_budget(lower, row, height - 0.115) == pytest.approx(
            expected
        )
