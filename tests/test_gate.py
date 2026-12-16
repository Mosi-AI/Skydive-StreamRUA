import copy
import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from streamrua.evidence import Frame, Recorder
from streamrua.motion import Intent
from streamrua.physics import DOWN, JUICE, MILK
from streamrua.pool import Dispatch
from streamrua.runtime import MAX_AGE_NS
from streamrua.scenarios import Receiver


def request(gate, text="换成牛奶。"):
    gate.submit(text)
    return gate.dispatcher.offers[-1]


def test_new_request_only_changes_requested(gate, decision):
    old = gate.motion.plan
    j = request(gate)
    assert (gate.active, gate.requested, gate.pending) == (1, 2, None)
    assert (
        gate.motion.plan is old
        and gate.motion.target == JUICE
        and gate.motion.join is None
    )
    gate.deliver(decision(j))
    assert gate.active == 1 and gate.motion.plan is old
    with gate.cv:
        gate.handover()
    assert gate.active == 2 and gate.motion.target == MILK and gate.motion.join
    assert gate.motion.join.meta["start"][0] == gate.frame.row["eef"]
    assert gate.motion.join.meta["start"][1] == gate.frame.row["velocity"]


def test_superseded_between_receipt_and_first_step(gate, decision):
    old = gate.motion.plan
    a = request(gate)
    gate.deliver(decision(a))
    b = request(gate, "还是拿橙汁")
    assert gate.pending is None
    gate.deliver(a)
    assert gate.pending is None
    gate.deliver(decision(b, "2"))
    gate.handover()
    assert gate.active == 3 and gate.motion.plan is old
    assert [e["reason"] for e in gate.log.data if e["event"] == "discard"] == [
        "superseded_before_commit",
        "stale_version",
    ]


def test_reordered_receipts_cannot_take_control(gate, decision):
    receiver = Receiver(
        gate,
        dict(hold_result_version=2, release_after_decision_version=3, timeout_ms=5000),
    )
    try:
        a = request(gate)
        with gate.cv:
            receiver.receive(decision(a))
        assert gate.pending is None
        b = request(gate, "还是拿橙汁")
        with gate.cv:
            receiver.receive(decision(b, "2"))
            gate.handover()
        assert gate.active == 3 and gate.motion.target == JUICE
        assert [e["version"] for e in gate.log.data if e["event"] == "receipt"] == [
            3,
            2,
        ]
    finally:
        receiver.close()


def test_stale_frame_requests_a_new_view(gate, decision):
    j = request(gate)
    gate.deliver(decision(j))
    previous = gate.frame
    gate.frame = copy.deepcopy(previous.row)
    gate.frame = Frame(dict(gate.frame, step=46), previous.proposals, Future())
    previous.row["end_ns"] -= MAX_AGE_NS + 1
    gate.handover()
    assert gate.pending is None and gate.active == 1
    assert gate.dispatcher.offers[-1].step == 46
    assert gate.log.data[-1]["reason"] == "expired"


def test_grip_change_between_exposure_and_validation(gate, decision):
    j = request(gate)
    gate.deliver(decision(j))
    next_row = copy.deepcopy(gate.frame.row)
    next_row["contacts"][JUICE].update(left_pad=True, right_pad=True, grasp=True)
    gate.frame = Frame(next_row, gate.frame.proposals, Future())
    gate.handover()
    assert gate.active == 1 and gate.pending is None
    assert gate.log.data[-1]["reason"] == "changed_precondition"


@pytest.mark.parametrize("fault", ["nan", "mismatch", "invented", "proposals"])
def test_unsafe_model_output_never_becomes_owner(gate, decision, fault):
    j = decision(request(gate))
    if fault == "nan":
        j.reply["logits"]["2"] = float("nan")
    if fault == "mismatch":
        j.reply["selected"] = "2"
    if fault == "invented":
        j.reply["logits"]["9"] = 12
        j.reply["tools"]["9"] = "unavailable"
        j.reply["selected"] = "9"
    if fault == "proposals":
        j.frame.proposals[0]["body"] = "unknown"
    gate.deliver(j)
    with pytest.raises(ValueError):
        gate.handover()
    assert gate.active == 1 and gate.motion.target == JUICE


def test_low_margin_is_an_explicit_question(gate, decision):
    gate.deliver(decision(request(gate), margin=1.49))
    gate.handover()
    assert gate.motion.phase == "clarifying" and gate.active == 2
    assert any(x["event"] == "offer" for x in gate.log.data)


def test_pause_preempts_late_foreground(gate, decision):
    j = request(gate)
    gate.submit("Pause", pause=True)
    gate.deliver(decision(j))
    gate.handover()
    assert gate.active == 3 and gate.motion.phase == "paused"
    gate.motion.apply(Intent("resume"), gate.frame.row, 4)
    assert gate.motion.target == JUICE and gate.motion.phase == "approach"


def test_delayed_microphone_start_cannot_overtake_a_typed_edit(gate):
    request(gate, "还是拿橙汁")
    with pytest.raises(ValueError):
        gate.begin_audio("late", expected=1)
    assert gate.spoken is None and "late" not in gate.seen
    gate.begin_audio("fresh", expected=2)
    assert gate.spoken == ("fresh", 2)
    gate.transcript("late", "换成牛奶", True)
    assert gate.requested == 2 and gate.spoken == ("fresh", 2)


def test_voice_is_versioned_and_partial_never_moves(gate):
    gate.begin_audio("abc")
    gate.transcript("abc", "牛奶", False)
    assert (
        gate.requested == 1 and gate.subtitle == "牛奶" and not gate.dispatcher.offers
    )
    request(gate, "还是拿橙汁")
    gate.transcript("abc", "牛奶", True)
    gate.transcript("abc", "牛奶", True)
    assert (
        gate.requested == 2 and gate.spoken is None and len(gate.dispatcher.offers) == 1
    )
    with pytest.raises(ValueError):
        gate.begin_audio("abc")
    gate.begin_audio("two")
    gate.transcript("two", "牛奶", True)
    gate.transcript("two", "牛奶", True)
    assert gate.requested == 3 and len(gate.dispatcher.offers) == 2


def test_observer_conflict_and_newer_confirmation(gate, decision):
    old = gate.enqueue("observe", gate.frame)
    j = gate.enqueue("observe", gate.frame)
    gate.deliver(decision(j, "1"))
    assert gate.review and gate.pending is None
    gate.deliver(decision(old, "2"))
    assert gate.review
    newer = gate.enqueue("observe", gate.frame)
    gate.deliver(decision(newer, "2"))
    assert not gate.review and gate.motion.target == JUICE and gate.active == 1


def test_coalescing_keeps_latest_foreground(gate):
    d = Dispatch(gate, SimpleNamespace(workers=[]))
    d.count = 4
    gate.dispatcher = d
    with gate.cv:
        gate.enqueue("observe", gate.frame)
        gate.submit("牛奶")
        gate.submit("还是橙汁")
        assert not d.bg
        j = d.take(2)
        assert j.version == 3 and j.kind == "command" and not d.fg
        gate.submit("改拿牛奶")
        assert d.take(3).version == 4
    d.close()


def test_ready_image_does_not_need_the_physics_lock(gate, decision):
    job = request(gate)
    d = Dispatch(gate, SimpleNamespace(workers=[]))
    with ThreadPoolExecutor(1) as executor:
        with gate.cv:
            started = executor.submit(d.forward_allowed, job, 2)
            assert started.result(timeout=2)
            gate.submit("改回橙汁")
    gate.deliver(decision(job))
    assert gate.active == 1 and gate.requested == 3 and gate.pending is None
    assert gate.log.data[-1]["reason"] == "stale_version"


def test_cancelled_render_never_starts_a_new_forward(gate):
    d = Dispatch(gate, SimpleNamespace(workers=[]))
    j = request(gate)
    newer = request(gate, "改回橙汁")
    d.front_busy = True
    assert not d.forward_allowed(j, 2)
    assert not d.front_busy
    assert gate.log.data[-1]["event"] == "dropped_before_forward"
    assert d.forward_allowed(newer, 2)
    d.close()
    assert not d.forward_allowed(newer, 2)


def test_request_while_env_step_runs_is_seen_at_next_boundary(gate, record):
    entered, finish, blocked = threading.Event(), threading.Event(), threading.Event()

    def step(action):
        entered.set()
        assert finish.wait(3)

    current = record["steps"][46]

    def state():
        return {
            k: current[k]
            for k in ("eef", "step", "contacts", "objects", "state_sha256")
        }

    sim = SimpleNamespace(data=SimpleNamespace(get_site_xmat=lambda _: DOWN))
    world = SimpleNamespace(
        ee=np.array(gate.frame.row["eef"]), step=step, state=state, sim=sim
    )
    rec = SimpleNamespace(capture=lambda _, r: Frame(r, gate.frame.proposals, Future()))

    def submit():
        blocked.set()
        gate.submit("换成牛奶。")

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(gate.tick, world, rec)
        try:
            assert entered.wait(2)
            second = pool.submit(submit)
            assert blocked.wait(2) and not second.done()
        finally:
            finish.set()
        assert first.result(timeout=3)["version"] == 1
        second.result(timeout=3)
    assert gate.active == 1 and gate.requested == 2 and gate.commands[-1]["step"] == 46
    assert gate.dispatcher.offers[-1].frame is gate.frame


def test_slow_encoder_does_not_block_capture(gate):
    ready, unblock = threading.Event(), threading.Event()

    def encode(frame, display):
        ready.set()
        assert unblock.wait(3)

    rec = Recorder.__new__(Recorder)
    rec.jobs = queue.SimpleQueue()
    rec.free = queue.SimpleQueue()
    rec.written = rec.peak = 0
    rec.futures = []
    rec.display = None
    rec.write = encode
    world = SimpleNamespace(scene=lambda x: object(), candidates=list)
    with ThreadPoolExecutor(1) as pool:
        rec.io = pool
        try:
            a = rec.capture(world, {"step": 0})
            assert ready.wait(2)
            b = rec.capture(world, {"step": 1})
            assert a is not b and not a.image.done() and not b.image.done()
            assert rec.jobs.qsize() == 2 and rec.peak == 2
            gate.submit("换成牛奶。")
            assert gate.requested == 2 and not rec.futures[0].done()
        finally:
            unblock.set()
        for future in rec.futures:
            future.result(timeout=2)


def test_incorrect_browser_base_version_does_not_overwrite(gate):
    with pytest.raises(ValueError):
        gate.submit("换牛奶", expected=0)
    with pytest.raises(ValueError):
        gate.submit("     ")
    assert gate.requested == 1 and gate.active == 1 and not gate.dispatcher.offers


class SignalledInbox(queue.SimpleQueue):
    """Know when a producer has queued input without depending on thread timing."""

    def __init__(self):
        super().__init__()
        self.arrived = threading.Event()

    def put(self, value):
        super().put(value)
        self.arrived.set()


def test_control_cannot_pass_already_arrived_edit(gate, decision):
    # Force the control thread to retain the lock across two boundaries.
    # This used to commit v2 even though v3 had already arrived.
    old = request(gate)
    gate.deliver(decision(old))
    gate.inbox = SignalledInbox()
    with ThreadPoolExecutor(1) as executor:
        with gate.cv:
            edit = executor.submit(gate.submit, "还是橙汁")
            assert gate.inbox.arrived.wait(2)
            assert not edit.done()
            gate.handover()
            assert (gate.requested, gate.active, gate.pending) == (3, 1, None)
            assert gate.commands[-1]["text"] == "还是橙汁"
        assert edit.result(2) == 3
    assert gate.inbox.empty()
    assert len(gate.commands) == 2


def test_forward_notice_served_by_control_without_lock_handoff(gate):
    from streamrua.scenarios import Script

    request(gate)
    gate.inbox = SignalledInbox()
    script = Script(
        gate, [{"when": "inference_started", "version": 2, "text": "还是橙汁"}]
    )
    with ThreadPoolExecutor(1) as executor:
        with gate.cv:
            notice = executor.submit(script.started, 2)
            assert gate.inbox.arrived.wait(2)
            assert gate.requested == 2
            gate.handover()
            assert gate.requested == 3 and gate.active == 1
            assert gate.commands[-1]["step"] == gate.step
        notice.result(2)
    script.started(2)
    assert gate.requested == 3 and script.index == 1


def test_bad_queued_edit_only_raises_on_its_sender(gate):
    gate.inbox = SignalledInbox()
    with ThreadPoolExecutor(2) as executor:
        with gate.cv:
            bad = executor.submit(gate.submit, "", "web", 0)
            assert gate.inbox.arrived.wait(2)
            gate.inbox.arrived.clear()
            good = executor.submit(gate.submit, "改拿牛奶", "web", 1)
            assert gate.inbox.arrived.wait(2)
            gate.handover()
            assert gate.requested == 2
        with pytest.raises(ValueError):
            bad.result(2)
        assert good.result(2) == 2
    assert gate.active == 1 and gate.error is None


def test_pause_arriving_before_a_web_ack_preserves_priority(gate, decision):
    assert gate.submit("换成牛奶。", "web", expected=1) == 2
    job = gate.dispatcher.offers[-1]
    assert gate.submit("Pause", "web", expected=1, pause=True) == 3
    gate.handover()
    assert gate.active == 3 and gate.motion.phase == "paused"
    gate.deliver(decision(job))
    assert gate.pending is None and gate.active == 3
    with pytest.raises(ValueError):
        gate.submit("Pause", "web", expected=1, pause=True)


@pytest.mark.parametrize("late", [False, True])
def test_pause_supersedes_the_entire_utterance_across_the_commit(gate, late):
    gate.begin_audio("before", 1)
    gate.transcript("before", "换成", False)
    assert gate.submit("Pause", "web", expected=1, pause=True) == 2
    if late:
        gate.handover()
    assert gate.transcript("before", "换成牛奶", True) is None
    assert gate.log.data[-1]["reason"] == "superseded"
    assert not gate.subtitle and not gate.dispatcher.offers
    if not late:
        gate.handover()
    assert gate.active == gate.requested == 2
    gate.begin_audio("after", 2)
    assert gate.transcript("after", "请解除暂停，恢复之前的任务。", True) == 3
    assert gate.dispatcher.offers[-1].paused


def test_delayed_text_cannot_bypass_version_checks(gate):
    gate.submit("选牛奶", "web", expected=1)
    for version, pause in ((1, False), (3, True), (0, True)):
        with pytest.raises(ValueError):
            gate.submit(
                "Pause" if pause else "选橙汁", "web", expected=version, pause=pause
            )
    assert gate.requested == 2
    gate.checkpoint = "Fast-RUA-9B-SFT"
    assert gate.public()["checkpoint"] == "Fast-RUA-9B-SFT"
