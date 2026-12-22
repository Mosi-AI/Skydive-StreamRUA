"""No simulator or cloud calls. Local Sage integration is explicit opt-in."""

import math
import os
import threading
import time
from contextlib import closing
from dataclasses import replace

import pytest

from streamrua.v05.libero.motion import parse
from streamrua.v05.protocol import Action
from streamrua.v05.runtime import jev
from streamrua.v05.runtime.monitor import Exposure, Owner
from streamrua.v05.runtime.parallel import approach_conflict, displacement
from streamrua.v05.runtime.physical import Grasp, Physical
from streamrua.v05.runtime.risk import GAP_NS, TAU_NS, Risk

OWNER = Owner("offline", 7, 8, 6, 24, 3, "motion", "prior_load")


def test_risk_uses_exposure_clock_and_hysteresis_without_duplicate_votes():
    risk = Risk()
    risk.reset(OWNER)
    first = risk.update(OWNER, "slip", 1, 10, vision=1, grip=0)
    assert first.level == "watch" and first.filtered == pytest.approx(0.7)
    for k, step, ns in [(OWNER, 1, 11), (OWNER, 2, 9), (replace(OWNER, epoch=9), 2, 11)]:
        assert risk.update(k, "slip", step, ns, vision=1, grip=1) is None
    assert risk.update(OWNER, "slip", 2, 11, vision=None) is None
    assert risk.traces["slip"] is first
    second = risk.update(OWNER, "slip", 3, 10 + TAU_NS, vision=1, grip=1)
    assert second.level == "protect" and second.streak == 2
    assert second.filtered == pytest.approx(1 - 0.3 / math.e)
    lower = risk.update(OWNER, "slip", 4, 10 + 2 * TAU_NS, vision=0, grip=0)
    assert 0.3 < lower.filtered < 0.65 and lower.level == "protect"
    clear = risk.update(OWNER, "slip", 5, 10 + 3 * TAU_NS, vision=0, grip=0)
    assert clear.level == "clear" and not clear.streak
    later = risk.update(OWNER, "slip", 6, 11 + 3 * TAU_NS + GAP_NS, vision=1, grip=1)
    assert later.level == "watch" and later.filtered == 1
    risk.reset(replace(OWNER, index=4))
    assert not risk.traces
    with pytest.raises(ValueError, match="risk"):
        risk.update(risk.owner, "slip", 7, 12, vision=math.nan)


def test_unrelated_motion_and_ambiguous_surfaces_are_not_evidence():
    def shift(z, dx, dy):
        return (300, 110, dx, dy, z)

    obj = shift(58, 25, 40)
    view = Exposure(None, 12, 80, 221, ((341, 110, 26, 42, 60),))
    changed = displacement((obj,), view)
    assert changed == ((300, 110), (341, 110))
    assert displacement((obj,), replace(view, gap_mm=24)) is None
    assert (
        displacement((obj,), replace(view, surfaces=(*view.surfaces, (299, 151, 25, 40, 58))))
        is None
    )
    assert displacement((obj,), replace(view, surfaces=(*view.surfaces, obj))) is None
    safe = parse("MOVE 455 -33 200 90 0 0 40 100")
    unrelated = Action(11, 4, 0, "GUARD MOVE", safe)
    assert not approach_conflict(changed, None, [unrelated])
    assert approach_conflict(changed, None, []) is None
    direct = replace(unrelated, move=replace(safe, x=300, y=110))
    assert approach_conflict(changed, None, [direct]) == 1
    assert approach_conflict(changed, unrelated, [direct]) == 0


def context(text):
    hand = Physical(
        77, (412, 22, 192), 44, 12, "carrying", Grasp("茶盒", (6, 24, 2), (412, 22, 117)), None
    )
    return jev.Context(
        9,
        replace(OWNER, transition=hand.transition("茶盒")),
        time.monotonic_ns(),
        text,
        "茶盒",
        "帮我拿茶盒",
        ("v6/24/2 GUARD MOVE 412 22 117 90 0 0 20 12",),
        hand,
        True,
        False,
    )


def answer(c, label, reference="CURRENT", p=0.94):
    def distribution(options, key):
        return {
            "decision": key,
            "probabilities": {k: p if key == k else (1 - p) / (len(options) - 1) for k in options},
        }

    refs = jev.references(c.text)
    first = last = reference
    if reference in c.text:
        n = c.text.index(reference)
        first, last = f"P{n}", f"P{n + len(reference) - 1}"
    return {
        "intent": distribution(jev.INTENTS, label),
        "scope": distribution(
            jev.SCOPE, "CURRENT" if reference in ("CURRENT", c.prior_goal) else "NEW"
        ),
        "first": distribution(refs, first),
        "last": distribution(refs, last),
    }


@pytest.mark.parametrize(
    "label,ref,kind,choice",
    [
        ("QUESTION", "NONE", "progress", "KEEP"),
        ("KEEP", "CURRENT", "task", "KEEP"),
        ("APPEND", "CURRENT", "task", "APPEND"),
        ("REPLACE", "玻璃瓶", "task", "REPLACE"),
        ("HOLD", "NONE", "pause", "HOLD"),
        ("CLARIFY", "NONE", "clarify", "HOLD"),
    ],
)
def test_same_utterance_follows_model_interpretation(label, ref, kind, choice):
    c = context("玻璃瓶")
    d = jev.decide(c, lambda c: answer(c, label, ref))
    assert (
        d.intent == kind and d.choice == choice and d.reject_reason(c.key, c.turn, d.received) == ""
    )
    assert d.target == ("玻璃瓶" if ref == "玻璃瓶" else "茶盒")
    assert d.reject_reason(replace(c.key, version=42), c.turn, d.received) == "owner_changed"
    assert d.reject_reason(c.key, c.turn + 1, d.received) == "owner_changed"
    assert d.reject_reason(c.key, c.turn, d.received + jev.MAX_AGE_NS + 1) == "expired"


def test_local_sage_abstains_on_bad_data_timeouts_and_incomplete_references():
    c = context("换成玻璃瓶")

    def failed(_):
        raise TimeoutError("do not log headers")

    for provider in [
        failed,
        lambda _: None,
        lambda c: answer(c, "HACK"),
        lambda c: answer(c, "KEEP", p=math.nan),
        lambda c: answer(c, "REPLACE", "外部物品"),
        lambda _: {"decision": "REPLACE", "probabilities": {}},
    ]:
        d = jev.decide(c, provider)
        assert (
            d.reject_reason(c.key, c.turn, d.received) == "unavailable" and "headers" not in d.error
        )
    low = jev.decide(c, lambda c: answer(c, "REPLACE", "玻璃瓶", 0.35))
    assert low.reject_reason(c.key, c.turn, low.received) == "low_confidence"
    d = jev.decide(c, lambda c: answer(c, "REPLACE", "NONE"))
    assert d.reject_reason(c.key, c.turn, d.received) == "unresolved_reference"
    assert len(jev.references("ABCD")) == 6
    assert jev.resolve("ABCD", "", ("P2", "P1")) == ""
    assert jev.resolve("ABCD", "", ("CURRENT", "P1")) == ""
    assert jev.resolve("ABCD", "", ("P1", "P3")) == "BCD"
    with pytest.raises(ValueError):
        jev.references("A" * 129)


@pytest.mark.parametrize(
    "name,scope,accepted",
    [
        ("CURRENT", "CURRENT", True),
        ("CURRENT", "NEW", False),
        ("CURRENT", "NONE", False),
        ("玻璃瓶", "CURRENT", False),
        ("玻璃瓶", "NEW", True),
        ("玻璃瓶", "NONE", False),
    ],
)
def test_scope_must_agree_with_both_references_before_issuing_permission(name, scope, accepted):
    c = context("玻璃瓶")
    packet = answer(c, "APPEND", name)
    packet["scope"] = {
        "decision": scope,
        "probabilities": {k: float(k == scope) for k in jev.SCOPE},
    }
    d = jev.decide(c, lambda _: packet)
    assert (not d.reject_reason(c.key, c.turn, d.received)) == accepted
    weak = {"CURRENT": 0.55, "NEW": 0.40, "NONE": 0.05, "ACTION": 0.0}
    packet["scope"] = {"decision": "CURRENT", "probabilities": weak}
    d = jev.decide(c, lambda _: packet)
    assert d.reject_reason(c.key, c.turn, d.received) == "unresolved_reference"
    del packet["scope"]
    d = jev.decide(c, lambda _: packet)
    assert d.reject_reason(c.key, c.turn, d.received) == "unavailable"


def test_arbiter_never_queues_an_old_turn_behind_a_newer_one():
    wait = threading.Event()
    calls = []

    def reply(c):
        calls.append(c.turn)
        assert wait.wait(2)
        return answer(c, "REPLACE", "茶杯")

    with closing(jev.Arbiter("active", reply)) as arbiter:
        c = context("改拿茶杯")
        try:
            for turn in (5, 6, 7):
                arbiter.offer(replace(c, turn=turn))
            assert arbiter.pending.turn == 7 and arbiter.poll() is None
        finally:
            wait.set()
        arbiter.job.result(timeout=2)
        assert arbiter.poll().context.turn == 5
        arbiter.job.result(timeout=2)
        assert arbiter.poll().context.turn == 7 and calls == [5, 7]


@pytest.mark.skipif(os.environ.get("V05_HANDOFF_JEV") != "1", reason="opt-in loopback Sage")
def test_local_sage_choice_wire():
    # Check the protocol separately from prediction accuracy and calibration.
    for text in ("你拿到了吗", "然后放到架子上", "换成玻璃瓶", "先别放"):
        c = context(text)
        d = jev.decide(c)
        print(
            c.text,
            d.choice,
            round((d.received - d.sent) / 1e6, 1),
            d.reject_reason(c.key, c.turn, d.received),
        )
        assert not d.error and d.choice in jev.CHOICES and len(d.scores) == len(jev.INTENTS)


def test_jev_cli_is_handoff_only_and_independent_of_review(monkeypatch, tmp_path):
    import sys

    from streamrua.v05 import __main__ as cli
    from streamrua.v05.libero.handoff import runtime

    # Exercise only the parser. No ticket, service or simulator is created.
    seen = []
    monkeypatch.setenv("V05_REGISTRY", str(tmp_path))
    monkeypatch.setattr(runtime, "record", lambda registry, **opts: seen.append(opts))
    for args in (
        [],
        ["--monitor", "off", "--jev", "active", "--reply", "off"],
        ["--jev", "shadow", "--luna-fast", "--reply-gate", "off"],
    ):
        monkeypatch.setattr(sys, "argv", ["ignored", "demo", "handoff", *args])
        cli.main()
    assert [(a["monitor"], a["jev"], a["luna_fast"]) for a in seen] == [
        ("active", "active", False),
        ("off", "active", False),
        ("active", "shadow", True),
    ]
    assert [a["reply"] for a in seen] == ["luna", "off", "luna"]
    assert [a["reply_gate"] for a in seen] == ["jev", "jev", "off"]
    monkeypatch.setattr(sys, "argv", ["ignored", "demo", "juice", "--reply-gate", "jev"])
    with pytest.raises(SystemExit, match="2"):
        cli.main()
    monkeypatch.setattr(sys, "argv", ["ignored", "demo", "juice", "--jev", "shadow"])
    with pytest.raises(SystemExit, match="2"):
        cli.main()
    monkeypatch.setattr(sys, "argv", ["ignored", "demo", "juice", "--reply", "luna"])
    with pytest.raises(SystemExit, match="2"):
        cli.main()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "identity,execution,verdict",
    [
        ("CONSISTENT", "DEVIATION", "DEVIATION"),
        ("CONFLICT", "CONSISTENT", "CONFLICT"),
        ("CONSISTENT", "CONSISTENT", "CONSISTENT"),
    ],
)
def test_local_visual_probe_cannot_hide_an_execution_fault_or_cast_two_votes(
    tmp_path, monkeypatch, identity, execution, verdict
):
    from pathlib import Path

    from streamrua.v05.evidence import Payload

    (tmp_path / "images").mkdir()
    monkeypatch.setenv("V05_JEV_HOME", str(tmp_path))
    calls = []

    def provider(state, questions, *, images):
        calls.append(tuple(questions))
        assert state == "motion evidence"
        assert len(images) == 1 and not Path(images[0]).is_absolute()
        assert (tmp_path / "images" / images[0]).read_bytes() == b"two exposures"
        assert "水壶" in questions["identity"]["instructions"]
        check = questions["execution"]["instructions"]
        assert "最新用户意图" in check and "两次" in check and "UNKNOWN" in check
        result = {}
        for k, v in (("identity", identity), ("execution", execution)):
            result[k] = {
                "decision": v,
                "probabilities": {c: float(c == v) for c in jev.VISUAL_CHOICES},
            }
        return result

    monkeypatch.setattr(jev, "_ask", provider)
    viewer = jev.VisualReviewer()
    actual = viewer.review(
        1, "motion evidence", Payload(b"two exposures", 0), threading.Event(), expected="水壶"
    )
    assert actual == verdict and viewer.scores[actual] == 1
    assert calls == [("identity", "execution")] and not list((tmp_path / "images").iterdir())
    assert len(viewer.assessments) == 2
    with pytest.raises(ValueError, match="Incomplete"):
        jev.visual_evidence({"identity": viewer.assessments["identity"]}, held=True)
