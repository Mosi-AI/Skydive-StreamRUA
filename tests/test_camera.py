"""CPU-only unit, provenance, and loopback tests for RGB-D control."""

from concurrent.futures import Future
from contextlib import closing
from copy import deepcopy
from http.client import HTTPConnection
from io import StringIO
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from streamrua.camera import policy
from streamrua.camera.__main__ import options
from streamrua.camera.audit import load_public, streams
from streamrua.camera.control import Drive, Refused, parse, target
from streamrua.camera.pool import roles, preference
from streamrua.camera.sensors import Exposure, observation, catalog, regions
from streamrua.camera.session import Inbox, Reply, Session
from streamrua.camera.worker import Exchange, Lines
from streamrua.live import Server
from tools.camera_report import stats, timing
from tools.check_camera import score, RECORDINGS, MISSES


class Log:
    def __init__(self):
        self.events = []

    def event(self, event, **fields):
        self.events.append((event, fields))


@pytest.fixture(scope="module")
def fast():
    return load_public("fast")


@pytest.mark.parametrize("code", RECORDINGS)
def test_all_camera_paths(code):
    result = score(load_public(code))
    assert result["passed"] == (code not in MISSES)


def test_real_motion_during_edit(fast):
    t = timing(fast)
    r = t["revision"]
    assert (r["frame"], r["worker_step"], t["old_steps"]) == (146, 150, 13)
    assert (
        0
        < r["prepared_ns"]
        < r["dispatch_ns"]
        < r["visual_ns"]
        < r["decoded_ns"]
        < r["received_ns"]
    )
    assert r["received_ns"] < r["start_ns"] < r["done_ns"] and not t["stale"]
    assert 653_000_000 < r["start_ns"] < 654_000_000
    assert stats([int(1e6) * i for i in range(1, 21)]) == dict(
        n=20, p50=10, p95=19, maximum=20
    )


@pytest.mark.parametrize(
    "change",
    [
        "command",
        "pose",
        "motion",
        "time",
        "line",
        "input",
        "review",
        "late",
        "discard",
        "handover",
        "pts",
        "old",
        "extra",
    ],
)
def test_forged_trace_rejected(fast, change):
    d = deepcopy(fast)

    def get(event=None, kind=None):
        return next(
            r
            for r in d["events"]
            if (event is None or r["event"] == event)
            and (kind is None or r.get("kind") == kind)
        )

    if change == "command":
        get("request")["text"] = "forged"
    elif change == "pose":
        d["steps"][4]["control"]["setpoint"][1] += 0.01
    elif change == "motion":
        get(kind="motion")["ids"][1] += 1
    elif change == "time":
        get(kind="call")["decoded_ns"] += 123
    elif change == "line":
        get(kind="call")["line"] = "MOVE T 203"
    elif change == "input":
        get(kind="vision")["prompt"] += "correct location"
    elif change == "review":
        get("check")["agree"] = False
    elif change == "late":
        get(kind="vision")["late"] = True
    elif change == "discard":
        d["events"].remove(get("discard"))
    elif change == "handover":
        get("commit")["after_step"] += 1
    elif change == "pts":
        d["times"][13] += 1
    elif change == "old":
        d["steps"][160 - 12]["version"] = 1
    elif change == "extra":
        get("dispatch")["body_pose"] = [0, 1, 2]
    with pytest.raises(ValueError):
        score(d)


def test_visual_only_inference(fast):
    jobs, commits = streams(fast, strict=True)
    j = jobs[commits[160]["seq"]]
    assert j["hand"] == "G"
    assert "Previous user request: 把橙汁放进篮子里。" in j["vision"]["prompt"]
    assert "User: 换成牛奶。" in j["vision"]["prompt"]
    assert "Holding G, goal D A:" in j["motion"]["prompt"]
    assert j["vision"]["grid"] == [[1, 46, 40]]
    assert j["motion"]["grid"] is None and j["lines"][0]["line"] == "MOVE G 270"
    assert len(fast["steps"][1]["control"]["action"]) == 7
    assert all(
        not r["lines"] and not r["motion"]
        for r in jobs.values()
        if r["task"] == "check"
    )
    for e in (j["vision"], j["motion"]):
        for forbidden in ("milk_1", "orange_juice_1", "basket_1", "150.1", "30.4"):
            assert forbidden not in e["prompt"]


def test_deproject_without_simulator():
    color = np.zeros((480, 640, 3), np.uint8)
    depth = np.ones((480, 640))
    depth[200:240, 180:220] = 0.9
    depth[225:270, 375:415] = 0.87
    shot = Exposure(color, depth, np.array([0.0, 0.0, 1.0]), np.eye(3), 500.0)
    book = regions(shot, 1)
    assert len(book) == 2
    assert sorted(r["center"][2] for r in book.values()) == [100, 130]
    im = Image.fromarray(color)
    tile = catalog(im, book)
    assert observation(im, tile).size == (640, 608)
    depth[201, 200] = np.nan
    with pytest.raises(ValueError, match="calibration"):
        shot.cloud()


def test_control_is_address_and_height():
    book = {"A": {"center": [51, 31, 900]}, "B": {"center": [450, 31, 90]}}
    assert np.allclose(target(book, parse("MOVE A 107", book)), [0.051, 0.031, 0.107])
    for line in [
        "MOVE B 50",
        "MOVE C 270",
        "MOVE A -120",
        "MOVE A 104; OPEN",
        "CLICK",
        "MOVE 2 230",
    ]:
        with pytest.raises(Refused):
            parse(line, book)
    with pytest.raises(Refused, match="workspace"):
        target(book, parse("MOVE B 120", book))


def test_bad_handover_keeps_current_call():
    book = {"A": {"center": [10, 0, 109]}, "B": {"center": [200, 0, 101]}}
    ctrl = Drive(book)
    row = {"eef": [0.01, 0, 0.12]}
    ctrl.handover(1, "MOVE A 271", row)
    old = ctrl.call
    for version, line in [
        (1, "MOVE A 272"),
        (2, "MOVE B 252"),
        (2, "OPEN"),
        (2, "END"),
    ]:
        with pytest.raises(Refused):
            ctrl.handover(version, line, row)
        assert ctrl.call is old and ctrl.owner == 1
    ctrl.handover(2, "MOVE A 271", row)
    assert ctrl.owner == 2 and ctrl.index == 0


def test_gripper_requires_support_and_no_pending_revision():
    ctrl = Drive({"G": {"center": [10, 0, 135]}})
    row = dict(
        eef=[0.01, 0, 0.10], wrench=[0, 0, 0], width=0.043, rotation=np.eye(3).tolist()
    )
    ctrl.handover(1, "MOVE G 100", row)
    for _ in range(4):
        ctrl.observe(row)
    ctrl.accept("CLOSE", row)
    with pytest.raises(Refused, match="Pending revision"):
        ctrl.command(row, pending=True)
    with pytest.raises(Refused, match="transition"):
        ctrl.handover(2, "MOVE G 110", row)
    for _ in range(14):
        ctrl.observe(row)
    assert ctrl.hand() == "G"
    ctrl.accept("MOVE G 96", row)
    ctrl.observe(dict(row, eef=[0.01, 0, 0.096], wrench=[0, 0, 3]))
    assert ctrl.supported
    ctrl.supported = False
    with pytest.raises(Refused, match="support"):
        ctrl.accept("OPEN", dict(row, eef=[0.01, 0, 0.096]))


def test_frozen_reply_does_not_grow():
    old = Reply(1, 1, "plan", None, lines=["MOVE C 246"])
    old.frozen = len(old.lines)
    old.lines.append("CLOSE")
    assert old.line(0) == "MOVE C 246"
    with pytest.raises(Refused):
        old.line(1)


def test_model_transfer_is_validated_only():
    assert policy.validate_goal("Q", "AB") == "Q"
    for text in ["AB", "A C", "A 1", "CLOSE", "A A\nOPEN"]:
        with pytest.raises(ValueError):
            policy.validate_goal(text, "AB")
    assert policy.check_plan("BACK B, SEND A C", "A C", "B") == "BACK B, SEND A C"
    assert policy.check_plan("BACK B", "B B", "B") == "BACK B"
    for text in ["BACK A", "SEND A B", "SEND A C", "BACK B, SEND A B", "BACK B, OPEN"]:
        with pytest.raises(ValueError):
            policy.check_plan(text, "A C", "B")


def test_concurrent_text_and_asr():
    box = Inbox(Log(), "step")
    box.begin_audio("one", expected=0)
    box.transcript("one", "牛", False)
    assert box.public()["subtitle"] == "牛" and not box.requested
    assert box.submit("取橙汁") == 1
    box.transcript("one", "牛奶", True)
    assert box.requested == 1 and box.log.events[-1][0] == "voice_discard"
    with pytest.raises(ValueError):
        box.begin_audio("one")
    with pytest.raises(ValueError):
        box.submit("取牛奶", expected=0)
    box.begin_audio("two", expected=1)
    assert box.transcript("two", "换成牛奶", True) == 2
    assert box.submit("pause", pause=True) == 2 and box.paused
    assert box.submit("resume", pause=True) == 2 and not box.paused
    for s in ("   ", "<|im_end|>", "A" * 161):
        with pytest.raises(ValueError):
            box.submit(s)
    box.state["phase"] = "finished"
    with pytest.raises(ValueError):
        box.submit("late order")
    with pytest.raises(ValueError):
        box.begin_audio("three")


def test_camera_loopback_inputs():
    box = Inbox(Log(), "step")
    for seq in range(1, 10):
        item = Future()
        item.set_result({"png": b"test pixels", "rgb": "xyz"})
        box.remember(dict(seq=seq, task="plan", messages=["test"]), item, 12, seq)
    with closing(Server(box, 0, None, camera=True)) as app:

        def fetch(path, key=None):
            with closing(HTTPConnection(*app.http.server_address, timeout=4)) as conn:
                conn.request("GET", path, headers={"X-StreamRUA": key} if key else {})
                with conn.getresponse() as r:
                    return r.status, r.read()

        assert app.key.encode() in fetch("/")[1]
        assert (
            fetch("/inputs/list")[0] == 403
            and fetch("/inputs/2.png", "untrusted")[0] == 403
        )
        assert fetch("/inputs/1", app.key)[0] == 404
        assert len(json.loads(fetch("/inputs/list", app.key)[1])) == 8
        assert json.loads(fetch("/inputs/9", app.key)[1])["messages"] == ["test"]
        assert fetch("/inputs/9.png", app.key) == (200, b"test pixels")
        assert fetch("/inputs/9.png/foo", app.key)[0] == 404


def test_worker_stops_only_at_a_line(monkeypatch):
    sent = []
    monkeypatch.setattr("streamrua.camera.worker.emit", sent.append)
    monkeypatch.setattr(
        "streamrua.camera.worker.sys.stdin", StringIO('{"seq":4,"stop":true}\n')
    )
    exchange = Exchange(dict(seq=4, cooperative=True))
    tok = SimpleNamespace(decode=lambda ids, **kw: "".join(chr(i) for i in ids))
    lines = Lines(tok, lambda result: exchange(dict(kind="call", **result)))
    for i, ch in enumerate("MOVE F 240"):
        assert not lines.token(ord(ch), i)
    assert lines.token(10, 10)
    lines.end()
    assert len(sent) == 1 and sent[0]["seq"] == 4 and sent[0]["line"] == "MOVE F 240"
    assert sent[0]["tokens"] == 11 and sent[0]["decoded_ns"] == 10


def test_ack_is_version_only(monkeypatch):
    monkeypatch.setattr("streamrua.camera.worker.emit", lambda item: None)
    for invalid in [
        '{"seq":1,"stop":true}',
        '{"seq":2,"stop":1}',
        '{"seq":2,"stop":false,"goal":"D A"}',
    ]:
        monkeypatch.setattr("streamrua.camera.worker.sys.stdin", StringIO(invalid))
        with pytest.raises(ValueError):
            Exchange(dict(seq=2, cooperative=True))(dict(kind="vision"))
    box = Inbox(Log(), "wall")
    session = Session.__new__(Session)
    session.gate = box
    session.preempt = True
    box.submit("first")
    check = session.cancel(1)
    assert not check()
    box.submit("second")
    assert check()


def test_replica_selection():
    assert roles(4, False) == ["check", "check", "full", "full"]
    assert roles(4, True) == ["decide", "act", "check", "decide"]
    assert "check" not in preference("plan")
    assert options(["go", "--gpus", "4", "--clock", "wall"]).parallel_camera
    for args in [
        ["go", "--clock", "wall"],
        ["go", "--preempt"],
        ["go", "--turn", "1", "too early"],
        ["go", "--gpus", "1", "--vision", "9b", "--clock", "wall"],
    ]:
        with pytest.raises(SystemExit):
            options(args)


def test_early_text_uses_one_exposure_after_the_same_resolution(monkeypatch):
    from io import BytesIO
    from streamrua.camera.pool import Process

    packet = dict(seq=4, early_text=True)
    image = Future()
    pipe = BytesIO()
    fake = SimpleNamespace(p=SimpleNamespace(stdin=pipe))
    replies = iter([dict(seq=4, kind=k) for k in ("resolve", "vision", "complete")])
    fake.read = lambda types: next(replies)
    stream = Process.request(fake, packet, exposure=image)
    assert next(stream)["kind"] == "resolve"
    assert not image.done() and json.loads(pipe.getvalue()) == packet
    image.set_result({"rgb": "image-digest", "png": b"hello"})
    assert next(stream)["kind"] == "vision"
    ack = pipe.getvalue().decode().splitlines()[1]
    monkeypatch.setattr("streamrua.camera.worker.emit", lambda item: None)
    monkeypatch.setattr("streamrua.camera.worker.sys.stdin", StringIO(ack))
    assert not Exchange(packet)(dict(kind="resolve"))
    assert packet["rgb"] == "image-digest" and packet["png"] == "aGVsbG8="
    assert [r["kind"] for r in stream] == ["complete"]


def test_early_text_respects_preemption_and_rejects_an_injected_answer(monkeypatch):
    monkeypatch.setattr("streamrua.camera.worker.emit", lambda item: None)
    packet = dict(seq=7, early_text=True, cooperative=True)
    for bad in [
        {"seq": 7, "stop": False, "png": "hi", "goal": "A B"},
        {"seq": 8, "stop": False, "png": "hi", "rgb": "hash"},
        {"seq": 7, "stop": False, "missing": True},
    ]:
        monkeypatch.setattr(
            "streamrua.camera.worker.sys.stdin", StringIO(json.dumps(bad))
        )
        with pytest.raises(ValueError):
            Exchange(packet)(dict(kind="resolve"))
    monkeypatch.setattr(
        "streamrua.camera.worker.sys.stdin", StringIO('{"seq":7,"stop":true}')
    )
    assert Exchange(packet)(dict(kind="resolve"))
    assert "png" not in packet
    with pytest.raises(SystemExit):
        options(["hello", "--strategy", "direct", "--early-text"])


def test_late_review_cannot_undo_newer_visual_conflict():
    s = Session.__new__(Session)
    s.log = Log()
    s.gate = Inbox(s.log, "wall")
    s.gate.requested = 1
    s.gate.state["workers"] = {0: {}, 1: {}}
    s.pool = SimpleNamespace(roles=["check", "check"])
    s.jobs = {
        2: Reply(2, 1, "check", None, goal="G A"),
        3: Reply(3, 1, "check", None, goal="D A"),
    }
    s.active = Reply(1, 1, "plan", None, goal="G A")
    s.plant = SimpleNamespace(step=96)
    s.checked_seq = 0
    s.disagreement = False
    for seq in [3, 2]:
        s.arrival(dict(seq=seq, worker=seq - 2, kind="complete", error=None))
        assert s.disagreement and s.checked_seq == 3
    assert [e[1]["ignored"] for e in s.log.events if e[0] == "check"] == [False, True]


@pytest.mark.parametrize(
    "strategy,stages",
    [
        ("direct", ["vision", "motion"]),
        ("resolved", ["resolve", "vision", "motion"]),
        ("planned", ["resolve", "vision", "plan", "motion"]),
    ],
)
def test_dialogue_calls_share_the_selected_image(monkeypatch, strategy, stages):
    from base64 import b64encode
    from io import BytesIO
    from hashlib import sha256
    from streamrua.camera import worker

    frame = Image.new("RGB", (640, 736), (91, 143, 187))
    stream = BytesIO()
    frame.save(stream, format="PNG")
    words = ["先把果汁放进篮子。", "换成牛奶。"]
    text = "把牛奶放进篮子。"
    packet = dict(
        task="plan",
        messages=words,
        letters=list("ABC"),
        hand="C",
        png=b64encode(stream.getvalue()),
        rgb=sha256(frame.tobytes()).hexdigest(),
        strategy=strategy,
    )
    observed = []
    results = []

    def fake_generate(model, processor, prompt, image=None, **kw):
        observed.append(prompt)
        if image is not None:
            assert image.tobytes() == frame.tobytes()
            return {"text": "B A"}
        if prompt.startswith(policy.RESOLVE):
            return {"text": text}
        if prompt.startswith(policy.TRANSFER):
            return {"text": "BACK C, SEND B A"}
        return {"text": "MOVE C 278"}

    monkeypatch.setattr(worker, "generate", fake_generate)
    worker.infer(None, None, packet, results.append)
    assert [r["kind"] for r in results] == stages
    assert observed[stages.index("vision")] == policy.question(
        words if strategy == "direct" else [text], "C"
    )
    assert observed[-1] == (
        policy.planned_motion("BACK C, SEND B A", "C")
        if strategy == "planned"
        else policy.motion("B A", "C")
    )
    assert words == packet["messages"]
    packet["task"] = "check"
    results.clear()
    worker.infer(None, None, packet, results.append)
    assert [r["kind"] for r in results] == stages[: stages.index("vision") + 1]


def test_same_final_words_and_independent_lettering(tmp_path):
    from tools.camera_dialogue import CASES, inputs

    cfg = [inputs(tmp_path, c) for c in CASES]
    assert [q.shuffle for q in cfg] == [34, 34, 97, 97]
    assert all(
        q.early_text
        and q.preempt
        and q.gpus == 4
        and q.clock == "wall"
        and q.turn[1:] == cfg[0].turn[1:]
        for q in cfg
    )
    assert cfg[0].message != cfg[1].message and cfg[0].turn[0] != cfg[1].turn[0]
    assert cfg[1].message == cfg[2].message and cfg[0].message == cfg[3].message
    assert options(["hello", "--engine", "lookup", "--preempt"]).engine == "lookup"


@pytest.mark.parametrize(
    "field",
    ["worker", "latency", "stale", "checks", "variant", "peak", "duplicate", "pilot"],
)
def test_reject_changed_matched_trial(field):
    from tools import scaling_report
    from tools.check_camera import read

    data = read("scaling-4.json")
    scaling_report.audit(data)
    r = data["rows"][0]
    if field == "worker":
        data["workers"][1]["cuda_index"] = data["workers"][0]["cuda_index"]
    if field == "latency":
        r["edits"][-1]["start"] -= 1
    if field == "stale":
        r["edits"][-1]["stale"] = 1
    if field == "checks":
        r["checks"].remove(405)
    if field == "variant":
        r["variant"] = "overlap"
    if field == "peak":
        r["peak"] = 4
    if field == "duplicate":
        r["hashes"] = data["rows"][1]["hashes"]
    if field == "pilot":
        data["schedule"] = "probe"
    with pytest.raises(ValueError):
        scaling_report.audit(data)


def test_film_clock_has_no_early_results_or_early_control(tmp_path):
    from tools.decision_clock import CUES, verify

    d = load_public("relay")
    film = verify(d)
    jobs, _ = streams(d, strict=True)
    frames = film["frames"]
    assert len(frames) == len(range(401, 770)) + 2
    assert len(film["cues"]) == len(CUES)
    assert all(
        x["at"] < y["at"] and x["ns"] <= y["ns"] for x, y in zip(frames, frames[1:])
    )
    source = {r["step"]: r for r in d["steps"]}
    by_key = {
        c["key"]: next(f for f in frames if f["at"] == c["at"]) for c in film["cues"]
    }
    assert [
        by_key[k]["phase"] for k in ["410", "415", "421", "425", "line", "428"]
    ] == [1, 2, 3, 4, 5, 6]
    assert [p["running"] for p in by_key["413"]["lanes"]] == ["vision"] * 3 + [
        "resolve"
    ]
    assert by_key["line"]["step"] == by_key["427"]["step"] == 427
    assert by_key["line"]["move"] == "MOVE A 275"
    assert by_key["line"]["lanes"][3]["lines"] == 1
    assert by_key["428"]["move"] == "MOVE D 270"
    assert by_key["430"]["lanes"][2]["discarded"]
    for f in frames:
        r = source[f["step"]]
        assert f["arm"] == r["version"] and f["move"] == r["control"]["line"]
        for i, p in enumerate(f["lanes"]):
            if not p:
                continue
            job = jobs[p["seq"]]
            assert job["worker"] == i and job["ts"] <= f["ns"]
            assert p["lines"] == sum(z["received_ns"] <= f["ns"] for z in job["lines"])
            if p["stage"] != "motion":
                assert p["answered"] == (job[p["stage"]]["received_ns"] <= f["ns"])
            else:
                assert p["answered"] == bool(p["lines"])
    by_key["line"]["arm"] = 4
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(film))
    with pytest.raises(ValueError, match="Stale decision timeline"):
        verify(d, path)


def test_count_only_independently_verified_scaling_attempts():
    from tools.check_camera import check_scaling, read
    from tools import scaling_report

    assert set(check_scaling()) == {"probe", "1", "4", "route"}
    report = read("scaling-route.json")
    assert {s["passed"] for s in report["summary"].values()} == {6}
    report["rows"][0]["variant"] = "image"
    with pytest.raises(ValueError):
        scaling_report.audit(report)


def test_reject_carrying_previous_item_to_the_next_grasp():
    # Real first two lines from the interrupted mixed-size actor run.
    job = Reply(2, 2, "plan", "G", goal="D A")
    book = dict.fromkeys("DAG")
    job.append("MOVE G 278", book)
    for invalid in ("MOVE D 278", "MOVE A 110", "CLOSE", "END"):
        with pytest.raises(Refused):
            job.append(invalid, book)
    assert job.lines == ["MOVE G 278"]
    for line in ("MOVE G 96", "OPEN", "MOVE G 263", "MOVE D 250"):
        job.append(line, book)
    assert job.line(4) == "MOVE D 250"
    # An assignment involving the item already in hand is allowed.
    carry = Reply(3, 3, "plan", "G", goal="G A")
    carry.append("MOVE A 275", book)


def test_carried_item_check_is_compatible_with_recorded_successes():
    for code in sorted(set(RECORDINGS) - set(MISSES)):
        d = load_public(code)
        jobs, _ = streams(d, strict=True)
        for j in jobs.values():
            if not j["lines"]:
                continue
            proposal = Reply(
                j["seq"], j["version"], j["task"], j["hand"], goal=j["vision"]["text"]
            )
            for e in j["lines"]:
                proposal.append(e["line"], d["regions"]["book"])
            assert proposal.lines == [e["line"] for e in j["lines"]]


def test_only_identical_turn_reuses_prefill_and_failure_evicts_it():
    from streamrua.camera.history import DialoguePrefill

    prefilled = []

    def prefill(batch, fixed):
        prefilled.append(fixed)
        n = batch["input_ids"].shape[1]
        kv = SimpleNamespace(get_seq_length=lambda: n)
        return SimpleNamespace(past_key_values=kv), dict(reason="hit", prefix_tokens=64)

    cache = DialoguePrefill(
        SimpleNamespace(prefill=prefill, model=SimpleNamespace(training=False))
    )
    batch = dict(
        input_ids=np.array([[1, 2, 3, 4, 5, 6]]), attention_mask=np.ones((1, 6))
    )
    fixed = (1, 2, 3, 4, 5)
    ok = dict(backend="cuda_graph", fallback=None)
    with pytest.raises(ValueError):
        cache.prefill(batch, fixed)
    cache.select((12, 2))
    first, meta = cache.prefill(batch, fixed)
    assert meta["dialogue_reused"] == 0
    cache.finish(ok)
    same, meta = cache.prefill(batch, fixed)
    assert first is same and meta["dialogue_reused"] == 6 and len(prefilled) == 1
    assert cache.entry is None
    cache.finish(dict(backend="eager", fallback="failed"))
    another, meta = cache.prefill(batch, fixed)
    assert another is not same and meta["dialogue_reused"] == 0
    cache.finish(ok)
    batch["input_ids"][0, -1] = 7
    changed, meta = cache.prefill(batch, fixed)
    assert another is not changed and meta["dialogue_reused"] == 0
    cache.finish(ok)
    cache.select((12, 3))
    _, meta = cache.prefill(batch, fixed)
    assert meta["dialogue_reused"] == 0
    cache.finish(ok)
    cache.select((13, 3))
    assert cache.entry is None
    cache.prefill(batch, fixed)
    cache.finish(None)
    assert cache.entry is None and cache.borrowed is None
    for bad in [
        dict(batch, pixel_values=1),
        dict(batch, attention_mask=np.zeros((1, 6))),
    ]:
        with pytest.raises(ValueError):
            cache.prefill(bad, fixed)
    assert options(["hello", "--engine", "history", "--preempt"]).engine == "history"


def test_lookup_dialogues_disclose_both_nonidentical_outputs():
    from tools.camera_lookup import audit
    from tools.check_camera import read

    data = read("lookup-dialogue.json")
    result = audit(data)["comparison"]
    assert result["pairs"] == 12 and result["matching"] == 10
    assert len(result["changes"]) == 2
    data["comparison"]["changes"].pop()
    with pytest.raises(ValueError):
        audit(data)


def test_a_partial_image_cannot_pass_as_ready_for_vision():
    d = load_public("relay")
    one = next(e for e in d["events"] if e["event"] == "dispatch")
    one["prepared_ns"] = d["outcome"]["finished_ns"] + 1
    with pytest.raises(ValueError, match="Image preparation clock"):
        streams(d)
    d["outcome"].update(execution_complete=False, error="abort")
    d["events"].append(
        dict(event="failed", error="abort", ts=d["outcome"]["finished_ns"])
    )
    with pytest.raises(ValueError, match="Image preparation clock"):
        streams(d)


@pytest.mark.parametrize(
    "broken", ["wrong_version", "pixels", "token_id", "actor", "score", "summary"]
)
def test_dialogue_prefill_proof_fails_closed(broken):
    from tools.camera_history import audit
    from tools.check_camera import read

    data = read("history.json")
    row = data["rows"][0]
    hits = [i for i, r in enumerate(row["calls"]) if r["repeat"]]
    assert len(hits) == 4
    first = hits[0]
    if broken == "wrong_version":
        row["calls"][first]["version"] += 1
    if broken == "pixels":
        row["calls"][first]["rgb"] = row["calls"][first - 1]["rgb"]
    if broken == "token_id":
        row["calls"][first]["ids"][0] += 1
    if broken == "actor":
        row["workers"][3]["engine"] = "stream"
    if broken == "score":
        row["score"]["versions"].insert(2, 3)
    if broken == "summary":
        data["summary"]["hits"] -= 1
    with pytest.raises(ValueError):
        audit(data)
