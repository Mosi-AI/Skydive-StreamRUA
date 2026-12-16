"""Exercise the worker boundary without CUDA, using the real local pipe protocol."""

import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from streamrua.model import before_motion
from streamrua.pool import Worker
from streamrua.replay import verify_cancellation


@pytest.mark.parametrize("wanted", [2, 3, 6])
def test_retire_only_obsolete_request(wanted):
    child_read, parent_write = os.pipe()
    parent_read, child_write = os.pipe()
    worker = Worker.__new__(Worker)
    worker.buffer = bytearray()
    worker.timeout = 3
    worker.p = SimpleNamespace(
        stdin=os.fdopen(parent_write, "wb"), stdout=os.fdopen(parent_read, "rb")
    )
    req = dict(seq=14, version=2, instruction="换成牛奶。", measurements={})

    def child():
        with os.fdopen(child_read, "rb") as source, os.fdopen(child_write, "wb") as out:

            def send(row):
                out.write((json.dumps(row) + "\n").encode())
                out.flush()

            q = json.loads(source.readline())
            assert q["check_version"] and q["notify"]
            send(dict(kind="started", seq=14, forward_start_ns=7))
            answer = dict(
                kind="decision",
                seq=14,
                version=2,
                selected="1",
                rgb_sha256=[],
                instruction=q["instruction"],
            )
            decode = before_motion(q, answer, source, send)
            if decode:
                send(dict(answer, arm_first={"index": 0}))
            return decode

    current = [2]

    def publish(_):
        current[0] = wanted

    with worker.p.stdin, worker.p.stdout, ThreadPoolExecutor(1) as pool:
        running = pool.submit(child)
        reply, _ = worker.infer(req, [], publish, latest=lambda: current[0])
        assert running.result(timeout=3) == (wanted == 2)
        assert ("arm_first" in reply) == (wanted == 2)
        assert reply.get("cancelled_by") == (wanted if wanted > 2 else None)


@pytest.mark.parametrize(
    "invalid",
    [
        dict(seq=3, requested=3),
        dict(seq=2, requested=1),
        dict(seq=2, requested=True),
        dict(seq=2, requested=2, selected="1"),
        dict(seq=2, requested=3, line="C"),
    ],
)
def test_worker_will_not_take_any_action_from_a_version_check(invalid):
    q = dict(seq=2, version=2)
    out = []
    with pytest.raises(ValueError):
        before_motion(q, {}, io.BytesIO(json.dumps(invalid).encode()), out.append)
    assert [m["kind"] for m in out] == ["before_motion"]


@pytest.mark.parametrize(
    "mutation",
    ["order", "late", "missing", "accepted", "stream", "first", "program", "event"],
)
def test_replay_rejects_forged_cancellation(mutation):
    args = dict(
        req=dict(version=2),
        reply=dict(cancelled_by=4),
        event=dict(cancelled_by=4, returned_ns=202),
        commands={4: dict(received_ns=201)},
        stream=None,
        accepted=False,
    )
    verify_cancellation(**args)
    if mutation == "order":
        args["req"]["version"] = 4
    if mutation == "late":
        args["commands"][4]["received_ns"] = 203
    if mutation == "missing":
        args["commands"].clear()
    if mutation == "accepted":
        args["accepted"] = True
    if mutation == "stream":
        args["stream"] = {}
    if mutation == "first":
        args["reply"]["arm_first"] = {}
    if mutation == "program":
        args["reply"]["program"] = {}
    if mutation == "event":
        args["event"].pop("cancelled_by")
    with pytest.raises(ValueError):
        verify_cancellation(**args)


@pytest.mark.parametrize("corrupt", [False, True])
def test_raw_pixels_are_checked_before_exposing_a_waypoint(corrupt):
    from PIL import Image
    from streamrua.model import image_hashes

    command = dict(seq=2, version=3, instruction="牛奶")
    images = [
        Image.new("RGB", size, color)
        for size, color in (((64, 32), "white"), ((16, 12), "red"), ((16, 12), "blue"))
    ]
    child_read, parent_write = os.pipe()
    parent_read, child_write = os.pipe()
    worker = Worker.__new__(Worker)
    worker.p = SimpleNamespace(
        stdin=os.fdopen(parent_write, "wb"), stdout=os.fdopen(parent_read, "rb")
    )
    worker.buffer = bytearray()
    worker.timeout = 3

    def child():
        with os.fdopen(child_read, "rb") as source, os.fdopen(child_write, "wb") as out:
            header = json.loads(source.readline())
            raw = tuple(source.read(3 * w * h) for w, h in header["image_sizes"])
            assert raw == tuple(im.tobytes() for im in images)
            if corrupt:
                raw = raw[:1] + raw[:0:-1]
            with ThreadPoolExecutor(1) as executor:
                hashes = executor.submit(image_hashes, raw)
                out.write(b'{"kind":"started","seq":2,"forward_start_ns":9}\n')
                out.flush()
                payload = dict(
                    command,
                    kind="decision",
                    rgb_sha256=hashes.result(),
                    arm_first={"index": 0},
                )
                out.write((json.dumps(payload) + "\n").encode())

    with worker.p.stdin, worker.p.stdout, ThreadPoolExecutor(1) as executor:
        future = executor.submit(child)
        starts = []
        if corrupt:
            with pytest.raises(RuntimeError, match="input mismatch"):
                worker.infer(command, images, starts.append)
        else:
            answer, _ = worker.infer(command, images, starts.append)
            assert answer["arm_first"] == {"index": 0}
        assert starts == [9]
        future.result(timeout=3)


@pytest.mark.parametrize("length", [1, 5, 9, 13, None])
def test_check_versions_only_until_first_call(length, monkeypatch):
    """A changed version can retire a prefix, never an executing tail."""
    from streamrua import program

    text = "G -125 -239 237\nG -125 -239 100\nC\nE\n"

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(to=lambda device: {})

        def decode(self, ids, **kwargs):
            return "".join(map(chr, ids))

    def decode(batch, on_token, **kwargs):
        ids = []
        for token in map(ord, text):
            ids.append(token)
            if on_token(token, len(ids)):
                break
        return dict(ids=ids, stop_reason="callback")

    checked, sent = [], []

    def status(count):
        checked.append(count)
        assert not sent
        return 3 if count == length else 2

    monkeypatch.setattr(program, "compile_text", lambda *args: "synthetic prompt")
    model = SimpleNamespace(arm_decoder=SimpleNamespace(generate=decode), device="cpu")
    result = program.generate(
        model,
        SimpleNamespace(tokenizer=Tokenizer()),
        dict(version=2),
        "1",
        sent.append,
        check_pending=status,
    )
    assert result["error"] is None
    if length:
        assert result["text"] == text[:length] and result["ids"] == list(
            map(ord, text[:length])
        )
        assert (
            result["prefix_cancelled_by"] == 3
            and result["stop_reason"] == "superseded_prefix"
        )
        assert result["lines"] == sent == []
        assert checked == list(range(1, length + 1, 4))
    else:
        assert result["text"] == text and result["lines"] == sent
        assert [line["call"]["op"] for line in sent] == ["goto", "goto", "close", "end"]
        assert checked == [1, 5, 9, 13]
        assert "prefix_cancelled_by" not in result


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "not_new",
        "unknown",
        "after_end",
        "after_return",
        "late_event",
        "first",
        "stream",
        "accepted",
        "line",
        "newline",
        "ids",
        "reason",
        "error",
        "double",
    ],
)
def test_prefix_cancellation_requires_a_real_new_request_and_zero_calls(change):
    from streamrua.replay import verify_prefix

    program = dict(
        ids=[38],
        text="G",
        lines=[],
        stop_reason="superseded_prefix",
        prefix_cancelled_by=3,
        end_ns=43,
        error=None,
    )
    fields = dict(
        req=dict(version=2),
        reply=dict(program=program),
        event=dict(returned_ns=45, prefix_cancelled_by=3, prefix_length=1),
        commands={3: dict(received_ns=40)},
        stream=None,
        accepted=False,
    )
    verify_prefix(**fields)
    if change == "order":
        fields["req"]["version"] = 4
    elif change == "not_new":
        fields["req"]["version"] = 3
    elif change == "unknown":
        fields["commands"].clear()
    elif change == "after_end":
        fields["commands"][3]["received_ns"] = 44
    elif change == "after_return":
        program["end_ns"] = 47
    elif change == "late_event":
        fields["event"]["prefix_cancelled_by"] = 4
    elif change == "first":
        fields["reply"]["arm_first"] = {}
    elif change == "stream":
        fields["stream"] = {}
    elif change == "accepted":
        fields["accepted"] = True
    elif change == "line":
        program["lines"] = [{}]
    elif change == "newline":
        program["text"] = "G 0 0 237\n"
    elif change == "ids":
        program["ids"] = [1, 2]
    elif change == "reason":
        program["stop_reason"] = "callback"
    elif change == "error":
        program["error"] = "aborted"
    else:
        fields["reply"]["cancelled_by"] = 3
    with pytest.raises(ValueError):
        verify_prefix(**fields)


@pytest.mark.parametrize(
    "bad",
    [
        "order",
        "too_many",
        "repeat",
        "seq",
        "version",
        "unwanted",
        "unexpected_call",
        "wrong_count",
        "unreported",
    ],
)
def test_checkpoints_cannot_return_an_action_or_change_ownership(bad):
    sequence = dict(seq=12, version=2)
    first = dict(kind="before_motion", **sequence)
    prefix = dict(kind="motion_prefix", tokens=1, **sequence)
    result = dict(
        kind="decision",
        program=dict(
            stop_reason="superseded_prefix", prefix_cancelled_by=3, lines=[], ids=[38]
        ),
    )
    packets = [first, prefix, result]
    if bad == "order":
        prefix["tokens"] = 2
    elif bad == "too_many":
        prefix["tokens"] = 241
    elif bad == "repeat":
        packets.insert(2, prefix.copy())
    elif bad == "seq":
        prefix["seq"] = 10
    elif bad == "version":
        prefix["version"] = 4
    elif bad == "unwanted":
        packets.pop(0)
    elif bad == "unexpected_call":
        result["arm_first"] = {}
    elif bad == "wrong_count":
        result["program"]["ids"].extend([1, 2, 3, 4])
    elif bad == "unreported":
        result["program"].pop("prefix_cancelled_by")
    worker = Worker.__new__(Worker)
    worker.p = SimpleNamespace(stdin=io.BytesIO())
    worker.buffer = bytearray("".join(json.dumps(r) + "\n" for r in packets).encode())
    versions = iter([2, 2, 3] if bad == "repeat" else [2, 3])
    with pytest.raises(ValueError if bad == "unwanted" else RuntimeError):
        worker.read_decision(sequence, lambda: next(versions))
