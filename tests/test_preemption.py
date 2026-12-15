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
