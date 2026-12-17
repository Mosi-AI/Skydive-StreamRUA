"""CPU-only checks of the optional NVML to container PID association."""

from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

import pytest

from streamrua.v04 import contexts
from streamrua.v04.libero import sam_gpu
from tools.v04 import guard


@pytest.mark.parametrize(
    ("args", "supported"),
    [
        ("serve --model 4b", True),
        ("serve --engine=sglang", True),
        ("profile episode", True),
        ("run libero --backend vllm", True),
        ("live libero --backend sglang", True),
        ("legacy sglang old", True),
        ("inference sglang seed", True),
        ("inference vllm seed", True),
        ("legacy v03 old", True),
        ("legacy vllm old", True),
        ("run dojo", False),
    ],
)
def test_only_workers_with_markers_allow_namespace_probes(args, supported):
    command, *rest = args.split()
    assert guard.can_attest(command, rest) is supported


def test_identify_only_new_owner_refuses_ambiguous_transactions():
    base = {99: 5000, 22: 380}
    peak = {99: 5010, 22: 420}
    freed = {99: 5032, 22: 380}
    assert contexts.identify({99}, base, peak, freed) == 22
    for args in [
        (set(), base, peak, freed),
        ({22, 99}, base, peak, freed),
        ({98}, base, peak, freed),
        ({99}, base, {**peak, 45: 1}, freed),
        ({99}, base, peak, {22: 380}),
        ({99}, base, peak, {**freed, 22: 381}),
        ({99}, base, {**peak, 22: 401}, freed),
        ({99}, base, {**peak, 22: 404}, freed),
    ]:
        with pytest.raises(RuntimeError):
            contexts.identify(*args)


@pytest.mark.parametrize("text", ["-2, 48", "56, -10", "56, 100\n56, 100", "N/A, N/A"])
def test_invalid_telemetry_fails_closed(monkeypatch, text):
    monkeypatch.setattr(contexts.subprocess, "check_output", lambda *a, **k: text)
    with pytest.raises((ValueError, RuntimeError)):
        contexts.inspect_gpu("GPU-123")


def test_receipt_scoped_to_local_birth_gpu_and_driver_owner(tmp_path, monkeypatch):
    root = os.getpid()
    uid = "GPU-123"
    birth = contexts.start_id(root)
    path = tmp_path / "123.json"
    record = {
        "local": root,
        "uuid": uid,
        "birth": birth,
        "host": None,
        "begin": time.monotonic_ns(),
    }
    monkeypatch.setattr(
        guard, "time", SimpleNamespace(monotonic_ns=lambda: record["begin"] + 1)
    )
    assert not guard.verified_contexts(tmp_path, root, uid, {101})
    path.write_text(json.dumps(record))
    assert guard.verified_contexts(tmp_path, root, uid, {101})
    assert not guard.verified_contexts(tmp_path, root, uid, {101, 225})
    assert not guard.verified_contexts(tmp_path, root, "GPU-234", {101})
    path.write_text(
        json.dumps({**record, "begin": record["begin"] - contexts.WINDOW_NS})
    )
    assert not guard.verified_contexts(tmp_path, root, uid, {101})
    path.write_text(json.dumps({**record, "host": 101}))
    assert guard.verified_contexts(tmp_path, root, uid, {101})
    assert not guard.verified_contexts(tmp_path, root, uid, {202})
    assert not guard.verified_contexts(tmp_path, root + 1000000, uid, {101})
    path.write_text(json.dumps({**record, "host": 101, "birth": birth - 1}))
    assert not guard.verified_contexts(tmp_path, root, uid, {101})


def test_attest_never_loads_weights_on_external_activity(tmp_path, monkeypatch):
    calls = []
    cuda = SimpleNamespace(
        set_device=calls.append, synchronize=lambda _: None, empty_cache=lambda: None
    )
    allocations = []

    def allocate(size, *, device, dtype):
        assert device == "cuda:0" and dtype == "uint8"
        allocations.append(size)
        return object()

    torch = SimpleNamespace(cuda=cuda, uint8="uint8", empty=allocate)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv(contexts.ENV, str(tmp_path))
    monkeypatch.setattr(contexts, "inspect_gpu", lambda uid: {93: 550})
    with pytest.raises(RuntimeError, match="Unrelated"):
        contexts.attest("GPU-123", 0)
    assert not calls and not allocations
    readings = iter([{}, {212: 386}, {212: 426}, {212: 386}])
    monkeypatch.setattr(contexts, "inspect_gpu", lambda uid: next(readings))
    contexts.attest("GPU-123", 0)
    record = json.loads((tmp_path / f"{os.getpid()}.json").read_text())
    assert calls == [0]
    assert allocations == [1, 40 * 2**20]
    assert record["host"] == 212
    assert record["local"] == os.getpid()
    assert record["birth"] == contexts.start_id(os.getpid())
    assert guard.verified_contexts(tmp_path, os.getpid(), "GPU-123", {212})


def test_sam_worker_uses_only_the_pinned_script(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["worker", str(tmp_path), "--cache-images", "10"])
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setenv(contexts.ENV, str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-123,GPU-234")
    monkeypatch.setattr(sam_gpu, "check_harness", calls.append)
    monkeypatch.setattr(sam_gpu, "attest", lambda uid, rank: calls.append((uid, rank)))
    monkeypatch.setattr(
        sam_gpu.runpy, "run_path", lambda path, run_name: calls.append((path, run_name))
    )
    with pytest.raises(RuntimeError, match="one verified GPU"):
        sam_gpu.main()
    assert calls == [tmp_path]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-123")
    sam_gpu.main()
    script = str(tmp_path / "upstream/harness/services/sam3_server.py")
    assert sys.argv == [script, "--cache-images", "10"]
    assert calls[1:] == [tmp_path, ("GPU-123", 0), (script, "__main__")]


def test_guarded_sglang_assigns_before_engine_and_scheduler(monkeypatch):
    from streamrua.v04 import engines

    order = []

    class FakeEngine:
        def __init__(self, **opts):
            assert opts["tp_size"] == 2
            assert self.run_scheduler_process_func is engines.checked_scheduler
            order.append("front")

    def launch(options, ports, gpu, rank, *rest):
        order.append(("scheduler", gpu, rank, rest))
        return "started"

    monkeypatch.setattr(engines, "recheck", lambda _: order.append("check"))
    monkeypatch.setattr(engines, "attest", lambda uid, rank: order.append((uid, rank)))
    monkeypatch.setattr(engines, "worker_slot", lambda rank, n: (f"GPU-{rank}", None))
    monkeypatch.setenv(contexts.ENV, "test")
    monkeypatch.setenv("STREAMRUA_BOOT_UUIDS", "unused")
    monkeypatch.setitem(
        sys.modules, "sglang.srt.entrypoints.engine", SimpleNamespace(Engine=FakeEngine)
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler",
        SimpleNamespace(run_scheduler_process=launch),
    )
    args = SimpleNamespace(
        weights="dummy",
        gpus=["6", "7"],
        cards=[{"uuid": "GPU-0"}, {"uuid": "GPU-1"}],
        context=1000,
        fraction=0.75,
        graph=True,
        cold=False,
        attention=None,
    )
    engine = engines.Sglang(args)
    assert os.environ["STREAMRUA_BOOT_UUIDS"] == "GPU-0,GPU-1"
    assert order == ["check", ("GPU-0", 0), "front"]
    server = SimpleNamespace(dp_size=1, pp_size=1, tp_size=2)
    worker = engine.client.run_scheduler_process_func
    assert worker(server, None, 1, 1, "rest") == "started"
    assert order[-2:] == [("GPU-1", 1), ("scheduler", 1, 1, ("rest",))]
    with pytest.raises(RuntimeError, match="assignment"):
        worker(server, None, 0, 1)
    server.dp_size = 2
    with pytest.raises(RuntimeError, match="assignment"):
        worker(server, None, 0, 0)
    monkeypatch.delenv(contexts.ENV)
    server.dp_size = 1
    with pytest.raises(RuntimeError, match="assignment"):
        worker(server, None, 0, 0)
    assert len(order) == 5
