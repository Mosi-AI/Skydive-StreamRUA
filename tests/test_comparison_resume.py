"""CPU-only comparison scheduler tests. No inference or physics scores here."""

import fcntl
import json

import pytest

from streamrua import experiment as bench


@pytest.fixture
def partial(tmp_path, monkeypatch):
    cards = [
        dict(uuid=f"device-{i}", name="RTX 4090", driver="test", index=str(i))
        for i in range(4)
    ]
    monkeypatch.setenv("STREAMRUA_GPUS", "0,1,2,3")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(bench, "allocate", lambda n: (cards, []))
    monkeypatch.setattr(bench, "inventory", lambda: {c["uuid"]: c for c in cards})
    monkeypatch.setattr(bench, "new_run", lambda _: tmp_path)
    monkeypatch.setattr(bench, "revision", lambda: "reference")
    monkeypatch.setattr(bench, "print_summary", lambda result: None)
    monkeypatch.setattr(bench, "fingerprint", lambda: {"cases.json": "test"})
    timeline = []
    closed = []

    class Pool:
        blocked = True

        def __init__(self, n, policy):
            if n == 4 and self.blocked:
                raise RuntimeError("Need 4 unused RTX 4090 GPUs, found 0")
            assert policy == "arm"
            self.workers = [None] * n

        def close(self):
            closed.append(len(self.workers))
            return [0] * len(self.workers)

    def exercise(folder, case, mode, *, replicas, trial):
        assert len(replicas.workers) == (4 if mode == "stream-4" else 1)
        assert trial == 1
        timeline.append(folder.name)
        (folder / "fixture").write_text("keep")
        if len(timeline) == 1:
            raise ValueError("deliberate initial failure")

    monkeypatch.setattr(bench, "Replicas", Pool)
    monkeypatch.setattr(bench, "episode", exercise)
    monkeypatch.setattr(
        bench,
        "evaluate",
        lambda path: dict(case=path.name[3:6], mode=path.name[7:], case_pass=True),
    )
    with pytest.raises(RuntimeError, match="unused"):
        bench.experiment(trials=1, wait_s=0)
    assert len(timeline) == 6 and closed == [1, 1]
    Pool.blocked = False
    return tmp_path, timeline, closed


def test_only_append_unstarted_work_after_resource_timeout(partial):
    root, calls, closed = partial
    original = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert bench.resume_experiment(root) == root
    assert calls == [
        f"{trial:02}-{case}-{mode}" for trial, mode, case in bench.schedule(1)
    ]
    assert closed == [1, 1, 4]
    assert (root / calls[0] / "error.log").is_file()
    for p, raw in original.items():
        if p.name == "trials.jsonl":
            assert p.read_bytes().startswith(raw)
        else:
            assert p.read_bytes() == raw
    ledger = (root / "trials.jsonl").read_bytes()
    assert len(ledger.splitlines()) == 16
    assert not json.loads(ledger.splitlines()[1])["success"]
    bench.resume_experiment(root)
    assert len(calls) == 8 and (root / "trials.jsonl").read_bytes() == ledger


def test_live_ledger_cannot_get_a_second_writer(partial):
    root, calls, _ = partial
    with (root / "trials.jsonl").open("a") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            bench.resume_experiment(root)
    assert len(calls) == 6


@pytest.mark.parametrize(
    "change",
    [
        "git",
        "source",
        "driver",
        "hidden",
        "allowed",
        "open",
        "missing",
        "mixed",
        "order",
        "output",
        "broken",
        "success",
    ],
)
def test_reject_incompatible_history_before_allocation(partial, monkeypatch, change):
    root, calls, _ = partial
    log = root / "trials.jsonl"
    current = log.read_text()
    if change == "git":
        monkeypatch.setattr(bench, "revision", lambda: "changed")
    if change == "source":
        monkeypatch.setattr(bench, "fingerprint", lambda: {"cases.json": "modified"})
    if change == "driver":
        bench.inventory()["device-2"]["driver"] = "changed"
    if change == "hidden":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    if change == "allowed":
        monkeypatch.setenv("STREAMRUA_GPUS", "0,1,2")
    if change == "open":
        log.write_text("\n".join(current.splitlines()[:-1]) + "\n")
    if change == "missing":
        (root / calls[1] / "summary.json").unlink()
    if change == "mixed":
        log.write_text(current.replace(calls[0], calls[1], 1))
    if change == "order":
        log.write_text(current.replace("D10", "D08", 1))
    if change == "output":
        (root / "01-D10-stream-4").mkdir()
    if change == "broken":
        log.write_text(current.rstrip())
    if change == "success":
        log.write_text(current.replace("true", "false", 1))
    snapshot = log.read_bytes()
    with pytest.raises(ValueError):
        bench.resume_experiment(root)
    assert log.read_bytes() == snapshot and len(calls) == 6
