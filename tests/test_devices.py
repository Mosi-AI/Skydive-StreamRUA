"""Exercise device selection with synthetic inventories only."""

from types import SimpleNamespace

import pytest
from streamrua import devices


def snapshot():
    return {
        uid: {
            "uuid": uid,
            "index": str(i),
            "name": "NVIDIA GeForce RTX 4090",
            "free": 17000,
            "used": 511,
            "util": 2,
            "busy": False,
        }
        for i, uid in enumerate(("red", "green", "blue", "gold"))
    }


def test_inventory_excludes_missing_telemetry_and_detects_compute_jobs(monkeypatch):
    def report(args, **kwargs):
        if args[1].startswith("--query-compute-apps"):
            return "red\n"
        return (
            "0, red, NVIDIA GeForce RTX 4090, 24000, 1, 0, 555\n"
            "1, green, NVIDIA GeForce RTX 4090, 24000, 0, [N/A], 555\n"
            "2, blue, NVIDIA GeForce RTX 4090, 24000, 0, 0, 555\n"
        )

    monkeypatch.setattr(devices, "subprocess", SimpleNamespace(check_output=report))
    inventory = devices.inventory()
    assert inventory["red"]["busy"]
    assert [c["index"] for c in devices.eligible([inventory])] == ["2"]


@pytest.mark.parametrize(
    "fault",
    [
        {"busy": True},
        {"used": 512},
        {"util": 3},
        {"free": 16999},
        {"name": "NVIDIA GeForce RTX 4080"},
        None,
    ],
)
def test_one_bad_sample_rules_out_a_device(fault):
    samples = [snapshot() for _ in range(3)]
    if fault is None:
        del samples[1]["red"]
    else:
        samples[1]["red"].update(fault)
    assert [c["uuid"] for c in devices.eligible(samples, visible="0,1")] == ["green"]


@pytest.fixture
def simulated_cards(monkeypatch):
    monkeypatch.setattr(devices, "inventory", snapshot)
    monkeypatch.setattr(devices, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,blue")
    monkeypatch.setenv("STREAMRUA_GPUS", "3,blue,0,green")


def test_allocation_respects_visibility_and_requested_order(simulated_cards):
    cards, samples = devices.allocate(2)
    assert len(samples) == 3
    assert [c["index"] for c in cards] == ["2", "0"]
    with pytest.raises(RuntimeError):
        devices.allocate(4)


def test_never_expand_visibility_or_count_aliases_twice(simulated_cards, monkeypatch):
    monkeypatch.setenv("STREAMRUA_GPUS", "0,0")
    with pytest.raises(ValueError):
        devices.allocate(2)
    monkeypatch.setenv("STREAMRUA_GPUS", "0,red")
    with pytest.raises(RuntimeError):
        devices.allocate(2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("STREAMRUA_GPUS")
    with pytest.raises(RuntimeError):
        devices.allocate(1)


def test_launch_rechecks_uuid_group_after_cpu_initialization(
    simulated_cards, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "blue,red")
    devices.confirm_idle(2)
    sample = snapshot()
    sample["red"]["busy"] = True
    monkeypatch.setattr(devices, "inventory", lambda: sample)
    with pytest.raises(RuntimeError):
        devices.confirm_idle(2)
    for wrong in ("", "blue,blue", "blue", "blue,3", "blue,orange"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", wrong)
        with pytest.raises(RuntimeError):
            devices.confirm_idle(2)
