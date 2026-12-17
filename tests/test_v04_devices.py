"""No CUDA calls or device allocations in these tests."""

import pytest

from streamrua.v04 import devices


def snapshot():
    return {
        uid: {
            "index": str(i),
            "uuid": uid,
            "busy": False,
            "free": 24217,
            "util": 0,
            "used": 0,
        }
        for i, uid in enumerate(("first", "second", "third", "fourth"))
    }


def test_physical_order_is_never_changed():
    cards = snapshot()
    order = ["3", "0", "second", "third"]
    found = devices.check_ready(
        order, [cards] * 3, dict.fromkeys(cards, 8), ["0,1,2,3", None]
    )
    assert [c["index"] for c in found] == ["3", "0", "1", "2"]


@pytest.mark.parametrize("mask", ["", "1", "0,2,3", "second,third", "-1"])
def test_obey_both_masks(mask):
    cards = snapshot()
    with pytest.raises(RuntimeError):
        devices.check_ready(["0", "1"], [cards], dict.fromkeys(cards, 8), ["0,1", mask])


@pytest.mark.parametrize(
    "change",
    [
        {"busy": True},
        {"free": 16999},
        {"used": 512},
        {"util": 3},
        {"index": "2"},
        {"uuid": "replacement"},
    ],
)
def test_transient_use_bars_a_device(change):
    samples = [snapshot() for _ in range(3)]
    samples[1]["second"].update(change)
    with pytest.raises(RuntimeError):
        devices.check_ready(["0", "1"], samples, dict.fromkeys(samples[0], 8))


def test_dual_identity_and_unsupported_compute():
    cards = snapshot()
    with pytest.raises(ValueError):
        devices.check_ready(["0", "first"], [cards], dict.fromkeys(cards, 8))
    with pytest.raises(RuntimeError):
        devices.check_ready(["0"], [cards], {"first": 7})


def test_process_rechecks_uuids(monkeypatch):
    cards = snapshot()
    monkeypatch.setattr(devices, "inventory", lambda: cards)
    monkeypatch.setattr(devices, "capabilities", lambda: dict.fromkeys(cards, 9))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError):
        devices.confirm_idle(1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "first")
    devices.confirm_idle(1)
    cards["first"]["busy"] = True
    with pytest.raises(RuntimeError):
        devices.confirm_idle(1)
