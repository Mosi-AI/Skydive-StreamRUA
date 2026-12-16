"""Fast, offline integrity checks. Running the checkpoint is a separate command."""

import copy
import json

import pytest
from tools.reproduce import DATA, align, images


@pytest.fixture(scope="module")
def records():
    return [
        json.loads((DATA / name).read_text())
        for name in ("decisions.json", "stock.json")
    ]


def test_released_stock_reference(records):
    data, stock = records
    checks = align(data, stock)
    stats = stock["summary"]
    assert len({k for k, _, _ in checks}) == 19
    assert (
        len(checks)
        == stats["visual"]
        == stats["visual_matches"]
        == stats["raw_matches"]
        == 49
    )
    assert (
        sum(c.get("program") is not None for _, c, _ in checks)
        == stats["generated"]
        == stats["exact"]
        == 45
    )
    assert (
        sum(p["tokens"] for _, _, p in checks)
        == stats["tokens"]
        == stats["matches"]
        == 3689
    )
    backend = stock["backend"]
    assert backend["actor_prefix"] == backend["prefix"] == "off"
    assert not any(backend[k] for k in ("delta_graph", "vision_graph", "vision_batch"))
    for _, cmd, pair in checks:
        frames = images(cmd)
        assert all(img.mode == "RGB" for img in frames)
        assert pair["same_choice"] and pair["same_raw"] and not pair["max_logit_delta"]
        if cmd.get("program") is not None:
            assert pair["matched"] == pair["tokens"] > 0
            assert pair["saved_ids"] == pair["generated_ids"]
            assert pair["exact"] and pair["text_matches"]


@pytest.mark.parametrize(
    "change",
    ["duplicate", "missing", "mixed", "changed_length", "different_checkpoint"],
)
def test_reference_mismatch(records, change):
    data, stock = records
    edited = copy.deepcopy(stock)
    if change == "duplicate":
        edited["pairs"].append(edited["pairs"][0])
    if change == "missing":
        del edited["pairs"][0]
    if change == "mixed":
        edited["pairs"][0]["rgb_sha256"][1] = "a" * 64
    if change == "changed_length":
        edited["pairs"][0]["saved_ids"].pop()
    if change == "different_checkpoint":
        edited["summary"]["weights_sha256"] = "a" * 64
    with pytest.raises(ValueError):
        align(data, edited)


def test_invalid_reference_cannot_read_arbitrary_files():
    with pytest.raises(ValueError, match="Invalid image digest"):
        images({"rgb_sha256": ["../file", "other", "none"]})
