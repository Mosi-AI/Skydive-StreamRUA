"""Presentation and CPU diagnostics consume captured evidence read-only."""

import json
import math

import pytest

from tools.v05 import prefix_probe


def test_floor_to_completed_sample():
    pytest.importorskip("PIL")
    from tools.v05.exposures import SEC, grid

    ticks = [i * SEC // 250 for i in range(501)]
    selected = grid(ticks, 0)
    assert len(selected) == 61 and selected[-1] == 500
    for n, idx in enumerate(selected[:-1]):
        assert ticks[idx] <= n * SEC // 30 < ticks[idx + 1]
        assert idx == math.floor(n * 250 / 30)
    with pytest.raises(ValueError):
        grid([0, 2, 2], 0)


def test_partial_line_not_counted(monkeypatch):
    calls = []
    monkeypatch.setattr(
        prefix_probe.DualPoseMove, "parse", lambda text, bounds: calls.append(text)
    )
    r = {"parts": [[1, "x"], [5, "y"]], "elapsed_ns": 11, "stop_type": "limit"}
    prefix_probe.inspect(r, {})
    assert r["first_numeric_line_ns"] is None and not calls
    r.update(stop_type="eos")
    prefix_probe.inspect(r, {})
    assert calls == ["xy"] and r["first_numeric_line_ns"] == 11
    r["parts"].append([8, "\nz"])
    prefix_probe.inspect(r, {})
    assert calls == ["xy", "xy"] and r["first_numeric_line_ns"] == 8


def test_dynamic_reading_does_not_enter_initial_prefix(tmp_path):
    (tmp_path / "meta.json").write_text(
        json.dumps({"info": {"sensor_protocol": "units"}})
    )
    doc = {
        "prompt": (
            "Earlier speech and commands that began, oldest first:\n"
            "User 1: initial\nold complete motion\n"
            "INTERRUPTED while running interrupted. Its endpoint was not reached.\n"
            "Second image is current.\nnever-use-this-suffix"
        ),
        "sensors": "new measurement",
        "encoders": "new joint reading",
    }
    static, live = prefix_probe.geometry_prefix(tmp_path, doc)
    assert "initial" in static and "interrupted" not in static
    assert "never-use-this-suffix" not in static + live
    assert "old complete motion" not in static + live
    assert all(
        x in live and x not in static
        for x in ("interrupted", doc["sensors"], doc["encoders"])
    )
