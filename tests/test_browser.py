"""Fabricated clocks test only the measurement protocol, never the arm."""

import pytest

from tools.browser_measure import measure


@pytest.fixture
def clocks():
    rows = []
    frames = []
    for i in range(40):
        t = (i - 18) * 50
        r = dict(
            begin=t * 10**6,
            v=1 if i < 24 else 2,
            target="orange_juice_1" if i < 24 else "milk_1",
            phase="approach",
            line=[1 if i < 24 else 8, 0],
        )
        rows.append(
            dict(
                **r,
                end=(t + 20) * 10**6,
                juice=0.14 if i < 26 else 0.16,
                milk=0.2 if i < 26 else 0.19,
            )
        )
        if i >= 13:
            frames.append(
                dict(
                    **r,
                    step=i,
                    seen=t + 5150,
                    load=t + 5151,
                    draw=t + 5156,
                    present=t + 5173,
                )
            )
    return dict(
        control=rows,
        frames=frames,
        sync=[[4000, 4020, -1012], [4000, 4002, -999]],
        commit=24,
        version=2,
        test="text",
        run="unit",
        viewport={},
        browser="fixture",
        faults=0,
        errors=0,
        key=4990,
        case_pass=True,
        final_milk=True,
    )


def test_same_clock_key_latency_and_midpoint_age(clocks):
    m = measure(clocks)
    assert m["text_window_pass"] and m["full_capture_complete"]
    assert m["best_rtt_ms"] == 2 and m["window"]["age_ms"]["p50"] == 173
    assert m["physics_turn_ms"] == 420
    assert m["key_to_turn_frame_ms"]["present"] == 583
    assert (m["window"]["start"], m["turn_step"], m["window"]["end"]) == (18, 26, 31)
    clocks["sync"][1][2] += 250
    assert measure(clocks)["key_to_turn_frame_ms"] == m["key_to_turn_frame_ms"]


@pytest.mark.parametrize(
    "defect",
    [
        "drop",
        "duplicate",
        "no_callback",
        "long_gap",
        "page_error",
        "task_failure",
        "wrong_object",
        "reordered",
    ],
)
def test_presentation_failures_cannot_pass(clocks, defect):
    frames = clocks["frames"]
    if defect == "drop":
        frames.pop(11)
    if defect == "duplicate":
        frames.insert(11, frames[11])
    if defect == "no_callback":
        frames[11].pop("present")
    if defect == "long_gap":
        for f in frames[11:]:
            f["present"] += 51
    if defect == "page_error":
        clocks["errors"] = 1
    if defect == "task_failure":
        clocks["case_pass"] = False
    if defect == "wrong_object":
        clocks["final_milk"] = False
    if defect == "reordered":
        for f in frames[11:]:
            for clock in ("seen", "load", "draw", "present"):
                f[clock] -= 51
    assert not measure(clocks)["text_window_pass"]


def test_missing_tail_is_reported_separately(clocks):
    clocks["frames"].pop()
    m = measure(clocks)
    assert m["text_window_pass"] and not m["full_capture_complete"]
    assert m["full"]["missing"] == [39]


def test_browser_version_and_clock_must_match_the_control(clocks):
    clocks["frames"][11]["begin"] += 5
    with pytest.raises(ValueError, match="Frame metadata"):
        measure(clocks)
    clocks["frames"][11]["begin"] -= 1
    assert measure(clocks)["text_window_pass"]
    clocks["frames"][11]["line"] = [1, 0]
    with pytest.raises(ValueError, match="Frame metadata"):
        measure(clocks)


def test_virtual_mic_and_press_to_frame_use_separate_clocks(clocks):
    clocks.update(
        test="voice",
        key=None,
        audio=dict(
            duration=3970,
            chunks=42,
            partials=31,
            press=577,
            first_sample=622,
            exact=False,
            release=4850,
            visible=5150,
            server_end=-120000000,
            server_final=-10000000,
        ),
    )
    m = measure(clocks)
    assert m["speech_window_pass"] and not m["text_window_pass"]
    assert m["speech"]["server_end_to_final_ms"] == 110
    assert m["speech"]["server_final_to_turn_ms"] == 430
    assert m["speech"]["client_release_to_turn_frame_ms"] == 723
    assert m["speech"]["client_press_to_turn_frame_ms"] == 4996
    assert m["speech"]["client_press_to_first_sample_ms"] == 45
    assert m["speech"]["fixture_transcript_exact"] is False
    clocks["audio"]["first_sample"] = 4851
    with pytest.raises(ValueError, match="push-to-talk"):
        measure(clocks)
    clocks["audio"] = None
    assert not measure(clocks)["speech_window_pass"]


def test_pause_driver_proves_the_halt_and_resume(clocks):
    clocks.update(test="pause", version=4)
    for i, r in enumerate(clocks["control"]):
        if i >= 24:
            r["v"] = 4
        elif i >= 17:
            r["v"] = 3
        elif i >= 15:
            r["v"] = 2
            r["phase"] = "paused"
    for frame in clocks["frames"]:
        r = clocks["control"][frame["step"]]
        frame.update(v=r["v"], phase=r["phase"])
    assert measure(clocks)["text_window_pass"]
    clocks["control"][15]["phase"] = clocks["frames"][2]["phase"] = "approach"
    with pytest.raises(ValueError, match="pause and a resume"):
        measure(clocks)


def test_rapid_edits_only_commit_the_last_new_version(clocks):
    clocks.update(
        test="burst",
        version=4,
        requests=[[1, -1_200_000_000], [2, -255_000_000], [3, -125_000_000], [4, 0]],
        retired=[[2, 3, -50_000_000], [3, 4, 35_000_000]],
    )
    for row in clocks["control"] + clocks["frames"]:
        if row["v"] == 2:
            row["v"] = 4
    report = measure(clocks)
    assert report["text_window_pass"]
    assert report["burst"] == dict(
        edits_ms=[-255, -125, 0], cancelled_before_motion=[2, 3]
    )
    clocks["retired"][1][-1] = -1
    with pytest.raises(ValueError, match="cancellation"):
        measure(clocks)
    clocks["retired"] = []
    clocks["partial"] = [[2, 3, -40_000_000, 5], [3, 4, 20_000_000, 9]]
    assert measure(clocks)["burst"]["cancelled_during_motion_decode"] == [
        [2, 5],
        [3, 9],
    ]
    clocks["partial"][0][-1] = 6
    with pytest.raises(ValueError, match="prefix cancellation"):
        measure(clocks)
    clocks["partial"] = []
    clocks["control"][15]["v"] = clocks["frames"][2]["v"] = 3
    with pytest.raises(ValueError, match="superseded"):
        measure(clocks)


@pytest.fixture
def arm_capture(clocks):
    import json
    from pathlib import Path

    weights = Path(__file__).resolve().parents[1] / "requirements/weights.json"
    clocks.update(
        run="20260101-091500-live-stream-4-unit",
        mode="stream-4",
        driver_complete=True,
        policy="arm",
        runtime="a" * 64,
        action=dict(
            seq=8,
            models=["Fast-RUA-4B-SFT"],
            weights=[json.loads(weights.read_text())["model.safetensors"]["sha256"]],
            replicas=4,
            calls=[
                [1, 0, -550_000_000, "G 150 30 237"],
                [8, 0, 257_000_000, "G -125 -239 237"],
                [8, 1, 423_000_000, "C"],
            ],
            clocks=dict(
                queued=10_000,
                assigned=500_000,
                snapshot=15_000_000,
                forward_start=40_000_000,
                forward_end=150_000_000,
                returned=250_000_000,
                received_action=258_000_000,
                validation=299_000_000,
            ),
        ),
    )
    for i, row in enumerate(clocks["control"]):
        row.update(
            waypoint=[0.15, 0.03, 0.237] if i < 24 else [-0.125, -0.239, 0.237],
            grip=-1 if i < 29 else 1,
        )
        if i >= 29:
            row["line"] = [8, 1]
            clocks["frames"][i - 13]["line"] = [8, 1]
    return clocks


def test_action_timing_and_driver_status(arm_capture):
    result = measure(arm_capture)
    assert result["action"] == dict(
        first_call="G -125 -239 237",
        returned_ms=250,
        validated_ms=299,
        commit_ms=300,
        ready_to_commit_ms=50,
        frames_in_forward=[19, 20],
    )
    assert result["text_window_pass"]
    arm_capture["driver_complete"] = False
    assert not measure(arm_capture)["text_window_pass"]


@pytest.mark.parametrize(
    "fault",
    ["clock", "wrong_weights", "obsolete", "shift", "grip", "before_read", "reorder"],
)
def test_browser_rejects_inconsistent_control(arm_capture, fault):
    s = arm_capture
    if fault == "clock":
        s["action"]["clocks"]["validation"] = 300_000_001
    elif fault == "wrong_weights":
        s["action"]["weights"] = ["9" * 64]
    elif fault == "obsolete":
        s["control"][26]["line"] = s["frames"][26 - 13]["line"] = [1, 0]
    elif fault == "shift":
        s["action"]["calls"][1][-1] = "G -124 -239 237"
    elif fault == "grip":
        s["control"][29]["grip"] = -1
    elif fault == "before_read":
        s["action"]["calls"][2][2] = 600_000_000
    elif fault == "reorder":
        s["action"]["calls"].reverse()
    with pytest.raises(ValueError):
        measure(s)


def test_browser_release_audit_requires_independent_voice(arm_capture, tmp_path):
    import json
    from tools.browser_measure import audit_browser, presentation

    sample = arm_capture
    path = tmp_path / (sample["run"] + ".json")

    def store():
        path.write_text(json.dumps(dict(sample=sample, report=measure(sample))))

    store()
    assert audit_browser(tmp_path, strict=False)["passed"]["text"] == [sample["run"]]
    with pytest.raises(ValueError, match="microphone"):
        audit_browser(tmp_path)
    sample.update(
        test="voice",
        run=sample["run"] + "2",
        key=None,
        audio=dict(
            duration=3970,
            chunks=42,
            partials=31,
            press=577,
            first_sample=622,
            exact=True,
            release=4850,
            visible=5150,
            server_end=-60_000_000,
            server_final=-10_000,
        ),
    )
    path = tmp_path / (sample["run"] + ".json")
    store()
    assert audit_browser(tmp_path)["trials"] == 2
    keyboard, voice = presentation(tmp_path)
    for view in (keyboard, voice):
        assert view["observed"] == 14 and view["turn"] == 26
        assert view["steps"][8]["physical_ms"] == 420
        assert view["steps"][8]["call"] == "G -125 -239 237"
        assert view["steps"][11]["call"] == "C"
    assert keyboard["steps"][8]["visible_ms"] == 583
    assert voice["steps"][8]["visible_ms"] == 723
    obj = json.loads(path.read_text())
    obj["report"]["window"]["presented"]["max"] = 42
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="timing mismatch"):
        audit_browser(tmp_path)


@pytest.mark.parametrize("delay", [135, 175, 210])
def test_camera_buffer_is_reported_separately_from_latency(clocks, delay):
    original = measure(clocks)
    clocks["display_ms"] = delay
    assert measure(clocks) == dict(original, display_ms=delay)
    clocks["display_ms"] = False
    with pytest.raises(ValueError, match="display buffer"):
        measure(clocks)


def test_publication_pacing_tracks_target_without_skipping_frames():
    from streamrua.display import DISPLAY_CHOICES, publication_ns

    ms = 1_000_000
    for delay in DISPLAY_CHOICES:
        target = (1000 + delay) * ms
        assert publication_ns(1000 * ms, None, delay) == target
        assert publication_ns(1000 * ms, target - 50 * ms, delay) == target
        assert publication_ns(1000 * ms, target - 100 * ms, delay) == target - 42 * ms
        assert publication_ns(1000 * ms, target, delay) == target + 42 * ms
    for delay in (0, False, 135.0, 999):
        with pytest.raises(ValueError, match="display buffer"):
            publication_ns(0, None, delay)


def test_shorter_buffer_probe_keeps_both_paired_runs():
    import gzip
    import json
    from tools.display_probe import CASES, ROOT, SHORT_BUFFERS, summarize

    results = []
    for n in (1, 2):
        path = ROOT / f"docs/data/probes/display-135-{n}.json.gz"
        rows = json.loads(gzip.decompress(path.read_bytes()))
        with pytest.raises(ValueError, match="test order"):
            summarize(rows, CASES)
        results.append(summarize(rows, CASES, SHORT_BUFFERS))
    for res in results:
        for delay in SHORT_BUFFERS:
            assert res[delay]["missing"] == res[delay]["over_100"] == 0
            assert res[delay]["gap_count"] == 1587
            assert res[delay]["frames"] == res[delay]["expected"] == 1591
        assert res[135]["age_p50_ms"] < res[175]["age_p50_ms"]
    assert [trial[135]["gap_max_ms"] for trial in results] == [99.8, 88.2]


@pytest.mark.parametrize(
    "change",
    [
        "clock",
        "order",
        "trace",
        "step",
        "version",
        "nan",
        "drop",
        "stage",
        "reorder",
        "length",
    ],
)
def test_replayed_controls_have_separate_clocks_and_preserve_gaps(change):
    import gzip
    import json
    from tools.display_probe import ROOT, summarize

    data = ROOT / "docs/data/probes/display.json.gz"
    rows = json.loads(gzip.decompress(data.read_bytes()))[:2]
    report = summarize(rows, ["D01"])
    assert report[210]["expected"] == report[175]["expected"] == 284
    if change == "clock":
        rows[0]["begin_ms"][1] = 0
    elif change == "order":
        rows.reverse()
    elif change == "trace":
        rows[0]["trace"] = "0" * 64
    elif change == "step":
        rows[0]["present_ms"][1][0] = rows[0]["present_ms"][0][0]
    elif change == "version":
        rows[0]["chromium"] = "modified"
    elif change == "nan":
        rows[0]["present_ms"][10][1] = float("nan")
    elif change == "stage":
        rows[1]["stages_ms"]["render"][2] = 0
    elif change == "reorder":
        sent = rows[1]["stages_ms"]["display"]
        sent[2] = sent[3] + 1
    elif change == "length":
        rows[0]["stages_ms"]["scene"].pop()
    elif change == "drop":
        del rows[0]["present_ms"][1:6]
        missing = summarize(rows, ["D01"])
        assert missing[210]["missing"] == report[210]["missing"] + 5
        assert missing[210]["over_100"] > 0
        assert missing[175] == report[175]
        return
    with pytest.raises(ValueError):
        summarize(rows, ["D01"])


def test_short_display_diagnostic_exposes_the_slow_render():
    import gzip
    import json
    from tools.display_probe import ROOT, SHORT_BUFFERS, summarize

    data = ROOT / "docs/data/probes/display-135-short.json.gz"
    rows = json.loads(gzip.decompress(data.read_bytes()))
    report = summarize(rows, ["D01"], SHORT_BUFFERS)
    row = report[175]["longest_gap"]
    assert (row["from_step"], row["to_step"]) == (19, 20)
    assert row["control_gap_ms"] == 50.012
    assert row["render_age_ms"] == 236.5944
    assert row["present_gap_ms"] == 115.6
    assert report[175]["over_100"] == 1 and report[135]["over_100"] == 0
