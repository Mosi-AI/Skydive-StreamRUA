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
    clocks["control"][15]["v"] = clocks["frames"][2]["v"] = 3
    with pytest.raises(ValueError, match="superseded"):
        measure(clocks)
