"""Exercise the monitor against the public traces, including rejected decisions."""

import pytest

from tools import check_release as release
from tools.inside import four_data as four


def test_monitor_pixels_controls_and_assisted_coordinates():
    payload = release.read("four.json")
    assert payload == release.embedded("four.js", "FOUR")
    summary = four.audit_four(payload, pixels=True)
    assert summary == dict(
        requests=185,
        commands=8,
        handovers=7,
        reviews=174,
        review_outcomes=dict(match=150, unconfirmed=24, conflict=0),
        discarded=4,
        images=283,
        cues=18,
        frames={"four-D02": 289, "four-D05": 478, "four-D08": 259, "decisions": 289},
        assistance=dict(
            programs=45,
            emitted=268,
            xy_in_user=268,
            z_in_system=268,
            disposition=dict(used=166, replaced=95, discarded=7),
        ),
    )
    events = [q for e in payload["episodes"].values() for q in e["requests"]]
    assert sorted(q["kind"] for q in events if "discard" in q) == [
        "command",
        "observe",
        "observe",
        "observe",
    ]


@pytest.mark.parametrize(
    "field",
    [
        "start",
        "seen",
        "answer",
        "returned",
        "received",
        "motionStart",
        "firstLine",
        "first",
    ],
)
def test_first_edited_decision_is_bound_to_its_clock(field):
    data = release.read("four.json")
    new = next(q for q in data["episodes"]["D02"]["requests"] if q["seq"] == 7)
    assert (new["step"], new["first"], new["worker"]) == (30, 42, 3)
    new[field] -= 1
    with pytest.raises(ValueError, match="decision or time"):
        four.audit_four(data)


@pytest.mark.parametrize(
    "change",
    [
        "worker",
        "missing",
        "vision",
        "motion",
        "token",
        "review",
        "raw",
        "score",
        "contact",
        "threshold",
        "stale",
        "owner",
        "step",
        "pace",
        "audio",
        "image",
    ],
)
def test_detect_mismatched_evidence(change):
    data = release.read("four.json")
    playback = release.read("playback.json")
    episodes = data["episodes"]
    q = {r["seq"]: r for r in episodes["D05"]["requests"]}
    if change == "worker":
        q[29]["worker"] ^= 1
    elif change == "missing":
        episodes["D05"]["requests"].remove(q[28])
    elif change == "vision":
        q[30]["vision"] = q[29]["vision"]
    elif change == "motion":
        q[29]["motion"] = q[1]["motion"]
    elif change == "token":
        q[29]["ids"][0] += 1
    elif change == "review":
        q[30]["review"]["expected"]["target"] = "milk_1"
    elif change == "raw":
        q[30]["raw"] = "0"
    elif change == "score":
        # Change every logit equally. The winner and margin still agree with
        # the trace. The projection of the archived worker response must fail.
        q[30]["scores"] = {k: v + 1 for k, v in q[30]["scores"].items()}
    elif change == "contact":
        # A review must not leak the simulator's held-object index to the VLM.
        q[30]["held"] = 2
    elif change == "threshold":
        assert q[42]["raw"] == "2" and q[42]["selected"] == "0"
        q[42]["selected"] = "2"
    elif change == "stale":
        late = next(r for r in episodes["D08"]["requests"] if r["seq"] == 6)
        late.pop("discard")
        late["first"] = 42
    elif change == "owner":
        row = next(r for r in episodes["D02"]["frames"] if r[1] == 42)
        row[2] = 1
    elif change == "step":
        episodes["D05"]["steps"][0][5][-1] *= -1
    elif change == "pace":
        data["pacing"]["cues"][6]["seq"] = 1
    elif change == "audio":
        playback["movies"]["decisions"]["audio"] = {}
    elif change == "image":
        data["images"][q[30]["pixels"][0]]["path"] = "data/inputs/wrong.png"
    with pytest.raises(ValueError):
        four.audit_four(data, playback=playback)


def test_crops_must_come_from_the_recorded_camera():
    data = release.read("four.json")
    q = data["episodes"]["D05"]["requests"][0]
    paths = {k: release.DOCS / data["images"][k]["path"] for k in q["pixels"]}
    q["pixels"][1:] = reversed(q["pixels"][1:])
    with pytest.raises(ValueError, match="Crop mismatch"):
        four.check_pixels(paths, [q])


@pytest.mark.parametrize("change", ["measure", "xy", "height"])
def test_assistance_uses_each_turns_measurements_and_calibration(change):
    episode = release.read("decisions.json")["episodes"]["D02"]
    c = episode["commands"][0]
    p = c["program"]
    if change == "measure":
        # Even a prompt and measurements changed in concert must match the original
        # MuJoCo measurements at the exact input step.
        c["measurements"]["cartons"][1]["center"][0] = 151
        p["prompt"] = p["prompt"].replace("150 30", "151 30")
    else:
        # X and Y must appear as a pair, independent membership is insufficient.
        point = [150, -239, 237] if change == "xy" else [150, 30, 238]
        first = p["lines"][0]
        first["call"]["xyz_mm"] = point
        first["text"] = "G " + " ".join(map(str, point))
        p["text"] = "\n".join(line["text"] for line in p["lines"])
    with pytest.raises(ValueError, match="simulator|coordinates"):
        four.assistance(dict(episodes={"D02": episode}))
