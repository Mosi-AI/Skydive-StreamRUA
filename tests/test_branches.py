"""Check the six independent rollouts against their original physical inputs."""

import pytest

from tools import check_release as release


def test_every_branch_is_tied_to_the_same_physical_observation():
    data = release.read("decisions.json")
    branches = release.read("branches.json")
    assert release.embedded("branches.js", "BRANCHES") == branches
    result = release.branch_check(branches, data)
    assert result["observations"] == 2 and result["trials"] == 6
    keep, back, swap = branches["trials"][:3]
    assert [r["before"]["step"] for r in (keep, back, swap)] == [140] * 3
    # The return request picked up the object's measured x, one mm away
    # from home. The original command and the outcome both matter.
    reply = back["requests"][1]
    assert reply["query"]["measurements"]["cartons"][1]["home"][0] == 150
    assert reply["prediction"]["text"].splitlines()[0] == "G 149 30 286"
    assert swap["requests"][1]["prediction"]["text"].splitlines()[0] == "G 150 30 286"
    assert back["objects"]["orange_juice_1"]["origin_xy_m"] < 0.002
    assert back["objects"]["milk_1"]["untouched"]
    assert swap["objects"]["milk_1"]["stable_in_basket"]


@pytest.mark.parametrize(
    "change",
    [
        "text",
        "step",
        "order",
        "posture",
        "pose",
        "held",
        "frame",
        "measurement",
        "source",
        "program",
        "join",
        "before",
        "native",
        "clock",
        "film",
        "prefix",
        "reuse",
        "trajectory",
        "same_goal",
    ],
)
def test_grouping_cannot_hide_a_changed_input_or_incomplete_execution(change):
    data = release.read("decisions.json")
    study = release.read("branches.json")
    row = study["trials"][0]
    req = row["requests"][1]
    clip = study["media"]["juice-keep"]
    if change == "text":
        req["query"]["instruction"] = "换成牛奶。"
    elif change == "step":
        req["step"] += 1
    elif change == "order":
        study["trials"].reverse()
    elif change == "posture":
        row["before"]["velocity"][0] += 0.01
    elif change == "pose":
        req["state_sha256"] = "a" * 64
    elif change == "held":
        req["held"] = "milk_1"
    elif change == "frame":
        req["rgb_sha256"].reverse()
    elif change == "measurement":
        req["query"]["measurements"]["cartons"][1]["home"][0] += 1
    elif change == "source":
        row["starts"][-1]["seq"] = 1
    elif change == "program":
        row["starts"][-1]["call"]["xyz_mm"][1] += 1
    elif change == "join":
        row["join"]["start_errors"][1] = 1
    elif change == "before":
        row["starts"][4]["step"] -= 1
    elif change == "native":
        row["native"] = True
    elif change == "clock":
        clip["cpu_times"][1] = clip["cpu_times"][0]
    elif change == "film":
        clip["sha256"] = study["media"]["juice-swap"]["sha256"]
    elif change == "prefix":
        row["common_sha256"] = "f" * 64
    elif change == "reuse":
        row["requests"][1] = study["trials"][1]["requests"][1]
    elif change == "trajectory":
        row["trajectory_sha256"] = study["trials"][1]["trajectory_sha256"]
    elif change == "same_goal":
        row["join"] = None
    with pytest.raises(ValueError):
        release.branch_check(study, data)
