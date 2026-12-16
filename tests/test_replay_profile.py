"""CPU-only regression tests for the two measured physics replays."""

import json
import math
from copy import deepcopy
from hashlib import sha256

import pytest

from streamrua import replay_profile as profile
from tools import grounding

# Only these coordinates differed in the seven Haswell resets, in millimetres.
# Rebuild each complete measurement from the public frame, including its hashes.
XY_CHANGES = [
    (0, "basket_1", 0, -0.6552571742505053),
    (0, "tomato_sauce_1", 1, 60.060797038751254),
    (0, "orange_juice_1", 1, 29.998372153885807),
    (1, "milk_1", 1, -243.77954651779538),
    (1, "basket_1", 0, -13.736493426263417),
    (1, "tomato_sauce_1", 0, -149.76095092862954),
    (1, "tomato_sauce_1", 1, 60.06079703875126),
    (2, "basket_1", 0, 8.391006266134855),
    (2, "orange_juice_1", 1, 29.998372153885803),
    (3, "basket_1", 0, -14.279670195936376),
    (3, "tomato_sauce_1", 0, -149.76095092862954),
    (3, "tomato_sauce_1", 1, 60.060797038751275),
    (4, "milk_1", 0, -123.62999756172016),
    (4, "basket_1", 0, -0.6506911950970962),
    (4, "tomato_sauce_1", 1, 60.06079703875149),
    (4, "orange_juice_1", 0, 150.00006520572833),
    (4, "orange_juice_1", 1, 29.99837215388581),
    (5, "milk_1", 1, -242.38277511587557),
    (5, "basket_1", 1, 268.83878716100486),
    (5, "orange_juice_1", 0, 150.0000652057283),
    (6, "tomato_sauce_1", 1, 60.06079703875127),
]


@pytest.fixture
def pinned(monkeypatch):
    monkeypatch.delenv("STREAMRUA_STRICT_REPLAY", raising=False)
    monkeypatch.setenv("OPENBLAS_CORETYPE", "Haswell")


@pytest.fixture
def views(pinned, monkeypatch):
    data = json.loads((grounding.DATA / "camera/grounding.json").read_text())
    measured = deepcopy(data["views"])
    for seed, name, axis, value in XY_CHANGES:
        xy = measured[seed]["ref"][name]["xy"]
        assert 0 < abs(xy[axis] - value) < 2e-13
        xy[axis] = value
    monkeypatch.setattr(grounding, "geometry", lambda seed: (measured[seed], None))
    return data, measured


def test_all_seven_resets_reproduce_the_same_14_scores(views):
    data, measured = views
    pairs = profile._haswell()["Projection or depth measurement"]
    assert len(pairs) == len(measured) == 7
    for recorded, observed in zip(data["views"], measured, strict=True):
        assert pairs[profile.digest(recorded)] == profile.digest(observed)
    assert grounding.audit(data, physics=True)["correct"] == 14
    assert grounding.measure(measured, data["pixels"], data["pairs"]) == data["report"]


@pytest.mark.parametrize(
    "change", ["ref", "uv", "book", "rgb", "board", "path", "seed"]
)
def test_any_other_geometry_fails_at_the_changed_seed(views, change):
    data, measured = views
    view = measured[3]
    if change == "ref":
        xy = view["ref"]["basket_1"]["xy"]
        xy[0] = math.nextafter(xy[0], math.inf)
    elif change == "uv":
        view["ref"]["milk_1"]["uv"][0] += 1
    elif change == "book":
        view["book"]["A"]["rect"][0] += 1
    elif change == "seed":
        view["seed"] += 1
    else:
        view[change] = "x" + view[change]
    with pytest.raises(ValueError, match=r"Projection or depth measurement.*seed 3"):
        grounding.audit(data, physics=True)


def test_replay_scores_are_recomputed_even_for_a_known_pair(views, monkeypatch):
    data, measured = views
    measure = grounding.measure

    def score(batch, *args):
        result = measure(batch, *args)
        if batch[0] is measured[0]:
            result["correct"] -= 1
        return result

    monkeypatch.setattr(grounding, "measure", score)
    with pytest.raises(ValueError, match="Recomputed localization metrics"):
        grounding.audit(data, physics=True)


def test_both_operands_and_check_name_are_bound(views):
    data, measured = views
    before = data["views"][0]
    with pytest.raises(ValueError):
        profile.check("First step", before, measured[0])
    with pytest.raises(ValueError):
        profile.check("Projection or depth measurement", before, measured[1])
    with pytest.raises(ValueError):
        profile.check("Projection or depth measurement", measured[0], before)
    before["ref"]["basket_1"]["xy"][0] += 1e-14
    with pytest.raises(ValueError):
        profile.check("Projection or depth measurement", before, measured[0])


@pytest.mark.parametrize("kernel", ["", "SkylakeX", "Haswell", "Zen"])
def test_profile_only_on_selected_kernel_and_strict_mode_wins(
    views, monkeypatch, kernel
):
    data, _ = views
    monkeypatch.setenv("OPENBLAS_CORETYPE", kernel)
    if kernel in {"Haswell", "Zen"}:
        grounding.audit(data, physics=True)
    else:
        with pytest.raises(ValueError):
            grounding.audit(data, physics=True)
    monkeypatch.setenv("STREAMRUA_STRICT_REPLAY", "1")
    with pytest.raises(ValueError, match="seed 0"):
        grounding.audit(data, physics=True)
    monkeypatch.setattr(grounding, "geometry", lambda seed: (data["views"][seed], None))
    grounding.audit(data, physics=True)


def test_whole_sequence_is_bound_including_order_endpoints_and_control(
    pinned, monkeypatch
):
    original = [{"step": i, "rgb": str(i), "action": [i / 10]} for i in range(5)]
    avx = deepcopy(original)
    avx[1]["action"][0] = math.nextafter(0.1, 1)
    avx[3]["rgb"] = "different"
    table = {"camera": {profile.digest(original): profile.digest(avx)}}
    monkeypatch.setattr(profile, "_haswell", lambda: table)

    def series(a, b):
        seq = profile.Series("camera")
        for lhs, rhs in zip(a, b, strict=True):
            seq.append(lhs, rhs)
        return seq

    series(original, avx).verify()
    series(original, original).verify()
    for first, second in (
        (original[1:], avx[1:]),
        (original[:-1], avx[:-1]),
        (original[::-1], avx[::-1]),
        (original, [*avx[:3], *original[3:]]),
        (original, [*avx[:-1], avx[3]]),
        (original, [*original[:2], *avx[2:]]),
    ):
        with pytest.raises(ValueError, match="first difference at record"):
            series(first, second).verify()
    frozen = series(original, avx)
    avx[1]["action"][0] += 0.01
    frozen.verify()
    with pytest.raises(ValueError):
        series(original, avx).verify()


def test_profile_inputs_are_finite_and_the_table_is_frozen():
    with pytest.raises(ValueError):
        profile.digest([float("nan")])
    assert sum(map(len, profile._haswell().values())) == 171
    raw = (grounding.ROOT / "streamrua/replay_profiles.json").read_bytes()
    assert (
        sha256(raw).hexdigest()
        == "78f5c27d8ea284e50826849a771f8fd1fdb9ae161324ed9c910554162eb8b71a"
    )
