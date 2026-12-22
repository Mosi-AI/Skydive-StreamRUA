"""CPU array and parser fixtures. No simulator, task rollout, model or film."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from streamrua.actions.robotwin import _LIMITS
from streamrua.shared.robotwin.dual_pose import DualPoseMove
from streamrua.v05.twin import adapter
from streamrua.v05.twin.cue import Encoder, TransferCue
from streamrua.v05.twin.feedback import DTYPE, read_samples, sample_times
from streamrua.v05.twin.geometry import Flight, duration, longest, momentum_balance
from streamrua.v05.twin.layout import BAR_HALF, BASE, TRAYS
from streamrua.v05.twin.provenance import check_links, forward
from streamrua.v05.twin.score import _durable_turn, _edit, evaluate


def test_import_requires_explicit_cpu_setup(monkeypatch):
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    with pytest.raises(RuntimeError, match="lavapipe"):
        adapter._check_cpu()


def test_benchmark_twin_only_starts_explicit_numeric_motion():
    from streamrua.bench.robotwin.environment import BlockLift

    robot = BlockLift.__new__(BlockLift)
    robot.info = {"limits": _LIMITS}
    robot.task = SimpleNamespace(arm=SimpleNamespace(qpos=np.zeros(9)))
    robot._tcp = lambda: (np.array([0.1, 0.02, 0.11]), 10)
    robot._opening = 0.37
    robot.start("MOVE 84 -7 124 60 31 47")
    assert robot._command.ticks == 47 and robot._command.grip == 31
    assert robot._turn == 50 and robot._from_opening == 0.37
    np.testing.assert_allclose(robot._span, [-0.016, -0.027, 0.014])
    for invalid in ("APPROACH A", "GRASP B", "LIFT A"):
        with pytest.raises(ValueError):
            robot.start(invalid)
    assert robot._command.ticks == 47


def test_d435_message_matches_full_plane():
    pytest.importorskip("cv2")
    from streamrua.shared.robotwin.vision import describe as legacy
    from streamrua.v05.twin.vision import describe

    rgb = np.full((81, 120, 3), 128, np.uint8)
    depth = np.full(rgb.shape[:2], 600.0)
    args = [rgb, depth, np.eye(3), np.eye(4)[:3], 0.74]
    assert describe(*args) == legacy(*args) == []
    # Two same-size patches, adjacent colors across the hue wrap, a masked
    # column, and a depth cut at the original 50 mm inclusive threshold.
    rgb[11:31, 15:35] = (255, 0, 1)
    rgb[11:31, 35:55] = (255, 1, 0)
    rgb[47:67, 70:110] = (100, 202, 40)
    depth[11:31, 35:55] += 50
    assert describe(*args) == legacy(*args)
    depth[11:31, 35:55] += 0.5
    depth[47:67, 90] = np.nan
    rgb[0, 0:30] = (76, 0, 0)
    rgb[-1, -30:] = (75, 0, 0)
    assert describe(*args) == legacy(*args)
    args[2] = np.array([[500.0, 0.0, 68.0], [0.0, 500.0, 42.0], [0.0, 0.0, 1.0]])
    assert describe(*args) == legacy(*args)
    with pytest.raises(ValueError, match="registered"):
        describe(rgb, depth[:-1], *args[2:])


def test_d435_sparse_components_and_even_medians():
    pytest.importorskip("cv2")
    from streamrua.shared.robotwin.vision import components
    from streamrua.v05.twin.vision import median8, regions

    rgb = np.zeros((19, 24, 3), np.uint8)
    depth = np.ones(rgb.shape[:2])
    rgb[6, 12] = (255, 25, 5)
    v, u, labels = regions(rgb, depth)
    assert list(zip(v, u, labels, strict=True)) == [(6, 12, 1)]
    rgb[7, 13] = (255, 25, 5)
    rgb[8, 12:14] = (5, 25, 255)
    v, u, labels = regions(rgb, depth)
    expected = components(rgb, depth)
    assert np.array_equal(labels, expected[v, u])
    values = np.array(
        [[24, 12, 0], [26, 1, 255], [80, 11, 254], [31, 45, 250]], np.uint8
    )
    for n in (1, 2, 3, 4):
        assert median8(values[:n]) == np.median(values[:n], axis=0).astype(int).tolist()


@pytest.mark.parametrize(
    "bad",
    [
        "MOVE6",
        "MOVE6 L 0 0 0 0 0 0 100",
        "MOVE6 X 0 0 0 0 0 0 100 10",
        "MOVE6 LR 0 0 0 0 0 0 100 10",
        "MOVE6 L 0 0 0 0 0 0 100 0",
        "MOVE6 L 0 0 0 0 0 0 100 10\nEND",
        "MOVE6 R 0 0 0 0 181 0 100 1",
        "MOVE6 L 0 0 0 NaN 0 0 100 1",
        "MOVE6 L 0 0 0 0 0 0 101 1",
    ],
)
def test_partial_and_invalid_lines_rejected(bad):
    with pytest.raises(ValueError):
        DualPoseMove.parse(bad, _LIMITS)


@pytest.mark.parametrize(("donor", "sign"), [(0, 1), (0, -1), (1, 1), (1, -1)])
def test_cue_only_after_release_and_lateral_travel(donor, sign):
    cue = TransferCue()
    open_jaw = Encoder(0, 90, 78, 80)
    loaded = Encoder(0, 90, 43, 25)

    def read(left, right, active=True):
        pair = (left, right) if donor == 0 else (right, left)
        return cue.update(pair, active=active)

    assert not read(loaded, open_jaw)
    assert not read(loaded, open_jaw)
    assert not read(loaded, loaded)
    assert not read(loaded, loaded)
    assert not read(Encoder(0, 90, 44, 80), loaded)
    assert not read(open_jaw, loaded)
    assert not read(open_jaw, Encoder(sign * 18, 90, 43, 25))
    assert not read(open_jaw, Encoder(sign * 22, 90, 43, 25), active=False)
    assert read(open_jaw, Encoder(sign * 23, 90, 43, 25))
    assert not read(open_jaw, Encoder(sign * 30, 90, 43, 25))


def test_cue_ignores_unloaded_and_low_openings():
    cue = TransferCue()
    for gap, drive, z in ((40, 40, 90), (20, 10, 12), (0, 0, 100), (80, 60, 100)):
        e = Encoder(0, z, gap, drive)
        for _ in range(5):
            assert not cue.update((e, e), active=True)
    assert cue.donor is None


def _contact_signals():
    # Synthetic detector inputs. A uniform displacement rate and opposed
    # horizontal pressure with a small negative normal projection on Z.
    samples = np.zeros(180, dtype=DTYPE)
    samples["bar"][:, 2] = 0.784 + (np.arange(len(samples)) - 1.5) * 0.0004
    samples["bar"][:, 3] = 1
    contacts = np.zeros((len(samples), 6))
    pair = [[0, -0.03, -0.00005], [0, 0.03, -0.00005]]
    samples["impulse"][:110, :2] = pair
    samples["impulse"][70:, 2:4] = pair
    contacts[:, :4] = np.linalg.norm(samples["impulse"][:, :4], axis=-1)
    return samples, contacts


def test_dual_support_requires_overlap_and_exclusive_vertical_load():
    samples, contacts = _contact_signals()
    ok, result = Flight(samples, contacts).support()
    assert ok and result["four_pad_ms"] == 160
    assert result["original_normal_only_pass"] is False
    assert result["donor_vertical_impulse_over_weight"] < 0
    assert result["donor_balance"][
        "total_support_over_weight_estimate"
    ] == pytest.approx(1, abs=1e-4)
    samples["impulse"][:, :2] = 0
    assert not Flight(samples, contacts).support()[0]


@pytest.mark.parametrize(
    "fraction,passed", [(0, False), (0.195, False), (0.20, False), (0.25, True)]
)
def test_ballistic_and_threshold_signals(fraction, passed):
    samples, contacts = _contact_signals()
    # Analytic scalar parabola. At zero support this is free fall even if
    # both fingers report pressure. The threshold remains strictly > 20%.
    t = np.arange(len(samples)) / 250
    samples["bar"][:, 2] = 1.4 - 0.5 * 9.81 * (1 - fraction) * t**2
    check = momentum_balance(samples, contacts, (2, 65), 0)
    assert check["passed"] is passed
    assert check["total_support_over_weight_estimate"] == pytest.approx(
        fraction, abs=1e-4
    )


@pytest.mark.parametrize(
    "fault",
    ["no_contact", "single_pad", "weak", "parallel", "tray", "external", "jump"],
)
def test_kinematic_support_alone_is_insufficient(fault):
    samples, contacts = _contact_signals()
    if fault == "no_contact":
        contacts[:, :2] = 0
    elif fault == "single_pad":
        samples["impulse"][9, 0] = 0
    elif fault == "weak":
        contacts[:, :2] *= 0.001
        samples["impulse"][:, :2] *= 0.001
    elif fault == "parallel":
        samples["impulse"][:, 0] = samples["impulse"][:, 1]
    elif fault == "tray":
        contacts[8, 5] = 0.05
    elif fault == "external":
        samples["impact"][9, 0] = 0.05
    elif fault == "jump":
        samples["bar"][18, 0] = 0.01
    check = momentum_balance(samples, contacts, (2, 65), 0)
    assert not check["passed"]


def test_interrupted_support_cannot_hide_in_long_average():
    samples, contacts = _contact_signals()
    acceleration = np.zeros(len(samples))
    acceleration[18:41] = -9.81
    samples["bar"][:, 2] = 1.1 + np.cumsum(np.cumsum(acceleration)) / 250**2
    check = momentum_balance(samples, contacts, (2, 65), 0)
    assert check["total_support_over_weight_estimate"] > 0.5
    assert check["min_20_step_mean"] < 0.001
    assert not check["passed"]


def test_no_momentum_without_interval_or_leading_positions():
    samples, contacts = _contact_signals()
    for window in (None, (0, 65), (2, 20)):
        assert not momentum_balance(samples, contacts, window, 0)["passed"]


@pytest.mark.parametrize(
    "fault", ["no_overlap", "single_pad", "gap", "external", "set_down", "same_hand"]
)
def test_no_credit_for_partial_contact(fault):
    samples, contacts = _contact_signals()
    if fault == "no_overlap":
        contacts[70:110, 2:4] = 0
    if fault == "single_pad":
        contacts[70:110, 2] = 0
    if fault == "gap":
        contacts[156, :4] = 0
    if fault == "external":
        samples["impact"][150, 0] = 0.01
    if fault == "set_down":
        samples["bar"][150, 2] = 0.76
    if fault == "same_hand":
        contacts[110:, :4] = [0.001, 0.001, 0, 0]
    assert not Flight(samples, contacts).support()[0]


def test_all_rotated_corners_must_fit():
    samples, contacts = _contact_signals()
    samples["bar"][:, :3] = [*TRAYS["right"][0], 0.74 + BASE + BAR_HALF[2]]
    _, flat = Flight(samples, contacts).landing()
    assert flat["settle_min_corner_margin_mm"] > 0
    samples["bar"][:, 3:] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    _, turned = Flight(samples, contacts).landing()
    assert turned["settle_min_corner_margin_mm"] < 0


def test_turn_rejects_jitter_and_hand_only_motion():
    x = np.zeros(40)
    assert _durable_turn(x, x, 10, 39) is None
    x[12:21] = -0.002
    assert _durable_turn(x, x, 10, 39) is None
    x[21] = -0.002
    assert _durable_turn(x, x, 10, 39) == 12
    assert _durable_turn(np.zeros(40), x, 10, 39) is None
    assert duration(longest(x < 0)) == 10


def test_clip_start_and_audible_packet_use_source_clock():
    controls = [{"end": t} for t in range(0, 401, 100)]
    events = [
        {"event": "final", "version": 1, "text": "one"},
        {"event": "speech", "version": 2, "start_ns": 120, "step": 2},
        {
            "event": "final",
            "version": 2,
            "text": "two",
            "onset_ns": 152,
            "final_ns": 230,
        },
    ]
    empty = SimpleNamespace(shared=None)
    ok, edit = _edit(empty, controls, events, list(range(0, 401, 4)), "stream")
    assert not ok
    assert edit["trigger_step"] == 1
    assert edit["start_sample"] == 30 and edit["audible_sample"] == 38
    assert edit["asr_sample"] == 57


def test_physical_clocks_require_all_substeps(tmp_path):
    controls = [{"step": 0, "end": 0}, {"step": 1, "begin": 1, "end": 26}]
    path = tmp_path / "physics-clock.jsonl"
    path.write_text(json.dumps({"step": 1, "end_ns": list(range(1, 26))}))
    assert sample_times(tmp_path, controls) == list(range(26))
    path.write_text(json.dumps({"step": 1, "end_ns": [1] * 25}))
    with pytest.raises(ValueError, match="timestamps"):
        sample_times(tmp_path, controls)
    assert not evaluate(tmp_path)["success"]


def test_capture_detects_changed_byte_and_render_geometry(tmp_path):
    from scipy.spatial.transform import Rotation

    sample = np.zeros(1, dtype=DTYPE)
    for i, (p, r) in enumerate(forward(sample["q"])):
        sample["links"][:, :, i, :3] = p
        quat = Rotation.from_matrix(r[0].copy()).as_quat()
        sample["links"][:, :, i, 3:] = np.roll(quat, 1, axis=-1)
    sample["bar"][0, 3] = 1
    assert check_links(sample)["max_fk_error_mm"] < 0.001
    (tmp_path / "feedback.bin").write_bytes(sample.tobytes())
    state = {
        "step": 0,
        "physics_steps": 0,
        "solver_sha256": hashlib.sha256(sample.tobytes()).hexdigest(),
        "qpos": [0] * 9,
        "qvel": [0] * 9,
        "right_qpos": [0] * 9,
        "right_qvel": [0] * 9,
        "objects": {"bar": [0.0, 0.0, -0.74, 1.0, 0.0, 0.0, 0.0]},
    }
    steps = [{"step": 0, "state": state}]
    assert len(read_samples(tmp_path, steps)) == 1
    sample["links"][0, 1, 4, 0] += 0.001
    with pytest.raises(ValueError, match="geometry"):
        check_links(sample)
    (tmp_path / "feedback.bin").write_bytes(sample.tobytes())
    with pytest.raises(ValueError, match="digest"):
        read_samples(tmp_path, steps)
