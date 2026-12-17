"""CPU array and parser fixtures. No simulator, task rollout, model or film."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from streamrua.actions.robotwin import _LIMITS
from streamrua.v04.robotwin.dual_pose import DualPoseMove
from streamrua.v05.twin import adapter
from streamrua.v05.twin.cue import Encoder, TransferCue
from streamrua.v05.twin.feedback import DTYPE, read_samples, sample_times
from streamrua.v05.twin.geometry import Flight, duration, longest
from streamrua.v05.twin.layout import BAR_HALF, BASE, TRAYS
from streamrua.v05.twin.provenance import check_links, forward
from streamrua.v05.twin.score import _durable_turn, _edit, evaluate


def test_import_requires_explicit_cpu_setup(monkeypatch):
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    with pytest.raises(RuntimeError, match="lavapipe"):
        adapter._check_cpu()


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


def _static_contact_fixture():
    # A fixed test cuboid and abstract contact flags. No joint trajectory.
    samples = np.zeros(180, dtype=DTYPE)
    samples["bar"][:, 2:4] = [0.84, 1]
    contacts = np.zeros((len(samples), 6))
    contacts[:110, :2] = 0.001
    contacts[70:, 2:4] = 0.001
    samples["impulse"][:, :4, 2] = contacts[:, :4] * 0.38
    return samples, contacts


def test_dual_support_requires_overlap_and_exclusive_vertical_load():
    samples, contacts = _static_contact_fixture()
    ok, result = Flight(samples, contacts).support()
    assert ok and result["four_pad_ms"] == 160
    samples["impulse"][:, :2, 2] = 0
    assert not Flight(samples, contacts).support()[0]


@pytest.mark.parametrize(
    "fault", ["no_overlap", "single_pad", "gap", "external", "set_down", "same_hand"]
)
def test_no_credit_for_partial_contact(fault):
    samples, contacts = _static_contact_fixture()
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
    samples, contacts = _static_contact_fixture()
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
    state = dict(
        step=0,
        physics_steps=0,
        solver_sha256=hashlib.sha256(sample.tobytes()).hexdigest(),
        qpos=[0] * 9,
        qvel=[0] * 9,
        right_qpos=[0] * 9,
        right_qvel=[0] * 9,
        objects={"bar": [0.0, 0.0, -0.74, 1.0, 0.0, 0.0, 0.0]},
    )
    steps = [{"step": 0, "state": state}]
    assert len(read_samples(tmp_path, steps)) == 1
    sample["links"][0, 1, 4, 0] += 0.001
    with pytest.raises(ValueError, match="geometry"):
        check_links(sample)
    (tmp_path / "feedback.bin").write_bytes(sample.tobytes())
    with pytest.raises(ValueError, match="digest"):
        read_samples(tmp_path, steps)
