"""Offline checks from raw model line to dense drives and measured geometry."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ...actions.robotwin import _LIMITS, _PAD_M, _hand_rotation
from ...shared.robotwin.dual_pose import DualPoseMove, audit_drives
from .cue import STRIDE, Encoder, TransferCue
from .feedback import ARMS, LINKS, SUBSTEPS

# Fixed joint origins in the pinned Panda URDF. The independent forward
# calculation is never imported by the solver or the camera paths.
JOINTS = (
    ((0, 0, 0.333), 0),
    ((0, 0, 0), -90),
    ((0, -0.316, 0), 90),
    ((0.0825, 0, 0), 90),
    ((-0.0825, 0.384, 0), -90),
    ((0, 0, 0), 90),
    ((0.088, 0, 0), 90),
)


def _require(value, message):
    if not value:
        raise ValueError(message)


def _apply(rotation, vector):
    return np.einsum("...ij,...j->...i", rotation, vector)


def forward(q):
    """Yield all visible transforms for batches of paired Panda encoders."""
    n = len(q)
    base = [[-0.215, -0.65, 0.75], [0.215, -0.65, 0.75]]
    pos = np.broadcast_to(base, (n, 2, 3))
    mat = np.broadcast_to(
        Rotation.from_euler("z", 90, degrees=True).as_matrix(), (n, 2, 3, 3)
    )
    yield pos, mat
    for axis, (xyz, tilt) in enumerate(JOINTS):
        pos = pos + _apply(mat, xyz)
        turn = Rotation.from_euler("z", q[..., axis].reshape(-1, 1)).as_matrix()
        mat = (
            mat
            @ Rotation.from_euler("x", tilt, degrees=True).as_matrix()
            @ turn.reshape(n, 2, 3, 3)
        )
        yield pos, mat
    pos = pos + _apply(mat, [0, 0, 0.107])
    mat = mat @ Rotation.from_euler("z", -45, degrees=True).as_matrix()
    yield pos, mat
    for sign, joint in ((1, 7), (-1, 8)):
        finger = pos + mat[..., 2] * 0.0584 + mat[..., 1] * (sign * q[..., joint, None])
        yield finger, mat


def tool(samples):
    link = samples["links"][:, :, LINKS.index("panda_hand")].astype(float)
    rot = Rotation.from_quat(np.roll(link[..., 3:], -1, axis=-1).reshape(-1, 4))
    matrix = rot.as_matrix().reshape(-1, 2, 3, 3)
    tcp = link[..., :3] + _PAD_M * matrix[..., 2] - [0, 0, 0.74]
    return tcp, matrix


def check_links(samples):
    peak_m = peak_rad = 0.0
    for base in range(0, len(samples), 1024):
        rows = samples[base : base + 1024]
        for index, (position, matrix) in enumerate(forward(rows["q"].astype(float))):
            recorded = rows["links"][:, :, index]
            quat = np.roll(recorded[..., 3:], -1, axis=-1).reshape(-1, 4)
            actual = Rotation.from_quat(quat).as_matrix().reshape(matrix.shape)
            delta = np.linalg.norm(position - recorded[..., :3], axis=-1)
            chord = np.linalg.norm(actual - matrix, axis=(-1, -2))
            peak_m = max(peak_m, float(delta.max()))
            peak_rad = max(
                peak_rad, float(2 * np.arcsin(min(1.0, chord.max() / np.sqrt(8))))
            )
    _require(peak_m < 5e-5 and peak_rad < 2e-4, "Link geometry differs from encoders")
    return {"max_fk_error_mm": peak_m * 1000, "max_fk_error_rad": peak_rad}


def check_cue(controls, samples):
    """Verify the speaker saw only measured encoder history, then replay it."""
    if len(controls) == 1:
        return None
    rows = samples[STRIDE::STRIDE]
    q = rows["q"].astype(float)
    pos, mat = list(forward(q))[8]
    tcp = pos + mat[..., 2] * _PAD_M - [0, 0, 0.74]
    expected = (
        np.stack(
            [
                tcp[..., 0],
                tcp[..., 2],
                q[..., 7:].sum(axis=2),
                rows["drive"][..., 7:].astype(float).sum(axis=2),
            ],
            axis=2,
        )
        * 1000
    )
    recorded = np.asarray([s["state"]["encoder_samples_50hz_mm"] for s in controls[1:]])
    _require(
        recorded.shape == (len(controls) - 1, SUBSTEPS // STRIDE, 2, 4)
        and np.allclose(recorded.reshape(expected.shape), expected, rtol=0, atol=0.005),
        "Speaker inputs disagree with Panda encoders",
    )
    speaker = TransferCue()
    for row, series in zip(controls[1:], recorded, strict=True):
        if row["version"] != 1:
            continue
        for i, pair in enumerate(series, 1):
            active = not row["done"] and i == len(series)
            if speaker.update(tuple(Encoder(*x.tolist()) for x in pair), active=active):
                return row["step"]
    return None


def _source(root, row, starts):
    key = row["seq"], row["index"]
    start = starts.pop(row["step"], None)
    _require(
        start
        and (start["seq"], start["index"]) == key
        and start["line"] == row["line"]
        and start["version"] == row["owner"],
        "Drive does not match a start event",
    )
    raw = (root / "queries" / f"{key[0]:04d}" / "raw.txt").read_text(encoding="utf8")
    lines = [s.strip(" \t\r") for s in raw.split("\n") if s.strip(" \t\r")]
    _require(
        0 <= key[1] < len(lines) and lines[key[1]] == row["line"],
        "Drive has no raw model line",
    )
    return DualPoseMove.parse(row["line"], _LIMITS)


def _reference(move, xyz, matrix, fraction):
    origin = Rotation.from_matrix(matrix)
    end = Rotation.from_euler("xyz", [move.roll, move.pitch, move.yaw], degrees=True)
    end *= Rotation.from_matrix(_hand_rotation(0))
    target = origin * Rotation.from_rotvec(fraction * (origin.inv() * end).as_rotvec())
    point = np.array([move.x, move.y, move.z]) / 1000
    return xyz + (point - xyz) * fraction, target


def check_drives(root, controls, events, samples):
    """No replay. Recompute the exact interpolation, opening and IK endpoints."""
    counts = audit_drives(controls, _LIMITS)
    starts = {}
    for event in events:
        if event["event"] == "start":
            tick = event["step"] + 1
            _require(tick not in starts, "Duplicate authority for a drive")
            starts[tick] = event
    control_samples = samples[::SUBSTEPS]
    tcp, rot = tool(control_samples)
    pos, attitude = list(forward(control_samples["drive"].astype(float)))[8]
    nominal = pos + _PAD_M * attitude[..., 2] - [0, 0, 0.74]
    used = set()
    prior = None
    peak_m = peak_rad = 0.0
    for i, step in enumerate(controls[1:], start=1):
        moving = not step["hold"]
        key = (step["seq"], step["index"]) if moving else None
        first = moving and key != prior
        if first:
            _require(key not in used, "Reused motion authority")
            command = _source(root, step, starts)
            used.add(key)
            origin = i - 1
        if moving:
            _require(
                step["line"] == controls[origin + 1]["line"],
                "Changed line during drive",
            )
            u = (i - origin) / command.ticks
            fraction = u * u * (3 - 2 * u)
        prior = key
        begin = (i - 1) * SUBSTEPS
        part = samples[begin + 1 : begin + 1 + SUBSTEPS]
        for hand, side in enumerate(ARMS):
            move = getattr(command, side) if moving else None
            action = step["state"]["action"][side]
            previous = samples[begin]["q" if first and move else "drive"][hand, :7]
            _require(
                np.array_equal(np.asarray(action["q_start"], "f"), previous),
                "Discontinuous arm drive",
            )
            trajectory = np.linspace(
                action["q_start"], action["q_target"], SUBSTEPS + 1
            )[1:]
            velocity = np.asarray(action["qd_target"], "f")
            _require(
                np.array_equal(part["drive"][:, hand, :7], trajectory.astype("f"))
                and np.all(part["drive_velocity"][:, hand, :7] == velocity),
                "Changed Panda drive registers",
            )
            native = -0.01 + np.asarray(action["gripper_ramp"]) * 0.06
            field = "right_drive_percent" if hand else "drive_percent"
            expected = np.linspace(
                controls[i - 1]["state"][field], step["state"][field], SUBSTEPS + 1
            )[1:]
            _require(
                np.allclose(
                    native, expected * float(np.float32(0.04)) / 100, rtol=0, atol=1e-12
                )
                and np.all(part["drive"][:, hand, 7:] == native.astype("f")[:, None]),
                "Changed finger target",
            )
            if move:
                xyz, target = _reference(
                    move, tcp[origin, hand], rot[origin, hand], fraction
                )
                peak_m = max(peak_m, float(np.linalg.norm(nominal[i, hand] - xyz)))
                actual = Rotation.from_matrix(attitude[i, hand])
                peak_rad = max(peak_rad, float((actual.inv() * target).magnitude()))
    _require(not starts, "Started command missing from states")
    velocity = np.diff(samples["drive"][:, :, 7:], axis=0) * 0.05
    _require(
        np.array_equal(velocity, samples["drive_velocity"][1:, :, 7:]),
        "Finger velocity mismatch",
    )
    _require(
        peak_m < 5e-5 and peak_rad < 2e-4, "Nominal IK drive disagrees with model line"
    )
    return {
        "commands": counts,
        "max_drive_error_mm": peak_m * 1000,
        "max_drive_error_rad": peak_rad,
    }
