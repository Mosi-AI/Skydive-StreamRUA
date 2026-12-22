"""Write-only solver observations and their offline decoder. No motion APIs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ...shared.robotwin.feedback import ARMS, JOINTS

FILE = "feedback.bin"
HZ = 250
SUBSTEPS = 25
LINKS = tuple(f"panda_link{i}" for i in range(8)) + (
    "panda_hand",
    "panda_leftfinger",
    "panda_rightfinger",
)
DTYPE = np.dtype(
    [
        ("q", "<f4", (2, 9)),
        ("qd", "<f4", (2, 9)),
        ("drive", "<f4", (2, 9)),
        ("drive_velocity", "<f4", (2, 9)),
        ("links", "<f4", (2, len(LINKS), 7)),
        ("bar", "<f4", (7,)),
        ("impulse", "<f8", (5, 3)),
        ("impact", "<f8", (4,)),
    ]
)


def schema():
    return {
        "schema": "twin.feedback.1",
        "file": FILE,
        "hz": HZ,
        "sample_zero": "settled reset",
        "remaining": "physics-clock.jsonl, 25 samples per control interval",
        "bytes_per_sample": DTYPE.itemsize,
        "fields": [[key, kind, list(shape)] for key, kind, shape in DTYPE.descr],
        "joints": list(JOINTS),
        "joint_units": "7 rad, 2 m. Velocities per simulated second.",
        "arms": list(ARMS),
        "links": list(LINKS),
        "poses": "rendered links and bar, world XYZ m + quaternion WXYZ",
        "impulse": "net Ns on bar from L0,L1,R0,R1,others; world XYZ",
        "impact": "sum of Ns magnitudes: bar/nonfinger, arm/arm, self, arm/fixtures",
    }


def _write_pose(dest, pose):
    dest[:3], dest[3:] = pose.p, pose.q


class Feedback:
    """Capture both joint register banks and every visible rigid transform."""

    def __init__(self, task, run_dir):
        self.scene = task.scene
        self.bar = task.pieces["bar"]
        self.arms = []
        self.sides = {}
        self.pads = {}
        for i, side in enumerate(ARMS):
            arm = getattr(task.robot, side + "_entity")
            joints = arm.get_active_joints()
            if tuple(j.name for j in joints) != JOINTS:
                raise RuntimeError("Unexpected Panda register order")
            links = [arm.find_link_by_name(name) for name in LINKS]
            self.arms.append((arm, joints, links))
            self.sides.update({link.entity: i for link in arm.get_links()})
            for j, (jaw, _, _) in enumerate(getattr(task.robot, side + "_gripper")):
                self.pads[jaw.child_link.entity] = 2 * i + j
        self.row = np.empty(1, dtype=DTYPE)
        self.stream = (run_dir / FILE).open("xb", buffering=256 * 1024)
        self.count = 0
        try:
            self.append()
        except BaseException:
            self.close()
            raise

    def _contact(self, row):
        row["impulse"].fill(0)
        row["impact"].fill(0)
        for contact in self.scene.get_contacts():
            a, b = (c.entity for c in contact.bodies)
            if self.bar in (a, b):
                sign = 1 if a == self.bar else -1
                index = self.pads.get(b if sign == 1 else a, 4)
                for point in contact.points:
                    row["impulse"][index] += sign * point.impulse
                if index < 4:
                    continue
                category = 0
            elif a in self.sides and b in self.sides:
                category = 2 if self.sides[a] == self.sides[b] else 1
            elif a in self.sides or b in self.sides:
                category = 3
            else:
                continue
            row["impact"][category] += sum(
                float(np.linalg.norm(p.impulse)) for p in contact.points
            )

    def append(self):
        row = self.row[0]
        for i, (arm, joints, links) in enumerate(self.arms):
            row["q"][i] = arm.qpos
            row["qd"][i] = arm.qvel
            row["drive"][i] = [j.drive_target[0] for j in joints]
            row["drive_velocity"][i] = [j.drive_velocity_target[0] for j in joints]
            for dest, link in zip(row["links"][i], links, strict=True):
                _write_pose(dest, link.entity_pose)
        _write_pose(row["bar"], self.bar.pose)
        self._contact(row)
        if self.count == 0 or self.count % SUBSTEPS == 1:
            self.digest = hashlib.sha256()
        data = self.row.tobytes()
        self.stream.write(data)
        self.digest.update(data)
        self.count += 1

    def close(self):
        self.stream.close()


def rows(path: Path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def sample_times(run_dir: Path, controls=None) -> list[int]:
    if controls is None:
        controls = rows(run_dir / "states.jsonl")
    if not controls or controls[0]["step"] != 0:
        raise ValueError("Missing initialization clock")
    times = [controls[0]["end"]]
    clocks = rows(run_dir / "physics-clock.jsonl")
    for i, (row, tick) in enumerate(zip(controls[1:], clocks, strict=True), 1):
        values = tick["end_ns"]
        if not (
            row["step"] == tick["step"] == i
            and len(values) == SUBSTEPS
            and controls[i - 1]["end"] <= row["begin"] <= values[0]
            and times[-1] < values[0] < values[-1] <= row["end"]
            and all(type(t) is int for t in values)
            and values == sorted(set(values))
        ):
            raise ValueError(f"Invalid physical sample timestamps at step {i}")
        times.extend(values)
    return times


def read_samples(run_dir: Path, controls):
    """Validate all boundary encoders and every physical sample block."""
    path = run_dir / FILE
    count = 1 + (len(controls) - 1) * SUBSTEPS
    if count < 1 or path.stat().st_size != DTYPE.itemsize * count:
        raise ValueError("Missing or excess solver samples")
    samples = np.memmap(path, dtype=DTYPE, mode="r", shape=(count,))
    for key in DTYPE.names:
        if not np.isfinite(samples[key]).all():
            raise ValueError(f"Invalid physical values in {key}")
    for key in ("links", "bar"):
        if not np.allclose(
            np.linalg.norm(samples[key][..., 3:], axis=-1), 1, rtol=0, atol=2e-6
        ):
            raise ValueError(f"Invalid {key} rotations")
    for i, row in enumerate(controls):
        state = row["state"]
        end = i * SUBSTEPS
        start = end - SUBSTEPS + 1 if i else 0
        digest = hashlib.sha256(samples[start : end + 1].tobytes()).hexdigest()
        if not (
            i == row["step"] == state["step"]
            and state["physics_steps"] == end
            and digest == state["solver_sha256"]
        ):
            raise ValueError(f"Physical sample digest differs at step {i}")
        for j, key in enumerate(("", "right_")):
            for dense, field in (("q", "qpos"), ("qd", "qvel")):
                if not np.array_equal(samples[end][dense][j], state[key + field]):
                    raise ValueError(f"Encoder mismatch at step {i}")
        pose = samples[end]["bar"].astype(float)
        pose[2] -= 0.74
        if not np.array_equal(pose, state["objects"]["bar"]):
            raise ValueError(f"Rigid body mismatch at step {i}")
    return samples
