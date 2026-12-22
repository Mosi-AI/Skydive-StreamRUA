"""One-way solver telemetry for the two original three-object scenes."""

from __future__ import annotations

import hashlib

import numpy as np

from ...shared.robotwin.feedback import ARMS, BODIES, JOINTS
from .feedback import FILE, HZ, LINKS, SUBSTEPS, _write_pose

DTYPE = np.dtype(
    [
        ("q", "<f4", (2, 9)),
        ("qd", "<f4", (2, 9)),
        ("drive", "<f4", (2, 9)),
        ("drive_velocity", "<f4", (2, 9)),
        ("links", "<f4", (2, len(LINKS), 7)),
        ("body", "<f4", (len(BODIES), 7)),
    ]
)


def schema():
    return {
        "schema": "twin.sorting.1",
        "file": FILE,
        "hz": HZ,
        "bytes_per_sample": DTYPE.itemsize,
        "fields": [[key, kind, list(shape)] for key, kind, shape in DTYPE.descr],
        "arms": list(ARMS),
        "bodies": list(BODIES),
        "joints": list(JOINTS),
        "links": list(LINKS),
        "joint_units": "7 rad then 2 m. Velocities per simulated second.",
        "pose": "world XYZ m and quaternion WXYZ",
        "clock": "settled reset, then 25 records per physics-clock.jsonl row",
    }


class Recorder:
    def __init__(self, task, root, *, bodies=BODIES, dtype=DTYPE):
        self.arms = []
        for side in ARMS:
            body = getattr(task.robot, side + "_entity")
            joints = body.get_active_joints()
            if tuple(j.name for j in joints) != JOINTS:
                raise ValueError("Unexpected Panda register order")
            self.arms.append(
                (body, joints, [body.find_link_by_name(name) for name in LINKS])
            )
        self.bodies = [task.pieces[k] for k in bodies]
        self.buffer = np.empty(1, dtype=dtype)
        self.stream = (root / FILE).open("xb", buffering=256 * 1024)
        self.count = 0
        try:
            self.append()
        except BaseException:
            self.close()
            raise

    def append(self):
        row = self.buffer[0]
        for i, (arm, joints, links) in enumerate(self.arms):
            row["q"][i] = arm.qpos
            row["qd"][i] = arm.qvel
            row["drive"][i] = [j.drive_target[0] for j in joints]
            row["drive_velocity"][i] = [j.drive_velocity_target[0] for j in joints]
            for dest, link in zip(row["links"][i], links, strict=True):
                _write_pose(dest, link.entity_pose)
        for dest, body in zip(row["body"], self.bodies, strict=True):
            _write_pose(dest, body.pose)
        self._instrument(row)
        if not self.count or self.count % SUBSTEPS == 1:
            self.digest = hashlib.sha256()
        data = self.buffer.tobytes()
        self.stream.write(data)
        self.digest.update(data)
        self.count += 1

    def close(self):
        self.stream.close()

    def _instrument(self, row):
        """Optional read-only instrumentation at the same solver boundary."""


def read(root, controls, times):
    count = 1 + (len(controls) - 1) * SUBSTEPS
    path = root / FILE
    if (
        count < 1
        or count != len(times)
        or path.stat().st_size != count * DTYPE.itemsize
    ):
        raise ValueError("Incomplete or excess 250 Hz telemetry")
    raw = np.memmap(path, dtype=DTYPE, mode="r", shape=(count,))
    for name in DTYPE.names:
        if not np.isfinite(raw[name]).all():
            raise ValueError(f"Invalid {name} samples")
    for name in ("links", "body"):
        if not np.allclose(
            np.linalg.norm(raw[name][..., 3:], axis=-1), 1, atol=2e-6, rtol=0
        ):
            raise ValueError(f"Invalid {name} rotations")
    for i, row in enumerate(controls):
        state = row["state"]
        end = i * SUBSTEPS
        begin = end - SUBSTEPS + 1 if i else 0
        if not (
            row["step"] == state["step"] == i
            and state["physics_steps"] == end
            and state["solver_sha256"]
            == hashlib.sha256(raw[begin : end + 1].tobytes()).hexdigest()
            and state["first_solver_ns"] == (times[begin] if i else None)
        ):
            raise ValueError(f"Inconsistent solver record at step {i}")
        for arm, prefix in enumerate(("", "right_")):
            for key, field in (("q", "qpos"), ("qd", "qvel")):
                if not np.array_equal(raw[end][key][arm], state[prefix + field]):
                    raise ValueError(f"{field} disagrees with joint registers")
        for name, pose in zip(BODIES, raw[end]["body"], strict=True):
            table = pose.astype(float)
            table[2] -= 0.74
            if not np.array_equal(table, state["objects"][name]):
                raise ValueError(f"{name} pose differs from physical sample")
    return raw
