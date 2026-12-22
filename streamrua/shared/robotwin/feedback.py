"""One-way, fixed-size solver records independent of camera and model input."""

from __future__ import annotations

import numpy as np

from ...actions.robotwin import _PAD_M

FILE = "feedback.bin"
ARMS = ("left", "right")
BODIES = ("red", "jade", "violet")
JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8)) + (
    "panda_finger_joint1",
    "panda_finger_joint2",
)
DTYPE = np.dtype(
    [
        ("q", "<f4", (2, 9)),
        ("qd", "<f4", (2, 9)),
        ("drive", "<f4", (2, 9)),
        ("drive_velocity", "<f4", (2, 9)),
        ("tool", "<f8", (2, 7)),
        ("body", "<f8", (3, 7)),
    ]
)


def schema():
    return {
        "schema": "robotwin.feedback.1",
        "file": FILE,
        "sample_zero": "settled reset",
        "remaining": "one row after each PhysX step, indexed by physics-clock.jsonl",
        "hz": 250,
        "bytes_per_sample": DTYPE.itemsize,
        "fields": [[name, kind, list(shape)] for name, kind, shape in DTYPE.descr],
        "arms": list(ARMS),
        "joints": list(JOINTS),
        "bodies": list(BODIES),
        "joint_units": "7 rad, 2 m. Velocities per simulated second.",
        "pose": "table XYZ m then world quaternion WXYZ. Tool origin at pad midpoint.",
    }


class Feedback:
    """Capture both Panda drives, measured joints and physical body poses.

    Native joint registers are float32. Convert the tool offset and calibrated
    height in float64 as for the 10 Hz records. The file contains no wall
    timestamps, so independent replays can compare the entire byte stream.
    """

    def __init__(self, task, run_dir, table_z):
        self.table_z = table_z
        self.arms = []
        for side in ARMS:
            arm = getattr(task.robot, side + "_entity")
            joints = arm.get_active_joints()
            if tuple(j.name for j in joints) != JOINTS:
                raise ValueError("Unexpected Panda joint order")
            self.arms.append((arm, joints, arm.find_link_by_name("panda_hand")))
        self.bodies = [task.pieces[k] for k in BODIES]
        self.row = np.empty(1, dtype=DTYPE)
        self.stream = (run_dir / FILE).open("xb", buffering=256 * 1024)
        try:
            self.append()
        except BaseException:
            self.close()
            raise

    def append(self):
        row = self.row[0]
        for i, (arm, joints, hand) in enumerate(self.arms):
            row["q"][i] = arm.qpos
            row["qd"][i] = arm.qvel
            row["drive"][i] = [joint.drive_target[0] for joint in joints]
            row["drive_velocity"][i] = [j.drive_velocity_target[0] for j in joints]
            pose = hand.entity_pose
            mat = pose.to_transformation_matrix().astype(float)
            row["tool"][i, :3] = mat[:3, 3] + _PAD_M * mat[:3, 2]
            row["tool"][i, 2] -= self.table_z
            row["tool"][i, 3:] = pose.q
        for i, body in enumerate(self.bodies):
            pose = body.pose
            row["body"][i, :3] = pose.p
            row["body"][i, 2] -= self.table_z
            row["body"][i, 3:] = pose.q
        self.stream.write(self.row.tobytes())

    def close(self):
        self.stream.close()


def load(folder, intervals):
    path = folder / FILE
    total = 1 + 25 * intervals
    if intervals < 0 or path.stat().st_size != total * DTYPE.itemsize:
        raise ValueError("Incomplete or excess PhysX feedback")
    return np.memmap(path, mode="r", dtype=DTYPE, shape=(total,))
