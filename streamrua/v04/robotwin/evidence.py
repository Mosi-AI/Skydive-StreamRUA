"""One-way physics telemetry. Never imported by the perception path."""

from __future__ import annotations

import json
import time

import numpy as np

from .scene import BASE_H, BIN_HALF, RIM_H, SUBSTEPS


class ContactLog:
    """Sample the two pad contacts with *each* movable body at 250 Hz."""

    def __init__(self, task, run_dir, table_z):
        self.scene = task.scene
        self.pieces = task.pieces
        self.objects = {body: key for key, body in self.pieces.items()}
        self.fingers = [
            joint.child_link.entity for joint, _, _ in task.robot.left_gripper
        ]
        self.containers = {entity: key for key, entity in task.bins.items()}
        self.bins = {
            key: {
                "center_xy_m": box.pose.p[:2].tolist(),
                "inner_half_xy_m": list(BIN_HALF),
                "floor_m": float(box.pose.p[2] + BASE_H - table_z),
                "rim_m": float(box.pose.p[2] + RIM_H - table_z),
            }
            for key, box in task.bins.items()
        }
        self._clock = (run_dir / "physics-clock.jsonl").open("x", buffering=1)
        self._tick = 0
        self._times = []
        self._samples = {k: [] for k in self.pieces}
        self._buffer = {k: [] for k in self.pieces}
        self._last = self._contacts(self.scene.get_contacts())
        self.feedback = None
        if task.runtime.feedback == "dense":
            from .feedback import Feedback

            try:
                self.feedback = Feedback(task, run_dir, table_z)
            except BaseException:
                self._clock.close()
                raise

    def _contacts(self, contacts):
        current = {key: [0.0, 0.0, 0.0, 0.0] for key in self.pieces}
        for contact in contacts:
            a, b = (body.entity for body in contact.bodies)
            if b in self.objects:
                a, b = b, a
            if a not in self.objects:
                continue
            if b in self.fingers:
                index = self.fingers.index(b)
            elif b in self.containers:
                index = 2 if self.containers[b] == "left" else 3
            else:
                continue
            current[self.objects[a]][index] += sum(
                float(np.linalg.norm(p.impulse)) for p in contact.points
            )
        return current

    def substep(self):
        self._times.append(time.monotonic_ns())
        if self.feedback is not None:
            self.feedback.append()
        self._last = self._contacts(self.scene.get_contacts())
        for key, data in self._last.items():
            self._buffer[key].append(data)

    def sample(self, contacts):
        """Seal a control interval after the native executor has finished."""
        if len(self._times) != SUBSTEPS:
            raise RuntimeError("Incomplete PhysX interval")
        self._tick += 1
        print(json.dumps({"step": self._tick, "end_ns": self._times}), file=self._clock)
        self._samples, self._buffer = self._buffer, {k: [] for k in self.pieces}
        self._times.clear()

    def state(self, tcp, table_z):
        poses = {}
        for key, piece in self.pieces.items():
            pose = piece.pose
            xyz = pose.p.astype(float)
            xyz[2] -= table_z
            poses[key] = xyz.tolist() + pose.q.tolist()
        return {
            "objects": poses,
            "bins": self.bins,
            "finger_impulse_Ns": {k: values[:2] for k, values in self._last.items()},
            "impulse_columns": ["finger0", "finger1", "bin_left", "bin_right"],
            "impulses_250hz_Ns": self._samples,
        }

    def close(self):
        try:
            self._clock.close()
        finally:
            if self.feedback is not None:
                self.feedback.close()
