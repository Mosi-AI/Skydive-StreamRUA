"""Calibrated vision, proprioception and the v0.3 numeric actuator interface."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from ...actions.robotwin import _LIMITS, _PAD_M, RoboTwin, _hand_rotation, _measure
from .evidence import ContactLog
from .scene import PHYSICS_HZ, SUBSTEPS, TABLE
from .vision import describe, head_rgbd

HEAD_ONLY = "robotwin.head_rgbd_only.1"

SENSOR_PROTOCOL = (
    "Command the left Panda. Its counterpart is parked. Use the viewer's left "
    "(positive X) and right (negative X), not the robot's. Positive Y points "
    "toward the camera. Tool tips extend 8.9 mm below the pad midpoint. "
    "The percent drive sets the desired gap, from 0 to 80 mm. Contact can stop "
    "the fingers before the drive target. A measurement is not a drive command. "
    "Each MOVE eases to a stop along a straight segment, interpolating yaw, "
    "position and aperture together. Choose every duration for smooth motion."
)


def capture(scene, camera):
    scene.update_render()
    camera.take_picture()
    rgb = (camera.get_picture("Color")[:, :, :3] * 255).clip(0, 255).astype("uint8")
    return Image.fromarray(rgb)


def projection(camera, table_z):
    extrinsic = camera.get_extrinsic_matrix().astype(float)
    extrinsic[:, 3] += table_z * extrinsic[:, 2]
    return camera.get_intrinsic_matrix().astype(float) @ extrinsic


def project(matrix, xyz):
    x, y, z = matrix @ np.r_[xyz, 1.0]
    return [float(x / z), float(y / z)] if z > 0 else None


class Destination(RoboTwin):
    """Share the numeric drives only. No target labels or lift policy are set up."""

    def __init__(self, task, seed, run_dir, revision, rgbd="native"):
        self.task = task
        self._revision = revision
        self._rgbd = rgbd
        self._storage = self._pending = None
        self._depth_dir = run_dir / "depth"
        if revision >= 2:
            self._depth_dir.mkdir()
        self._table_z = TABLE + float(task.table_z_bias)
        self._substeps = SUBSTEPS
        self._travel = float(task.arm.get_qlimits()[7, 1])
        self._opening = self._jaw_mm() / (2000 * self._travel)
        self._projection = None
        self.info = {
            "backend": "RoboTwin 2.0 / SAPIEN 3.0.0b1 / PhysX CPU",
            "task": "Change the Destination / custom interrupted transfer",
            "native": True,
            "adapter_revision": revision,
            "sensor_protocol_revision": 3,
            "rgbd": self._rgbd,
            "seed": seed,
            "hz": PHYSICS_HZ // SUBSTEPS,
            "physics_hz": PHYSICS_HZ,
            "substeps": SUBSTEPS,
            "limits": [list(pair) for pair in _LIMITS],
            "sensor_protocol": SENSOR_PROTOCOL,
            "render_device": task.device_name,
            "upstream_revision": os.environ["ROBOTWIN_REVISION"],
            "table_z_m": self._table_z,
            "tcp": "Panda pad midpoint, 103.4 mm along panda_hand local +Z",
            "pose_format": "table x y z (m), world qw qx qy qz",
            "grip_range_mm": [0, round(2000 * self._travel, 3)],
            "camera": "RoboTwin Large_D435 RGB-D 640x480, unmarked.",
            "assistance": (
                "RGB-D regions and encoder state. The model sets all waypoints, yaw, "
                "opening and duration. Pinocchio IK and native dense drives. "
                "Rigid body states and contact impulses are for offline scoring only."
            ),
        }
        self.step = 0
        self._command = self._action = self._frame = None
        self._film_step = -1
        # Compile Mesa shaders once during startup. The opening frame is kept
        # exactly as rendered, and the startup cost is kept in the run metadata.
        started = time.monotonic_ns()
        if task.film is None:
            self.info["capture_protocol"] = HEAD_ONLY
        else:
            self._projection = projection(task.film, self._table_z)
            self.info["film_size"] = list(task.observer_size)
            self.info["film_projection_from_table_m"] = self._projection.tolist()
            self.info["camera"] += " Separate film camera."
            self.frame()
        self.image()
        self.info["camera_warmup_ms"] = (time.monotonic_ns() - started) / 1e6
        self.info["intrinsic_cv"] = self._intrinsic.tolist()
        self.info["extrinsic_cv"] = self._extrinsic.tolist()
        self._evidence = ContactLog(task, run_dir, self._table_z)
        task.on_substep = self._evidence.substep
        if revision >= 2 and self._rgbd == "single":
            self._storage = ThreadPoolExecutor(1, thread_name_prefix="depth")

    def frame(self):
        if self.task.film is None:
            raise RuntimeError("No live observer. Use the recorded physical samples.")
        if self.step != self._film_step:
            self._film_frame = capture(self.task.scene, self.task.film)
            self._film_step = self.step
        return self._film_frame.copy()

    def image(self):
        self._sense()
        return self._frame.copy()

    def _sense(self):
        if self._frame is not None:
            return
        if self._rgbd == "native":
            super()._sense()
        else:
            self._rgb, self._depth, self._intrinsic, self._extrinsic = head_rgbd(
                self.task
            )
            self._frame = Image.fromarray(self._rgb)
        if self._revision >= 2:
            path = self._depth_dir / f"{self.step}.npy"
            if self._storage is None:
                self._save(path, self._depth)
            else:
                # Only an immutable CPU array leaves the simulation thread.
                # Bound the queue and surface I/O failures before sealing a run.
                if self._pending:
                    self._pending.result()
                self._pending = self._storage.submit(self._save, path, self._depth)

    @staticmethod
    def _save(path, depth):
        with path.open("xb") as file:
            np.save(file, depth, allow_pickle=False)

    def proprioception(self):
        """Current encoder state alone. Never acquire or reuse a camera frame."""
        xyz, yaw = self._tcp()
        joints = np.rad2deg(self.task.arm.qpos[:7].astype(float)).round(2).tolist()
        return (
            f"Pad XYZ mm {(1000 * xyz).round(2).tolist()}, yaw {yaw:.2f} deg. "
            f"Measured opening {self._jaw_mm():.2f} mm. Drive {100 * self._opening:.2f}%.\n"
            f"Arm joints deg {joints}."
        )

    def observe(self):
        # Only the RGB-D camera and joint encoders are queried. The full state
        # and the contact log are intentionally inaccessible to model prompts.
        self._sense()
        k, e = self._intrinsic, self._extrinsic
        measure = describe if self._revision >= 2 else _measure
        regions = measure(self._rgb, self._depth, k, e, self._table_z)
        caption = (
            "RGB-D head camera 640x480. Visible high-chroma surfaces only, "
            "possibly occluded. Pixel (u,v) origin top left. Table XYZ mm."
        )
        if self._revision >= 2:
            caption += (
                " Top = visible upper surface bounding rectangle, center, "
                "width x height and angle of width from +X."
            )
        return "\n".join(
            [
                self.proprioception(),
                caption,
                *(regions or ["No visible regions."]),
            ]
        )

    def start(self, move):
        super().start(move)
        if self._revision >= 2:
            from scipy.spatial.transform import Rotation

            # The native Panda home pose is tilted. Starting a new command
            # must not instantly snap the wrist vertical on its first tick.
            actual = self.task.hand.entity_pose.to_transformation_matrix()[:3, :3]
            relative = _hand_rotation(self._yaw).T @ actual
            self._tilt = Rotation.from_matrix(relative).as_rotvec()

    def _solve(self, xyz, yaw):
        if self._revision == 1:
            return super()._solve(xyz, yaw)
        import sapien
        from scipy.spatial.transform import Rotation

        u = (self._age + 1) / self._command.ticks
        fraction = u * u * (3 - 2 * u)
        residual = Rotation.from_rotvec((1 - fraction) * self._tilt)
        rotation = Rotation.from_matrix(_hand_rotation(yaw)) * residual
        origin = xyz - _PAD_M * rotation.as_matrix()[:, 2]
        origin[2] += self._table_z
        pose = sapien.Pose(origin, np.roll(rotation.as_quat(), 1))
        task = self.task
        q, ok, error = task.pin.compute_inverse_kinematics(
            task.hand.index,
            task.arm.pose.inv() * pose,
            self._reference,
            eps=2e-6,
            dt=0.7,
            max_iterations=80,
        )
        if not ok or not np.all(
            (q[:7] >= task.limits[:, 0]) & (q[:7] <= task.limits[:, 1])
        ):
            raise ValueError(
                f"Unreachable Panda pose at tick {self.step + 1}, IK error {error}"
            )
        return q

    def state(self):
        row = super().state()
        if self._projection is not None:
            row["film_tcp_px"] = project(self._projection, row["eef"])
        row.update(
            drive_percent=100 * self._opening,
            right_qpos=self.task.robot.right_entity.qpos.tolist(),
            right_qvel=self.task.robot.right_entity.qvel.tolist(),
        )
        return row

    def score(self, target):
        raise RuntimeError("Use evaluate() on the closed episode")

    def close(self):
        if self.task is not None:
            try:
                if self._storage:
                    self._storage.shutdown(wait=True)
                if self._pending:
                    self._pending.result()
            finally:
                self.task.on_substep = self.task.render_substep = None
                self._evidence.close()
                super().close()


class CheckedDestination(Destination):
    """Reject unreachable model segments before their first physical tick."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._remaining = []

    def start(self, move):
        from .control import validate_segment

        self._remaining = validate_segment(self, move, self.step)[::-1]

    def tick(self):
        if not self._remaining:
            raise RuntimeError("Call start() before tick()")
        tick = self._remaining.pop()
        self._drive(tick.start, tick.target, tick.opening)
        return not self._remaining

    def hold(self):
        if self._remaining:
            raise RuntimeError("Cannot hold while a model motion is pending")
        super().hold()
