"""Numerical Panda commands in the native RoboTwin two-block scene."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .base import Move

# panda_hand local +Z points along the fingers. The inner pad faces in the
# collision meshes span 94.6..112.1 mm from the hand origin. RoboTwin's
# nominal 80 mm reference is proximal to the pads.
_PAD_M = 0.1034
_LIMITS = ((-500, 500), (-350, 300), (0, 450))


def _measure(rgb, depth, intrinsic, extrinsic, table_z):
    """Visible surfaces only, using the current D435 RGB and optical depth in mm."""
    import cv2

    chroma = np.ptp(rgb, axis=2)
    mask = (chroma > 75) & np.isfinite(depth) & (depth > 0)
    count, components, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8)
    )
    inv_k = np.linalg.inv(intrinsic.astype(float))
    results = []
    for i in sorted(range(1, count), key=lambda j: -stats[j, 4]):
        x, y, w, h, area = stats[i]
        if area < 20 or len(results) == 8:
            break
        v, u = np.nonzero(components == i)
        rays = np.column_stack((u + 0.5, v + 0.5, np.ones(len(u)))) @ inv_k.T
        optical = rays * depth[v, u, None]
        xyz = (optical - 1000 * extrinsic[:, 3]) @ extrinsic[:, :3]
        xyz[:, 2] -= 1000 * table_z
        bounds = np.stack((xyz.min(axis=0), xyz.max(axis=0))).round(1).tolist()
        color = np.median(rgb[v, u], axis=0).astype(int).tolist()
        line = (
            f"pixels ({x},{y})..({x + w - 1},{y + h - 1}), RGB {color}, "
            f"XYZ bounds mm {bounds[0]}..{bounds[1]}"
        )
        # Describe the footprint of the observed upper surface, without
        # extrapolating an occluded body, choosing a grasp, or tracking a target.
        top = xyz[xyz[:, 2] >= np.percentile(xyz[:, 2], 98) - 1.5, :2]
        if len(top) >= 20:
            rect = cv2.minAreaRect(top.astype(np.float32))
            if min(rect[1]) > 3:
                corners = cv2.boxPoints(rect).astype(float).round(1).tolist()
                line += f", visible upper face bounding rectangle XY mm {corners}"
        results.append(line)
    return results


MIN_LIFT = 0.08
MIN_TICKS = 5
MAX_DISTURBANCE = 0.005
MIN_IMPULSE = 1e-6


class _Evidence:
    """Isolate actor poses and contact histories from motion and camera inputs."""

    def __init__(self, scene, seed, *, swap_labels=False):
        pairs = [(scene.block2, "green"), (scene.block1, "red")]
        if bool(seed % 2) != swap_labels:
            pairs.reverse()
        self.actors = {k: obj for k, (obj, _) in zip("AB", pairs, strict=True)}
        self.instructions = {
            k: (
                f"Lift the {color} cube by at least 80 mm and keep it raised between both "
                "fingers for the final 0.5 seconds. Leave the other cube untouched."
            )
            for k, (_, color) in zip("AB", pairs, strict=True)
        }
        self.initial = {k: obj.get_pose().p.copy() for k, obj in self.actors.items()}
        self.blocks = {obj.actor: k for k, obj in self.actors.items()}
        self.fingers = [j.child_link.entity for j, _, _ in scene.robot.left_gripper]
        self.max_motion = dict.fromkeys(self.actors, 0.0)
        self.peak = dict.fromkeys(self.actors, 0.0)
        self.sustained = dict.fromkeys(self.actors, 0)
        self.touches = dict.fromkeys(self.actors, 0)
        self.sample(scene.scene.get_contacts())

    def sample(self, contacts):
        self.impulses = {k: [0.0, 0.0] for k in self.actors}
        for contact in contacts:
            a, b = (body.entity for body in contact.bodies)
            if b in self.blocks:
                a, b = b, a
            if a in self.blocks and b in self.fingers:
                self.impulses[self.blocks[a]][self.fingers.index(b)] += sum(
                    float(np.linalg.norm(p.impulse)) for p in contact.points
                )
        for k, obj in self.actors.items():
            delta = obj.get_pose().p - self.initial[k]
            self.max_motion[k] = max(self.max_motion[k], float(np.linalg.norm(delta)))
            self.touches[k] += int(max(self.impulses[k]) > MIN_IMPULSE)
            bilateral = min(self.impulses[k]) > MIN_IMPULSE
            if bilateral:
                self.peak[k] = max(self.peak[k], float(delta[2]))
            lifted = bilateral and delta[2] >= MIN_LIFT
            self.sustained[k] = self.sustained[k] + 1 if lifted else 0

    def state(self, tcp, table_z):
        poses = {}
        distances = {}
        for k, obj in self.actors.items():
            pose = obj.get_pose()
            xyz = pose.p.astype(float)
            xyz[2] -= table_z
            poses[k] = xyz.tolist() + pose.q.tolist()
            distances[k] = float(np.linalg.norm(xyz[:2] - tcp[:2]))
        return {
            "objects": poses,
            "distances": distances,
            "finger_impulse_Ns": self.impulses,
            "lift_ticks": self.sustained.copy(),
        }

    def score(self, target: str) -> dict:
        if target not in self.actors:
            raise ValueError(f"Unknown label {target!r}")
        other = next(k for k in self.actors if k != target)
        lift = float(self.actors[target].get_pose().p[2] - self.initial[target][2])
        return {
            "passed": bool(
                self.sustained[target] >= MIN_TICKS
                and self.max_motion[other] < MAX_DISTURBANCE
                and self.touches[other] == 0
            ),
            "target": target,
            "lift_m": lift,
            "initial_z_m": float(self.initial[target][2]),
            "peak_bilateral_lift_m": self.peak[target],
            "final_bilateral_lift_ticks": self.sustained[target],
            "finger_impulse_Ns": self.impulses[target],
            "other": other,
            "other_max_displacement_m": self.max_motion[other],
            "other_contact_ticks": self.touches[other],
            "thresholds": {
                "min_lift_m": MIN_LIFT,
                "min_consecutive_ticks": MIN_TICKS,
                "min_impulse_each_Ns": MIN_IMPULSE,
                "other_max_displacement_m": MAX_DISTURBANCE,
            },
        }


def _hand_rotation(yaw):
    # Local Y is the opening axis and local Z points down.
    angle = math.radians(yaw)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[-s, c, 0], [c, s, 0], [0, 0, -1]])


class RoboTwin:
    def __init__(self, task, seed, physics_hz, substeps, *, swap_labels=False):
        self.task = task
        self._substeps = substeps
        self._table_z = 0.740 + float(task.table_z_bias)
        self._travel = float(task.arm.get_qlimits()[7, 1])
        self._evidence = _Evidence(task, seed, swap_labels=swap_labels)
        self.instructions = self._evidence.instructions.copy()
        self.info = {
            "backend": "RoboTwin 2.0 / SAPIEN 3.0.0b1 / PhysX CPU",
            "task": "stack_blocks_two / custom interrupted single-block lift",
            "native": True,
            "assistance": (
                "Unmarked head RGB. Calibrated head RGB-D connected components and visible "
                "surface bounds. Model commands absolute pad pose, opening and duration. "
                "Generic interpolation, Pinocchio IK and native Panda joint drives. "
                "Actor poses and contacts for logging and scoring only."
            ),
            "hz": physics_hz // substeps,
            "physics_hz": physics_hz,
            "substeps": substeps,
            "limits": [list(pair) for pair in _LIMITS],
            "seed": seed,
            "layout_seed": task.layout_seed,
            "render_device": task.device_name,
            "upstream_revision": os.environ["ROBOTWIN_REVISION"],
            "camera": "RoboTwin D435 head RGB-D, fixed calibrated extrinsics, CPU raster",
            "table_z_m": self._table_z,
            "tcp": "Panda pad midpoint, 103.4 mm along panda_hand local +Z",
            "pose_format": "table x y z (m), world qw qx qy qz",
            "grip_range_mm": [0, round(2000 * self._travel, 3)],
        }
        self.step = 0
        self._command = None
        self._action = None
        self._frame = None
        self._opening = self._jaw_mm() / (2000 * self._travel)

    def _tcp(self):
        mat = self.task.hand.entity_pose.to_transformation_matrix().astype(float)
        xyz = mat[:3, 3] + _PAD_M * mat[:3, 2]
        xyz[2] -= self._table_z
        yaw = math.degrees(math.atan2(mat[1, 1], mat[0, 1]))
        return xyz, yaw

    def _jaw_mm(self):
        return float(self.task.arm.qpos[7:9].sum()) * 1000

    def _sense(self):
        if self._frame is None:
            head = self.task.get_obs()["observation"]["head_camera"]
            self._rgb = head["rgb"].copy()
            self._intrinsic = head["intrinsic_cv"].astype(float)
            self._extrinsic = head["extrinsic_cv"].astype(float)
            self._depth = self.task.cameras.get_depth()["head_camera"]["depth"]
            self._frame = Image.fromarray(self._rgb)

    def frame(self):
        self._sense()
        return self._frame.copy()

    def image(self):
        return self.frame()

    def observe(self):
        self._sense()
        xyz, yaw = self._tcp()
        q = self.task.arm.qpos.astype(float)
        k, e = self._intrinsic, self._extrinsic
        offset = 1000 * (e[:, 3] + self._table_z * e[:, 2])
        regions = _measure(self._rgb, self._depth, k, e, self._table_z)
        return "\n".join(
            [
                (
                    "Left Panda. World XY in mm, +Z up from tabletop Z=0. "
                    "Downward tool. Closing-axis yaw in degrees from +X toward +Y."
                ),
                (
                    f"Measured pad midpoint XYZ mm {(1000 * xyz).round(2).tolist()}, "
                    f"yaw {yaw:.2f} deg. Tips extend 8.9 mm beyond the pad midpoint."
                ),
                (
                    f"Arm joints deg {np.rad2deg(q[:7]).round(2).tolist()}. "
                    f"Finger joints mm {(1000 * q[7:9]).round(2).tolist()}. "
                    f"Measured opening {self._jaw_mm():.2f} mm, drive {100 * self._opening:.1f}%. "
                    "Opening 0..100% spans 0..80 mm. Contact can limit opening or closure."
                ),
                (
                    "Head RGB-D 320x240. Pixel (u,v) from top left. Right is -X, down on table is +Y. "
                    f"fx,fy,cx,cy px {k[0, 0]:.3f},{k[1, 1]:.3f},{k[0, 2]:.1f},{k[1, 2]:.1f}. "
                    f"Camera XYZ mm = {e[:, :3].round(5).tolist()} times table XYZ + "
                    f"{offset.round(2).tolist()}. Depth along optical Z."
                ),
                (
                    "Current high-chroma RGB regions measured by depth backprojection. "
                    "Visible surfaces only, possibly partial or occluded."
                ),
                *(regions or ["No visible regions."]),
            ]
        )

    def start(self, move: Move):
        move.validate(_LIMITS)
        self._origin, self._yaw = self._tcp()
        self._span = (
            np.array([move.x, move.y, move.z], dtype=float) / 1000 - self._origin
        )
        self._turn = math.remainder(move.yaw - self._yaw, 360.0)
        # Preserve jaw drive pressure across successive moves even under contact.
        self._from_opening = self._opening
        self._reference = self.task.arm.qpos.astype(float)
        self._age = 0
        self._command = move

    def _solve(self, xyz, yaw):
        import sapien
        from scipy.spatial.transform import Rotation

        rot = _hand_rotation(yaw)
        hand = xyz - _PAD_M * rot[:, 2]
        hand[2] += self._table_z
        pose = sapien.Pose(hand, np.roll(Rotation.from_matrix(rot).as_quat(), 1))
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

    def tick(self) -> bool:
        cmd = self._command
        if cmd is None:
            raise RuntimeError("Call start() before tick()")
        # One absolute command, one time law shared by position, yaw and aperture.
        u = (self._age + 1) / cmd.ticks
        fraction = u * u * (3 - 2 * u)
        xyz = self._origin + fraction * self._span
        q = self._solve(xyz, self._yaw + fraction * self._turn)
        opening = self._from_opening + fraction * (cmd.grip / 100 - self._from_opening)
        self._drive(self._reference[:7], q[:7], opening)
        self._reference = q
        self._age += 1
        if self._age == cmd.ticks:
            self._command = None
            return True
        return False

    def _drive(self, previous, target, opening):
        task = self.task
        # Native scale includes travel outside both finger joint stops. Map the
        # requested physical aperture to drive targets inside the actual limits.
        lo, hi = task.robot.left_gripper_scale
        ramp = np.linspace(self._opening, opening, self._substeps + 1)[1:]
        native = (self._travel * ramp - lo) / (hi - lo)
        task._advance(
            previous,
            target,
            {
                "result": native,
                "num_step": self._substeps,
                "per_step": 1.0,
            },
        )
        self._opening = opening
        self._action = {
            "q_start": task.previous.tolist(),
            "q_target": task.target.tolist(),
            "qd_target": task.velocity.tolist(),
            "gripper_ramp": task.grip_samples,
            "gripper_target": float(native[-1]),
        }
        self.step += 1
        self._frame = None
        self._evidence.sample(task.scene.get_contacts())

    def hold(self):
        self._drive(self.task.target, self.task.target, self._opening)

    def state(self):
        xyz, yaw = self._tcp()
        return {
            "step": self.step,
            "physics_steps": self.step * self._substeps,
            "time_s": self.step / self.info["hz"],
            "eef": xyz.tolist(),
            "yaw": yaw,
            "opening_mm": self._jaw_mm(),
            "qpos": self.task.arm.qpos.tolist(),
            "qvel": self.task.arm.qvel.tolist(),
            "action": self._action,
            "terminal": False,
            **self._evidence.state(xyz, self._table_z),
        }

    def score(self, target):
        return self._evidence.score(target)

    def close(self):
        if self.task is not None:
            self.task.close_env()
            self.task = self._evidence = self._frame = None


def create(seed: int, run_dir: Path) -> RoboTwin:
    """Load only the CPU scene. No scripted controller is initialized."""
    home = os.environ.get("ROBOTWIN_HOME")
    icd = Path(home or "") / "lvp/share/vulkan/icd.d/lvp_icd.x86_64.json"
    if (
        not home
        or not icd.is_file()
        or any(
            os.getenv(key) != str(icd)
            for key in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES")
        )
    ):
        raise RuntimeError("Source tools/robotwin_env.sh before creating RoboTwin")
    from ..bench.robotwin.task import PHYSICS_HZ, SUBSTEPS, LiftScene

    task = LiftScene(seed, run_dir)
    try:
        return RoboTwin(task, seed, PHYSICS_HZ, SUBSTEPS)
    except Exception:
        task.close_env()
        raise
