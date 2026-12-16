"""One model-specified numerical segment at a time on the CPU RoboDojo port."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from scipy import ndimage

from ..bench.robodojo.assets import (
    DATASET,
    LAYOUT,
    MANIFEST,
    REVISION,
    UPSTREAM,
    digest,
)
from ..bench.robodojo.kinematics import OBJECTS, OPEN, ik
from ..bench.robodojo.port import (
    HEIGHT,
    HZ,
    REQUEST,
    SETTLE,
    SUBSTEPS,
    WIDTH,
    GeneralPickup,
)
from ..bench.robodojo.scene import scene_xml
from .base import Move

# Outer bounds of the front workspace. The X5's radial reach also depends on Z.
_LIMITS = ((-200, 700), (-400, 60), (0, 350))


def _scene(seed):
    """Translate two free bodies in a private MJCF copy, before compilation and settling."""
    xml, tags = scene_xml()
    if seed == 2:
        root = ET.fromstring(xml)
        for name, dx, dy in (("shampoo", 30, 15), ("car", -30, 10)):
            body = root.find(f"./worldbody/body[@name='{name}']")
            if body is None or body.find("freejoint") is None:
                raise ValueError("Unexpected layout for the custom pickup variant")
            x, y, z = body.attrib["pos"].split()
            body.set("pos", f"{float(x) + dx / 1000} {float(y) + dy / 1000} {z}")
        xml = ET.tostring(root, encoding="unicode")
    return mj.MjModel.from_xml_string(xml), tags


def _segment(move: Move, origin, tcp, joints, drives, ranges):
    """Compute one Cartesian interpolation from robot feedback only."""
    move.validate(_LIMITS)
    goal = origin + np.array([move.x, move.y, move.z]) / 1000
    t = np.arange(1, move.ticks + 1, dtype=float) / move.ticks
    t = t * t * (3 - 2 * t)
    xyz = tcp + t[:, None] * (goal - tcp)
    targets = np.empty((move.ticks, 8))
    targets[:, :6] = [ik(point, 0.0) for point in xyz]

    # For this downward IK branch q6 = q1 + pi - closing yaw. Unwrap the
    # endpoint by whole turns only, so the interpolated wrist cannot jump.
    first = joints[0] + math.pi - joints[5]
    last = targets[-1, 5]
    last -= math.remainder(last - math.radians(move.yaw), math.tau)
    targets[:, 5] -= first + t * (last - first)

    # Keep the commanded aperture continuous even when contact has blocked
    # the physical fingers. Both slide actuators have 44 mm of travel.
    opening = OPEN * (move.grip / 100)
    targets[:, 6:] = drives + t[:, None] * (opening - drives)
    targets[-1, 6:] = opening
    if (
        not np.isfinite(targets).all()
        or np.any(targets < ranges[:, 0])
        or np.any(targets > ranges[:, 1])
    ):
        raise ValueError("Move exceeds X5 joint limits")
    return targets


def _rays(height, width, focal, rotation):
    """World-space rays for optical-axis depth at the centers of RGB pixels."""
    v, u = np.indices((height, width), dtype=float)
    x = (u - (width - 1) / 2) / focal
    y = ((height - 1) / 2 - v) / focal
    return np.stack((x, y, -np.ones_like(x)), axis=-1) @ rotation.T


def _regions(cloud, table_xy, half_size):
    """Measure every sufficiently large connected patch in the visible depth map."""
    inside = (np.abs(cloud[:, :, :2] - table_xy) <= half_size).all(axis=2)
    labels, _ = ndimage.label(inside & (cloud[:, :, 2] >= 3), np.ones((3, 3)))
    rows = []
    for index, (v, u) in enumerate(ndimage.find_objects(labels), 1):
        mask = labels[v, u] == index
        if mask.sum() < 64:
            continue
        points = cloud[v, u][mask]
        xy = points[:, :2]
        # Principal spans describe only the visible footprint. No fitted
        # centers, target identities or closing directions are supplied.
        axes = np.linalg.eigh(np.cov(xy.T))[1]
        width, length = np.ptp(xy @ axes, axis=0)
        dx, dy = length * axes[:, 1]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        rows.append(
            (
                u.start,
                (
                    f"uv=({u.start},{v.start})-({u.stop - 1},{v.stop - 1}) "
                    f"X={xmin:.0f}..{xmax:.0f} Y={ymin:.0f}..{ymax:.0f} "
                    f"topZ={points[:, 2].max():.0f} span={length:.0f}x{width:.0f} "
                    f"longXY=({dx:.0f},{dy:.0f})"
                ),
            )
        )
    return "\n".join(row for _, row in sorted(rows))


class DojoPort(GeneralPickup):
    """Reuse the port's TCP, camera, physics substeps, contact accounting and score."""

    prompt = ""

    def __init__(self, seed: int, run_dir: Path):
        # The legacy constructor installs a command recipe. Build only the
        # plant and evidence buffers here. Task keys never enter the servo.
        self.run_dir = Path(run_dir)
        self.labels = dict(zip("AB", reversed(OBJECTS) if seed % 2 else OBJECTS))
        self.instructions = {key: REQUEST[tag] for key, tag in self.labels.items()}
        self.info = {
            "backend": "MuJoCo CPU / OSMesa (RoboDojo task port)",
            "task": "RoboDojo General Pickup / arx_x5",
            "hz": HZ,
            "native": False,
            "port": True,
            "benchmark_score": False,
            "disclosure": "Custom goal switch on a MuJoCo port of RoboDojo General Pickup. "
            "No Isaac Sim, PhysX, official evaluator or leaderboard score.",
            "assistance": (
                "Unmarked overview RGB, calibrated simulated depth components and X5 proprioception. "
                "One numeric move controls the right arm by Cartesian interpolation, downward IK and "
                "position servos. The left arm stays parked. Object poses, identities and contacts "
                "are used only for task selection, logging and scoring."
            ),
            "upstream": {
                "code": UPSTREAM,
                "dataset": DATASET,
                "revision": REVISION,
                "layout": LAYOUT,
                "config": "arx_x5",
                "layout_set": 0,
                "layout_id": 3,
                "manifest_sha256": digest(MANIFEST),
            },
            "seed": int(seed),
            "seed_effect": "Odd seeds exchange the two user tasks on a fixed physical layout.",
            "mujoco": mj.__version__,
            "substeps": SUBSTEPS,
            "settle_substeps": SETTLE,
            "quaternion": "wxyz",
            "camera": "overview",
            "image_size": [WIDTH, HEIGHT],
            "reset_count": 1,
            "limits": [list(bounds) for bounds in _LIMITS],
        }
        if seed == 2:
            self.info["layout_variant"] = "custom_xy"
            self.info["seed_effect"] = (
                "Two initial XY positions change before settling. Same tasks as seed 0."
            )
            self.info["disclosure"] += " Custom layout derived from set 0, layout 3."

        self.model, self.tags = _scene(seed)
        self.data = mj.MjData(self.model)
        self.renderer = self._frame = None
        self._closed = False
        self.step = 0
        # Preserve the existing reset and gravity settling bit for bit.
        for offset, side, home in (
            (0, "left", [-0.375, -0.305, 0.976]),
            (8, "right", [0.205, -0.316, 0.975]),
        ):
            q = np.r_[ik(np.asarray(home), 2.4, side), OPEN, OPEN]
            self.data.qpos[offset : offset + 8] = q
            self.data.ctrl[offset : offset + 8] = q
        mj.mj_step(self.model, self.data, nstep=SETTLE)
        mj.mj_forward(self.model, self.data)
        self.epoch = self.data.time
        self.initial = {tag: self.data.body(tag).xpos.copy() for tag in self.tags}
        self.peaks = dict.fromkeys(self.tags, 0.0)
        self.held = dict.fromkeys(OBJECTS, 0)
        self.touched = dict.fromkeys(self.tags, False)
        self._geom_names = {self.model.geom(tag).id: tag for tag in self.tags}
        self._pads = {self.model.geom(f"right_link{i}_pad").id: i for i in (7, 8)}
        self.contacts = {tag: [] for tag in self.tags}

        self._origin = np.array([0.0, 0.0, self.data.geom("support").xpos[2]])
        self._table_xy = self.data.geom("table").xpos[:2] * 1000
        self._half_size = self.model.geom("table").size[:2] * 1000
        camera = self.data.camera("overview")
        self._eye = (camera.xpos - self._origin) * 1000
        self._rotation = camera.xmat.reshape(3, 3).copy()
        self._focal = HEIGHT / (
            2 * math.tan(math.radians(self.model.cam_fovy[camera.id]) / 2)
        )
        self._rays = _rays(HEIGHT, WIDTH, self._focal, self._rotation)
        self._targets = None
        self._index = 0

    def start(self, move: Move):
        if self._closed:
            raise RuntimeError("Episode is closed")
        # Validate the entire single segment before replacing any active one.
        self._targets = _segment(
            move,
            self._origin,
            self._tcp()[:3],
            self.data.qpos[8:14],
            self.data.ctrl[14:16],
            self.model.actuator_ctrlrange[8:16],
        )
        self._index = 0

    def tick(self) -> bool:
        if self._targets is None:
            raise RuntimeError("No active numeric move")
        # The port interpolates each joint target over 20 physics substeps
        # and records contacts and vertical displacement for scoring.
        self._advance("MOVE", self._targets[self._index])
        self._index += 1
        if self._index == len(self._targets):
            self._targets = None
            return True
        return False

    def image(self) -> Image.Image:
        return self.frame()

    def _cloud(self):
        self.frame()  # Same renderer and camera as the unmarked RGB exposure.
        self.renderer.enable_depth_rendering()
        try:
            self.renderer.update_scene(self.data, camera="overview")
            depth = self.renderer.render()
        finally:
            self.renderer.disable_depth_rendering()
        return self._eye + self._rays * (depth[:, :, None] * 1000)

    def observe(self) -> str:
        tcp = self._tcp()
        xyz = 1000 * (tcp[:3] - self._origin)
        yaw = math.remainder(math.degrees(tcp[3]), 360)
        fingers = self.data.qpos[14:16] * 1000
        joints = np.degrees(self.data.qpos[8:14])
        return (
            "Table frame mm, Z=0 on table, +Z up. +X mostly left and +Y mostly down in this image. "
            "Right X5 points down, closing yaw from +X toward +Y. Left arm parked.\n"
            f"Tick {self.step}: TCP xyz mm={xyz.round(1).tolist()}, yaw={yaw:.1f} deg, "
            f"arm joints deg={joints.round(1).tolist()}, finger slides mm={fingers.round(1).tolist()}, "
            f"measured opening={fingers.sum():.1f} mm (full {2000 * OPEN:.0f} mm), "
            f"drive={self.data.ctrl[14:16].mean() / OPEN * 100:.1f}%. "
            "Pads extend about 12 mm below TCP. Contact can block closing. "
            "Reach depends on height: for horizontal radius R from base (300,-450) mm, "
            "hypot(R-20,Z+141.2) must be below 515 mm.\n"
            f"Overview {WIDTH}x{HEIGHT}, pixels (u right,v down) from upper left. "
            f"Focal={self._focal:.2f} px, principal=({(WIDTH - 1) / 2},{(HEIGHT - 1) / 2}), "
            f"eye mm={self._eye.round(1).tolist()}, "
            f"camera [right,up,back] axes in world={self._rotation.T.round(4).tolist()}.\n"
            "Current calibrated depth, connected surfaces >=3 mm above table. "
            "uv pixel bounds, visible world X/Y ranges, highest surface Z, principal length x width "
            "and long-axis displacement vector XY in mm. Occlusion can hide or merge patches. "
            "Robot parts may appear.\n"
            + _regions(self._cloud(), self._table_xy, self._half_size)
        )

    def state(self) -> dict:
        """Logging only. Distances use object body origins without grasp offsets."""
        tcp = self._tcp()
        eef = tcp[:3] - self._origin
        objects = {}
        distances = {}
        for key, tag in self.labels.items():
            body = self.data.body(tag)
            pos = body.xpos - self._origin
            objects[key] = {
                "name": tag,
                "pos": pos.tolist(),
                "quat": body.xquat.tolist(),
                "dz": self._height(tag),
                "pads": sorted(set(self.contacts[tag])),
            }
            distances[key] = math.dist(eef[:2], pos[:2])
        return {
            "step": self.step,
            "sim_time": self.data.time - self.epoch,
            "eef": eef.tolist(),
            "yaw": math.remainder(math.degrees(tcp[3]), 360),
            "width": float(self.data.qpos[14:16].sum()),
            "grip_drive_pct": float(self.data.ctrl[14:16].mean() / OPEN * 100),
            "joints": self.data.qpos[:16].tolist(),
            "action": self.data.ctrl.tolist(),
            "objects": objects,
            "distances": distances,
            "terminal": False,
        }


def create(seed: int, run_dir: Path) -> DojoPort:
    return DojoPort(seed, run_dir)
