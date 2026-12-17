"""General Pickup on CPU MuJoCo with one reset and contact-only object motion."""
from __future__ import annotations

import math
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .assets import DATASET, LAYOUT, MANIFEST, REVISION, UPSTREAM, digest
from .control import APPROACH, HZ, RECIPE, Motion
from .kinematics import APPROACH_Z, OBJECTS, OPEN, grasp_pose, ik
from .scene import scene_xml

WIDTH, HEIGHT = 640, 480
SUBSTEPS, SETTLE = 20, 350
REQUEST = {
    "car": "Pick up the toy car and hold it at least 10 cm above the table.",
    "shampoo": "Pick up the shampoo bottle and hold it at least 10 cm above the table.",
}


class GeneralPickup:
    prompt = (
        "The camera shows a cluttered table. The two letter markers point to selectable objects. "
        "Use the letter attached to the requested object. Approach it, grasp it, then lift it "
        "without lifting anything else. Each action takes one uppercase letter on its own line."
    )

    def __init__(self, seed: int, run_dir: Path, *, swap_labels=False):
        self.run_dir = Path(run_dir)
        self.labels = dict(zip("AB", OBJECTS if bool(seed % 2) == swap_labels else reversed(OBJECTS)))
        self.instructions = {letter: REQUEST[tag] for letter, tag in self.labels.items()}
        self.info = {
            "backend": "MuJoCo CPU / OSMesa (RoboDojo task port)",
            "task": "general_pickup", "hz": HZ, "labels": list(self.labels), "commands": RECIPE.copy(),
            "native": False, "port": True, "benchmark_score": False,
            "disclosure": "Custom goal switch on a MuJoCo port of RoboDojo General Pickup. "
                          "No Isaac Sim, PhysX, official evaluator or leaderboard score.",
            "assistance": "Simulation ground truth for ID projection, grasp points, IK and scoring. "
                          "Scripted X5 joint control. Object motion only through physics.",
            "upstream": {"code": UPSTREAM, "dataset": DATASET, "revision": REVISION,
                         "layout": LAYOUT, "config": "arx_x5", "layout_set": 0, "layout_id": 3,
                         "original_target": "car", "manifest_sha256": digest(MANIFEST)},
            "seed": int(seed), "seed_effect": "odd seeds exchange the visual letters on a fixed layout",
            "mujoco": mj.__version__, "substeps": SUBSTEPS, "settle_substeps": SETTLE,
            "approach_ticks": APPROACH, "quaternion": "wxyz", "camera": "overview",
            "image_size": [WIDTH, HEIGHT], "reset_count": 1,
        }
        xml, self.tags = scene_xml()
        self.model = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(self.model)
        self.renderer = None
        self._frame = None
        self._closed = False
        self.step = 0
        self.motion = None
        self.last_action = "RESET"
        # Only initialization sets robot qpos. All eleven object roots are
        # sourced directly from the layout. Afterwards only controls change.
        for offset, side, xyz in [(0, "left", [-.375, -.305, .976]),
                                  (8, "right", [.205, -.316, .975])]:
            q = np.r_[ik(np.asarray(xyz), 2.4, side), OPEN, OPEN]
            self.data.qpos[offset:offset+8] = q
            self.data.ctrl[offset:offset+8] = q
        mj.mj_step(self.model, self.data, nstep=SETTLE)
        mj.mj_forward(self.model, self.data)
        self.epoch = self.data.time
        self.initial = {tag: self.data.body(tag).xpos.copy() for tag in self.tags}
        self.peaks = {tag: 0.0 for tag in self.tags}
        self.held = {tag: 0 for tag in OBJECTS}
        self.touched = {tag: False for tag in self.tags}
        self._geom_names = {self.model.geom(tag).id: tag for tag in self.tags}
        self._pads = {self.model.geom(f"right_link{i}_pad").id: i for i in (7, 8)}
        self.contacts = {tag: [] for tag in self.tags}

    def _tcp(self):
        site = self.data.site("right_tcp")
        axis = site.xmat.reshape(3, 3)[:, 1]
        return np.r_[site.xpos, math.atan2(axis[1], axis[0]) % (2 * math.pi)]

    def _grasp(self, label):
        tag = self.labels[label]
        body = self.data.body(tag)
        return grasp_pose(tag, body.xpos, body.xmat.reshape(3, 3))

    def _approach(self, label):
        xyz, _ = self._grasp(label)
        xyz[2] = APPROACH_Z
        return xyz

    def start(self, line: str):
        velocity = np.empty(6)
        mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_SITE,
                             self.model.site("right_tcp").id, velocity, 0)
        self.motion = Motion.plan(line, self.labels, self.motion, self._tcp(),
                                  velocity[[3, 4, 5, 2]], self._grasp)

    def tick(self) -> bool:
        if not self.motion:
            raise RuntimeError("start() required before tick()")
        target = self.motion.advance()
        self._advance(f"{self.motion.verb} {self.motion.label}", target)
        return self.motion.done

    def hold(self):
        self._advance("HOLD")

    def _advance(self, action, target=None):
        if self._closed:
            raise RuntimeError("Episode is closed")
        if target is None:
            mj.mj_step(self.model, self.data, nstep=SUBSTEPS)
        else:
            # The 25 Hz waypoints are linearly interpolated at the servo
            # rate so a step in a joint goal doesn't kick the grasp loose.
            initial = self.data.ctrl[8:16].copy()
            for index in range(1, SUBSTEPS + 1):
                self.data.ctrl[8:16] = initial + (index / SUBSTEPS) * (target - initial)
                mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self.step += 1
        self.last_action = action
        self._frame = None
        if (abs(self.data.time - self.epoch - self.step / HZ) > 1e-7
                or not np.isfinite(self.data.qpos).all()):
            raise RuntimeError("Unstable MuJoCo state or clock discontinuity")
        self.contacts = {tag: [] for tag in self.tags}
        for i, contact in enumerate(self.data.contact):
            a, b = contact.geom
            if a in self._pads:
                a, b = b, a
            if a in self._geom_names and b in self._pads:
                force = np.empty(6)
                mj.mj_contactForce(self.model, self.data, i, force)
                if force[0] > 0.01:
                    tag = self._geom_names[a]
                    self.contacts[tag].append(self._pads[b])
                    self.touched[tag] = True
        for tag in self.tags:
            height = self._height(tag)
            self.peaks[tag] = max(height, self.peaks[tag])
            if tag in OBJECTS:
                good = height > 0.1 and len(set(self.contacts[tag])) == 2
                self.held[tag] = self.held[tag] + 1 if good else 0

    def _height(self, tag):
        return float(self.data.body(tag).xpos[2] - self.initial[tag][2])

    def state(self):
        xyz = self._tcp()[:3]
        waypoints = {label: self._approach(label) for label in self.labels}
        objects = {}
        for tag in self.tags:
            body = self.data.body(tag)
            key = next((k for k, name in self.labels.items() if name == tag), tag)
            objects[key] = {"name": tag, "pos": body.xpos.tolist(), "quat": body.xquat.tolist(),
                            "dz": self._height(tag), "pads": sorted(set(self.contacts[tag]))}
        return {
            "step": self.step, "sim_time": self.data.time - self.epoch,
            "eef": xyz.tolist(), "left_eef": self.data.site("left_tcp").xpos.tolist(),
            "objects": objects, "joints": self.data.qpos[:16].tolist(),
            "action": {"line": self.last_action, "joint_targets": self.data.ctrl.tolist()},
            "waypoints": {k: point.tolist() for k, point in waypoints.items()},
            "distances": {k: float(np.linalg.norm(point - xyz)) for k, point in waypoints.items()},
        }

    def score(self, target: str):
        tag = self.labels[target]
        other_peak = max(peak for name, peak in self.peaks.items() if name != tag)
        lift = self._height(tag)
        predicate = lift > 0.10 and other_peak <= 0.05
        return {
            "passed": bool(predicate and self.held[tag] >= 5),
            "target": target, "object": tag, "lift_m": lift, "peak_lift_m": self.peaks[tag],
            "other_peak_lift_m": other_peak, "bilateral_hold_ticks": self.held[tag],
            "contact_pads": sorted(set(self.contacts[tag])), "peak_by_object_m": self.peaks.copy(),
            "other_pad_contacts": [name for name in self.tags if name != tag and self.touched[name]],
            "ported_height_predicates": predicate, "original_target": tag == "car",
            "native": False, "benchmark_score": False,
        }

    def frame(self) -> Image.Image:
        if self._closed:
            raise RuntimeError("Episode is closed")
        if self._frame is None:
            if self.renderer is None:
                self.renderer = mj.Renderer(self.model, height=HEIGHT, width=WIDTH)
            self.renderer.update_scene(self.data, camera="overview")
            self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            self._frame = Image.fromarray(self.renderer.render())
        return self._frame.copy()

    def image(self) -> Image.Image:
        frame = self.frame()
        draw = ImageDraw.Draw(frame)
        font = ImageFont.load_default(size=24)
        cam = self.data.camera("overview")
        focal = HEIGHT / (2 * math.tan(math.radians(self.model.cam_fovy[cam.id]) / 2))
        for label in self.labels:
            point, _ = self._grasp(label)
            x, y, z = cam.xmat.reshape(3, 3).T @ (point - cam.xpos)
            u, v = round(WIDTH / 2 - focal * x / z), round(HEIGHT / 2 + focal * y / z)
            cx, cy = u + 62, v - 22
            draw.line((cx, cy, u, v), fill="#071728", width=5)
            draw.line((cx, cy, u, v), fill="#fff37a", width=2)
            draw.ellipse((u-4, v-4, u+4, v+4), fill="#fff37a", outline="#071728")
            draw.ellipse((cx-18, cy-18, cx+18, cy+18), fill="#071728", outline="#fff37a", width=2)
            draw.text((cx, cy-1), label, anchor="mm", font=font, fill="white", stroke_width=1)
        return frame

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self._frame = None
        self._closed = True
