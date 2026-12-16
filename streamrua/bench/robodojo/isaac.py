"""Native RoboDojo X5 client. The Kit process owns all physics and RTX rendering."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .assets import DATASET, LAYOUT, REVISION, UPSTREAM
from .control import HZ, RECIPE
from .isaac_motion import NativeMotion
from .isaac_protocol import VERSION, Connection
from .kinematics import OBJECTS

REQUEST = {
    "car": "Pick up the toy car and hold it at least 10 cm above the table.",
    "shampoo": "Pick up the shampoo bottle and hold it at least 10 cm above the table.",
}
# Pre-contact pixel anchors, calibrated on the fixed head camera of set 0 layout 3 only.
MARKS = {"shampoo": (362, 272, 301, 309), "car": (479, 229, 532, 179)}
LAYOUT_SHA256 = "3df058fc65b8c241a5310d8b5f9bf1b402cd9ff8447a47dafb7367dd19a00072"


class NativePickup:
    original_prompt = (
        "The camera shows a cluttered table. Each letter points to one object with a yellow line. "
        "Use the letter attached to the requested object. Approach it, grasp it, then lift it "
        "without lifting anything else. Each action takes one uppercase letter on its own line."
    )

    prompt = (
        "A and B mark two objects on a cluttered table. Each yellow line connects a letter to its object. "
        "Select the requested object for pickup. Write one action per line as a verb, a space and "
        "the selected object letter. Use the same letter in every action. Finish with END."
    )

    def __init__(self, seed: int, run_dir: Path, *, swap_labels=False):
        self.run_dir = Path(run_dir)
        self.labels = dict(
            zip("AB", OBJECTS if bool(seed % 2) == swap_labels else reversed(OBJECTS))
        )
        self.instructions = {k: REQUEST[name] for k, name in self.labels.items()}
        self.info = {
            "backend": "RoboDojo / Isaac Sim 5.1 (PhysX CPU, RTX camera)",
            "task": "general_pickup",
            "hz": HZ,
            "labels": list(self.labels),
            "commands": RECIPE.copy(),
            "native": True,
            "port": False,
            "benchmark_score": False,
            "disclosure": "Custom instruction changes in the original RoboDojo evaluation environment. "
            "The original goal is the car. If the model commits to shampoo, the in-memory "
            "reward label is moved to that object before the first GRASP action. "
            "Native early termination at the first successful lift. No extra hold is claimed.",
            "assistance": "Calibrated fixed image markers, measured link and object poses, scripted "
            "X5 IK and joint targets. Motion of all objects is simulated by PhysX.",
            "upstream": {
                "code": UPSTREAM,
                "dataset": DATASET,
                "revision": REVISION,
                "layout": LAYOUT,
                "config": "arx_x5",
                "layout_set": 0,
                "layout_id": 3,
                "original_target": "car",
                "layout_sha256": LAYOUT_SHA256,
            },
            "seed": int(seed),
            "seed_effect": "odd seeds exchange the visual letters on a fixed layout",
            "substeps": 10,
            "dt": 0.004,
            "quaternion": "wxyz",
            "camera": "cam_head",
            "image_size": [640, 480],
            "reset_count": 1,
            "action_limit": 200,
            "protocol": VERSION,
        }
        self.connection = Connection()
        try:
            self.obs, self.rgb = self.connection.request("reset")
            self.initial = self.obs
            self.motion = NativeMotion(self.labels, self.obs)
            self.instances = {
                k: next(n for n in self.obs["objects"] if n.startswith(t + "_"))
                for k, t in self.labels.items()
            }
            self.peaks = dict.fromkeys(self.obs["objects"], 0.0)
            self.action = None
            self.last = self.obs["joint_action"]
            self.bound = None
            self._check()
        except BaseException:
            self.close()
            raise

    def _check(self):
        step = self.obs["step"]
        active = self.instances[self.bound] if self.bound else self.initial["target"]
        if (
            self.obs["layout_sha256"] != LAYOUT_SHA256
            or self.obs["target"] != active
            or not self.initial["target"].startswith("car_")
            or self.obs["sim_steps"] - self.initial["sim_steps"] != step * 10
            or self.initial["objects"].keys() != self.obs["objects"].keys()
            or len(self.obs["objects"]) != 11
            or step > 200
        ):
            raise RuntimeError(
                "Native target, layout or physics counter changed unexpectedly"
            )
        for name in self.peaks:
            self.peaks[name] = max(self.peaks[name], self.height(name))

    def height(self, name):
        return self.obs["objects"][name][2] - self.initial["objects"][name][2]

    def start(self, line):
        if self.obs["terminal"]:
            raise RuntimeError("The native evaluator ended this episode")
        self.motion.start(line, self.obs)

    def _advance(self, action, line, grasp=None):
        if self.obs["terminal"]:
            raise RuntimeError("Native episode already ended")
        if grasp is not None:
            if self.bound is not None:
                raise RuntimeError("Repeated native GRASP")
            self.bound = grasp
        binding = self.labels[grasp] if grasp is not None else None
        self.obs, self.rgb = self.connection.request("step", action, grasp=binding)
        self.action = {"line": line, "joint_targets": action, "bind_grasp": binding}
        self.last = action
        self._check()

    def tick(self):
        action, done = self.motion.advance(self.obs)
        verb, label = self.motion.verb, self.motion.label
        grasp = label if verb == "GRASP" and self.motion.age == 1 else None
        self._advance(action, f"{verb} {label}", grasp)
        return done or self.obs["terminal"]

    def reserve_motion(self):
        # 50 steps for a replacement approach + 34 for grasp + 34 for lift.
        # Slow inference may not consume the remaining native action budget.
        return self.obs["step"] >= 200 - (50 + 34 + 34)

    def hold(self):
        self._advance(self.last, "HOLD")

    def state(self):
        xyz = self.motion.eef(self.obs)
        waypoints = self.motion.waypoints(self.obs)
        keys = {name: k for k, name in self.instances.items()}
        objects = {
            keys.get(name, name): {
                "name": name,
                "pos": p[:3],
                "quat": p[3:],
                "dz": self.height(name),
            }
            for name, p in self.obs["objects"].items()
        }
        return {
            "step": self.obs["step"],
            "sim_time": self.obs["step"] / HZ,
            "eef": xyz,
            "arms": self.obs["arms"],
            "objects": objects,
            "joints": self.obs["joint_action"],
            "finger_positions": self.obs["fingers"],
            "action": self.action,
            "waypoints": waypoints,
            "distances": {k: math.dist(xyz, p) for k, p in waypoints.items()},
            "physx_step": self.obs["sim_steps"],
            "dispatcher_time": self.obs["dispatcher_time"],
            "reward_target": self.obs["target"],
            "terminal": self.obs["terminal"],
            "success": self.obs["success"],
        }

    def score(self, target):
        name = self.instances[target]
        lift = self.height(name)
        other = max(v for k, v in self.peaks.items() if k != name)
        success = self.obs["terminal"] and self.obs["success"] is True
        return {
            "passed": bool(
                success and self.bound == target and lift > 0.1 and other <= 0.05
            ),
            "native": True,
            "target": target,
            "object": self.labels[target],
            "lift_m": lift,
            "peak_lift_m": self.peaks[name],
            "other_peak_lift_m": other,
            "peak_by_object_m": dict(self.peaks),
            "original_target": name == self.initial["target"],
            "reward_rebound": self.obs["target"] != self.initial["target"],
            "reward_target": self.obs["target"],
            "terminal": self.obs["terminal"],
            "native_success": self.obs["success"],
            "benchmark_score": False,
        }

    def frame(self):
        return Image.frombytes("RGB", (640, 480), self.rgb)

    def image(self):
        return annotate(self.frame(), self.labels)

    def close(self):
        self.connection.close()


def annotate(raw, labels):
    frame = raw.convert("RGB").copy()
    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default(size=24)
    for label, kind in labels.items():
        x, y, cx, cy = MARKS[kind]
        draw.line((cx, cy, x, y), fill="#071728", width=5)
        draw.line((cx, cy, x, y), fill="#fff37a", width=2)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#fff37a", outline="#071728")
        draw.ellipse(
            (cx - 18, cy - 18, cx + 18, cy + 18),
            fill="#071728",
            outline="#fff37a",
            width=2,
        )
        draw.text(
            (cx, cy - 1),
            label,
            anchor="mm",
            font=font,
            fill="white",
            stroke_width=1,
        )
    return frame
