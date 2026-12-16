"""StreamRUA interface for the custom one-block lift."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from .task import APPROACH_TICKS, LIFT, PHYSICS_HZ, SUBSTEPS, LiftScene

MIN_LIFT = 0.08
MIN_TICKS = 5
MAX_DISTURBANCE = 0.005
MIN_IMPULSE = 1e-6
LABELS = ("A", "B")
COMMANDS = ("APPROACH {id}", "GRASP {id}", "LIFT {id}")


def _waypoint(action):
    # RoboTwin action poses use a reference 12 cm behind the TCP.
    p = np.array(action.target_pose)
    return p[:3] + Rotation.from_quat(p[[4, 5, 6, 3]]).apply([0.12, 0, 0])


class BlockLift:
    prompt = (
        "The two colored cubes have letter markers just below them in the camera image. "
        "Lift the requested cube and keep it raised. Use one command per line and the "
        "same uppercase letter for every action."
    )

    def __init__(self, seed: int, run_dir: Path, *, swap_labels=False):
        self.task = task = LiftScene(seed, run_dir)
        pairs = [(task.block2, "green"), (task.block1, "red")]
        if bool(seed % 2) != swap_labels:
            pairs.reverse()
        self.actors = dict(zip(LABELS, (a for a, _ in pairs)))
        self.instructions = {
            k: f"Lift the {color} cube." for k, (_, color) in zip(LABELS, pairs)
        }
        self.info = {
            "backend": "RoboTwin 2.0 / SAPIEN 3.0.0b1 / PhysX CPU",
            "task": "stack_blocks_two / custom interrupted single-block lift",
            "native": True,
            "native_vs_port": (
                "Native RoboTwin stack_blocks_two scene and dense action executor. "
                "Custom single-block lift, CPU IK and score. No standard stacking score."
            ),
            "assistance": (
                "Simulator actor poses and camera calibration for markers, waypoints and grasp. "
                "Scripted left Panda, SAPIEN Pinocchio IK, native joint drives and contact physics."
            ),
            "upstream_revision": os.environ["ROBOTWIN_REVISION"],
            "layout_seed": task.layout_seed,
            "seed": seed,
            "labels": list(LABELS),
            "commands": list(COMMANDS),
            "hz": PHYSICS_HZ // SUBSTEPS,
            "physics_hz": PHYSICS_HZ,
            "substeps": SUBSTEPS,
            "approach_ticks": APPROACH_TICKS,
            "render_device": task.device_name,
            "camera": "RoboTwin D435 head RGB, custom extrinsics, raster, simplified arm visuals",
            "pose_format": "world x y z (m), qw qx qy qz",
            "eef": "left Panda TCP xyz (m)",
        }
        self.waypoints = {
            k: _waypoint(task.grasp_actions(a)[0]) for k, a in self.actors.items()
        }
        self.initial = {k: a.get_pose().p.copy() for k, a in self.actors.items()}
        self.max_motion = dict.fromkeys(LABELS, 0.0)
        self.peak = dict.fromkeys(LABELS, 0.0)
        self.sustained = dict.fromkeys(LABELS, 0)
        self.touches = dict.fromkeys(LABELS, 0)
        self.fingers = [j.child_link.entity for j, _, _ in task.robot.left_gripper]
        self.blocks = {a.actor: k for k, a in self.actors.items()}
        self.step = 0
        self.selected = self.command = None
        self.done = False
        self._frame = None
        self._sample("RESET")

    def frame(self) -> Image.Image:
        if self._frame is None:
            head = self.task.get_obs()["observation"]["head_camera"]
            self._frame = Image.fromarray(head["rgb"])
            self.projection = head["intrinsic_cv"] @ head["extrinsic_cv"]
        return self._frame.copy()

    def image(self) -> Image.Image:
        frame = self.frame()
        draw = ImageDraw.Draw(frame)
        font = ImageFont.load_default(size=19)
        for label, actor in self.actors.items():
            uvz = self.projection @ np.r_[actor.get_pose().p, 1.0]
            x, y = np.rint(uvz[:2] / uvz[2]).astype(int).tolist()
            cy = min(y + 42, frame.height - 16)
            draw.line((x, y + 20, x, cy - 11), fill="white", width=3)
            draw.ellipse(
                (x - 14, cy - 14, x + 14, cy + 14),
                fill="#101827",
                outline="white",
                width=2,
            )
            draw.text(
                (x, cy), label, anchor="mm", font=font, fill="white", stroke_width=1
            )
        return frame

    def start(self, line: str):
        verb, _, key = line.partition(" ")
        if key not in self.actors or verb + " {id}" not in COMMANDS:
            raise ValueError(f"Invalid RoboTwin command {line!r}")
        if verb == "APPROACH":
            if self.command not in (None, "APPROACH"):
                raise ValueError("A grasp has already been committed")
            self.plan = self.task.grasp_actions(self.actors[key])
            self.task.begin_motion(self.plan[0].target_pose, APPROACH_TICKS - 4)
        else:
            expected = "APPROACH" if verb == "GRASP" else "GRASP"
            if self.command != expected or self.selected != key or not self.done:
                raise ValueError(f"Complete {expected} {key} first")
            goal = self.plan[1].target_pose.copy()
            if verb == "LIFT":
                goal[2] += LIFT
            self.task.begin_motion(goal, 14 if verb == "GRASP" else 16)
        self.selected, self.command = key, verb
        self.phase = {"APPROACH": "approach", "GRASP": "descend", "LIFT": "lift"}[verb]
        self.done = False

    def tick(self) -> bool:
        if self.command is None or self.done:
            raise RuntimeError("Call start() for an action or hold() to wait")
        current = self.phase
        if current == "close":
            self.done = self.task.close_tick()
        elif current == "settle":
            self.task.hold_tick()
            self.remaining -= 1
            if not self.remaining:
                if self.command == "GRASP":
                    self.task.begin_close(self.plan[2].target_gripper_pos)
                    self.phase = "close"
                else:
                    self.done = True
        elif self.task.motion_tick():
            self.phase = "settle"
            self.remaining = 6 if self.command == "LIFT" else 4
        self._sample(current)
        return self.done

    def hold(self):
        self.task.hold_tick()
        self._sample("hold")

    def _sample(self, phase):
        task = self.task
        self._frame = None
        if phase != "RESET":
            self.step += 1
        # Both upstream blocks are named "box". Match entities, never names.
        impulses = {k: [0.0, 0.0] for k in LABELS}
        for contact in task.scene.get_contacts():
            a, b = (body.entity for body in contact.bodies)
            if b in self.blocks:
                a, b = b, a
            if a in self.blocks and b in self.fingers:
                impulses[self.blocks[a]][self.fingers.index(b)] += sum(
                    float(np.linalg.norm(p.impulse)) for p in contact.points
                )
        self.impulses = impulses
        for k, actor in self.actors.items():
            delta = actor.get_pose().p - self.initial[k]
            self.max_motion[k] = max(self.max_motion[k], float(np.linalg.norm(delta)))
            self.touches[k] += int(max(impulses[k]) > MIN_IMPULSE)
            bilateral = min(impulses[k]) > MIN_IMPULSE
            if bilateral:
                self.peak[k] = max(self.peak[k], float(delta[2]))
            lifted = bilateral and delta[2] >= MIN_LIFT
            self.sustained[k] = self.sustained[k] + 1 if lifted else 0
        self.action = {
            "phase": phase,
            "command": self.command,
            "id": self.selected,
            "q_start": task.previous.tolist() if self.step else None,
            "q_target": task.target.tolist(),
            "qd_target": task.velocity.tolist(),
            "gripper_target": float(task.robot.get_left_gripper_val()),
            "gripper_ramp": task.grip_samples if self.step else None,
        }

    def state(self) -> dict:
        poses = {k: a.get_pose() for k, a in self.actors.items()}
        tcp = self.task.robot.get_left_tcp_pose()[:3]
        return {
            "step": self.step,
            "physics_steps": self.step * SUBSTEPS,
            "time_s": self.step * SUBSTEPS / PHYSICS_HZ,
            "eef": tcp,
            "objects": {k: p.p.tolist() + p.q.tolist() for k, p in poses.items()},
            "waypoints": {k: p.tolist() for k, p in self.waypoints.items()},
            "distances": {
                k: float(np.linalg.norm(p - tcp)) for k, p in self.waypoints.items()
            },
            "qpos": self.task.arm.qpos.tolist(),
            "qvel": self.task.arm.qvel.tolist(),
            "finger_impulse_Ns": self.impulses,
            "lift_ticks": dict(self.sustained),
            "action": self.action,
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

    def close(self):
        if self.task is not None:
            self.task.close_env()
            self.actors.clear()
            self.blocks.clear()
            self.fingers.clear()
            self._frame = self.task = None
