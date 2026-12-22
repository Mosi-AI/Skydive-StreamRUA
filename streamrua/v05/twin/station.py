"""One RoboTwin physical episode with pose commands and anonymous pad sensors."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import sapien
from envs.utils.create_actor import create_actor, create_sapien_urdf_obj
from envs.utils.rand_create_actor import rand_pose

from ..runtime.physical import HandReading
from .feedback import ARMS, LINKS
from .guard import PairCheck
from .scene import Bench
from .showcase import parse_motion, parts, protocol
from .telemetry import Instrument, asset_digests
from .transfer import DualExecutor


class Table(Bench):
    """Native rigid and URDF model loading, with no native play_once or policy."""

    observer_size = None

    def __init__(self, layout, seed, root):
        self.layout = layout
        super().__init__(seed, root)

    def load_actors(self):
        self.background()
        self.bins = {}
        layout = self.layout
        folder = Path(os.environ["ROBOTWIN_SOURCE"]) / "assets/objects" / layout.folder
        while True:
            pose = rand_pose(
                xlim=layout.xlim,
                ylim=layout.ylim,
                qpos=layout.orientation,
                rotate_rand=bool(layout.yaw_range),
                rotate_lim=[0, 0, layout.yaw_range],
            )
            if abs(pose.p[0]) >= layout.exclude_center:
                break
        if (folder / "mobility.urdf").is_file():
            self.asset = create_sapien_urdf_obj(self, pose, str(folder))
            self.articulation = self.asset.actor
            self.articulation.set_name(folder.parent.name)
            self.solids = {
                link.name: link for link in self.articulation.get_links()
            }
        else:
            self.asset = create_actor(
                self, pose, str(folder), convex=True, model_id=layout.model
            )
            self.asset.actor.set_name(folder.name)
            self.articulation = None
            component = self.asset.actor.find_component_by_type(
                sapien.physx.PhysxRigidDynamicComponent
            )
            self.solids = {"body": component}
        self.pieces = {key: solid.entity for key, solid in self.solids.items()}


class Station(DualExecutor):
    def __init__(self, task, root, seed):
        super().__init__(task, seed, root, revision=2, rgbd="single")
        try:
            # Settling can leave the actual gap short of the commanded gap.
            # A hold always preserves the native drive, including at t=0.
            for arm in self.arms:
                fingers = arm.task.arm.get_active_joints()[7:9]
                target = [float(j.drive_target[0]) for j in fingers]
                if len(target) != 2 or not np.isclose(*target):
                    raise RuntimeError("Expected a symmetric Panda jaw drive")
                arm._opening = float(np.clip(target[0] / arm._travel, 0, 1))
            self._opening = self.arms[0]._opening
            self.guard = PairCheck(self.arms)
            self.instructions = protocol(True) + (
                "\nThe user is on the head camera side (+Y). L has the negative-X "
                "base. R has the positive-X base. Each finger reports anonymous "
                "normal pressure. Contact and carrying are sensor estimates, "
                "not object identities or a guarantee of stability."
            )
            self.monitor = Instrument(task, root)
            self._evidence.original.feedback = self.monitor
            self.first_ns = None
            self.touch = Touch(self.arms)
            self.touch.observe(task.scene.get_contacts())
            task.on_substep = self._after_solver
            self.move = self.continuation = self.cut = None
            self.phase = 0.0
            self.info.update(
                task="RoboTwin / dual Panda",
                layout="native assets",
                sensor_protocol=self.instructions,
                sensor_protocol_revision=11,
                move_syntax="MOVE6 or MOVE, optional GUARD prefix handled by session",
                pose6d=True,
                ik_validation="preflight",
                pacing="substep",
                velocity_profile="monotone Hermite phase, balanced feed-forward on replacement",
                joint_feedback=self.monitor.schema,
                offline_film=True,
                object_assets_sha256=asset_digests(task.layout),
                assistance="Unlabelled depth profiles, encoders and anonymous pad pressure only.",
            )
        except BaseException:
            self.close()
            raise

    def _after_solver(self):
        super()._after_solver()
        self.touch.observe(self.task.scene.get_contacts())

    def parse(self, line):
        return parse_motion(line, dual_arm=True)

    @staticmethod
    def effectors(move):
        return tuple(
            side for side, part in zip(ARMS, parts(move), strict=True)
            if part is not None
        )

    def precondition(self, move, physical):
        for side in self.effectors(move):
            hand = physical.effectors.get(side)
            if hand is None or hand.step != self.step or hand.contact == "unknown":
                return f"Missing current {side} hand measurement"
        return ""

    def read_hands(self):
        return self.touch.read(self.step, self.arms)

    def proprioception(self):
        return super().proprioception() + "\n" + self.contact_readings()

    def contact_readings(self):
        return self.touch.describe()

    def state(self):
        row = super().state()
        row["sim_time"] = row["time_s"]
        row["native_tcp_world_m"] = [
            getattr(self.task.robot, f"get_{s}_tcp_pose")()[:3] for s in ARMS
        ]
        row["native_gripper"] = [
            float(getattr(self.task.robot, f"{s}_gripper_val")) for s in ARMS
        ]
        if not self.step:
            row["arm_controller"] = self.info["arm_controller"]
            row["instrument"] = self.monitor.schema
            row["object_assets_sha256"] = self.info["object_assets_sha256"]
            row["capture_protocol"] = self.info["capture_protocol"]
        return row


class Touch:
    """Sensor path independent of object registry, scoring and command ownership."""

    def __init__(self, arms):
        from collections import deque

        self.channels = {
            arm.task.arm.find_link_by_name(link).entity: (i, j)
            for i, arm in enumerate(arms)
            for j, link in enumerate(LINKS[-2:])
        }
        self.own = {
            link.entity: i
            for i, arm in enumerate(arms)
            for link in arm.task.arm.get_links()
        }
        self.history = deque(maxlen=8)
        self.origin = {}
        self.samples = {}
        self.step = -1

    def observe(self, contacts):
        # A pad senses the same impulse whatever touches it, including a
        # second hand or the table. No identity of the other body is read.
        measured = np.zeros((2, 2))
        for contact in contacts:
            a, b = (component.entity for component in contact.bodies)
            if a in self.own and self.own[a] == self.own.get(b):
                continue  # No tactile evidence from the hand touching itself.
            for pad in (a, b):
                channel = self.channels.get(pad)
                if channel is not None:
                    measured[channel] += sum(
                        float(np.linalg.norm(p.impulse)) for p in contact.points
                    )
        self.history.append(measured * 250)

    def describe(self):
        pads = np.mean(self.history, axis=0)
        return "Pad normal force N (recent mean): " + " ".join(
            f"{side} {forces.round(3).tolist()}"
            for side, forces in zip(ARMS, pads, strict=True)
        )

    def read(self, step, arms):
        if self.step == step:
            return self.samples.copy()
        result = {}
        for index, arm in enumerate(arms):
            side = arm.side
            xyz = tuple(float(x * 1000) for x in arm._tcp()[0])
            gap = max(0.0, arm._jaw_mm())
            drive = float(np.clip(100 * arm._opening, 0, 100))
            prior = self.samples.get(side)
            status = self.phase(side, index, prior, xyz, gap, drive)
            result[side] = HandReading(xyz, gap, drive, status)
        self.step, self.samples = step, result
        return result.copy()

    def phase(self, side, index, prior, xyz, gap, drive):
        recent = np.asarray(self.history)[:, index]
        touched = np.mean(recent > 0.01, axis=0) >= 0.5
        if touched.all() and gap > 0.5:
            start = self.origin.setdefault(side, xyz)
            return "carrying" if xyz[2] - start[2] > 3 else "contact"
        opening = prior and drive > prior.drive + 0.01
        if side in self.origin:
            del self.origin[side]
            return "withdraw" if opening or gap > prior.gap_mm + 0.3 else "lost"
        if touched.any():
            return "touch"
        if opening:
            return "opening"
        if prior and drive < prior.drive - 0.01:
            return "empty" if gap < 0.5 else "closing"
        return "free"
