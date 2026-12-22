"""Two independent Panda drives sharing one RoboTwin simulation clock."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..stimulus import Proprioception
from .control import Interval, substeps, validate_segment
from .dual_program import SYNTAX, DualMove, DualProgram, DualSpeaker
from .environment import Destination, project
from .scene import PHYSICS_HZ, SUBSTEPS, SortingTable

PROTOCOL = (
    "Two independent Panda arms share one world frame. You choose the arm for "
    "each MOVE. L and R identify robot arms, not screen regions. Viewer left "
    "is positive X, viewer right is negative X and positive Y points toward "
    "the camera. The two base positions are given with the encoders. "
    "A single-arm line holds the other arm's previous setpoints, including its "
    "jaw pressure. LR moves both simultaneously with the same duration. "
    "Avoid collisions yourself. The driver does not plan or correct paths. "
    "Each MOVE interpolates position, yaw and aperture with smooth endpoints. "
    "Finger tips extend 8.9 mm below the pad midpoint. Grip 0..100 commands "
    "0..80 mm. Contact can stop a jaw before the drive position. "
    "A rejected line does not start. Decide how to recover."
)


class DualTable(SortingTable):
    """Center the bench in the common workspace, before the single reset."""

    head_x = 0.0
    bin_x = (0.215, -0.215)
    bin_y = -0.088
    block_xy = ((-0.054, -0.023), (0.069, 0.021))
    can_xy = (-0.157, 0.075)
    eye_x = -0.098
    aim_x = 0.0


class Arm(Destination):
    """Apply the existing numeric interpolation and IK on a private scratch copy."""

    def __init__(self, robot, side, table_z):
        entity = getattr(robot, side + "_entity")
        self.task = SimpleNamespace(
            arm=entity,
            hand=entity.find_link_by_name("panda_hand"),
            pin=entity.create_pinocchio_model(),
            limits=entity.get_qlimits()[:7],
        )
        self._revision = 2
        self._table_z = table_z
        self._travel = float(entity.get_qlimits()[7, 1])
        self._opening = self._jaw_mm() / (2000 * self._travel)
        self._scale = getattr(robot, side + "_gripper_scale")
        self.target = np.array(getattr(robot, f"get_{side}_arm_jointState")()[:7])
        self.side = side

    def readings(self):
        base = self.task.arm.pose.p.astype(float)
        base[2] -= self._table_z
        return (
            f"{self.side[0].upper()} base XYZ mm {(1000 * base).round(2).tolist()}. "
            + self.proprioception()
        )

    def validate_segment(self, command, ticks, step):
        if command is None:
            return [self.held()] * ticks
        return validate_segment(self, command, step)

    def held(self):
        return Interval(self.target, self.target, self._opening, True)

    def drives(self, tick):
        rate = PHYSICS_HZ / SUBSTEPS
        velocity = (tick.target - tick.start) * rate
        lo, hi = self._scale
        ramp = np.linspace(self._opening, tick.opening, SUBSTEPS + 1)[1:]
        grip = (self._travel * ramp - lo) / (hi - lo)
        joints = np.linspace(tick.start, tick.target, SUBSTEPS + 1)[1:]
        action = {
            "hold": tick.hold,
            "q_start": tick.start.tolist(),
            "q_target": tick.target.tolist(),
            "qd_target": velocity.tolist(),
            "gripper_ramp": grip.tolist(),
            "gripper_target": float(grip[-1]),
        }
        return action, joints, velocity, grip


class DualContacts:
    """Record right fingers and arm-arm impacts alongside the original evidence."""

    def __init__(self, task, original):
        self.original = original
        robot = task.robot
        self.fingers = [j.child_link.entity for j, _, _ in robot.right_gripper]
        self.left = {link.entity for link in robot.left_entity.get_links()}
        self.right = {link.entity for link in robot.right_entity.get_links()}
        self.samples = []
        self.pending = []
        self.last = self.read(task.scene.get_contacts())

    def read(self, contacts):
        right = {k: [0.0, 0.0] for k in self.original.pieces}
        inter_arm = 0.0
        for contact in contacts:
            a, b = (body.entity for body in contact.bodies)
            if b in self.original.objects:
                a, b = b, a
            if a in self.original.objects and b in self.fingers:
                row = right[self.original.objects[a]]
                row[self.fingers.index(b)] += sum(
                    float(np.linalg.norm(p.impulse)) for p in contact.points
                )
            elif (a in self.left and b in self.right) or (
                b in self.left and a in self.right
            ):
                inter_arm += sum(
                    float(np.linalg.norm(p.impulse)) for p in contact.points
                )
        return right, inter_arm

    def substep(self):
        self.original.substep()
        self.last = self.read(self.original.scene.get_contacts())
        self.pending.append(self.last)

    def sample(self, contacts):
        self.original.sample(contacts)
        if len(self.pending) != SUBSTEPS:
            raise RuntimeError("Missing dual-arm contact record")
        self.samples, self.pending = self.pending, []

    def state(self, tcp, table_z):
        row = self.original.state(tcp, table_z)
        row.update(
            right_finger_impulse_Ns=self.last[0],
            right_impulses_250hz_Ns={
                k: [r[k] for r, _ in self.samples] for k in self.original.pieces
            },
            inter_arm_250hz_Ns=[impact for _, impact in self.samples],
        )
        return row

    def close(self):
        self.original.close()


class DualDestination(Destination):
    """One selected arm or an explicitly synchronized pair on each command."""

    program = DualProgram
    speaker = DualSpeaker
    arm_type = Arm
    command_type = DualMove

    def __init__(self, task, seed, run_dir, revision, rgbd):
        if revision != 2:
            raise ValueError("Dual-arm operation requires adapter revision 2")
        super().__init__(task, seed, run_dir, revision, rgbd)
        self.arms = [
            self.arm_type(task.robot, name, self._table_z) for name in ("left", "right")
        ]
        self._evidence = DualContacts(task, self._evidence)
        task.on_substep = self._evidence.substep
        self.info.update(
            dual_arm=True,
            move_syntax=SYNTAX,
            sensor_protocol=PROTOCOL,
            sensor_protocol_revision=4,
            layout="common workspace v1",
        )
        self._remaining = []

    def proprioception(self):
        return "\n".join(arm.readings() for arm in self.arms)

    def second_proprioception(self):
        right = self.arms[1]
        xyz, _ = right._tcp()
        return Proprioception(*xyz, right._jaw_mm())

    def start(self, move):
        if not isinstance(move, self.command_type):
            raise TypeError("Expected explicit dual-arm protocol")
        move.validate(self.info["limits"])
        tracks = []
        for arm, part in zip(self.arms, (move.left, move.right), strict=True):
            try:
                tracks.append(arm.validate_segment(part, move.ticks, self.step))
            except ValueError as error:
                raise ValueError(f"{arm.side} arm: {error}") from error
        self._remaining = list(zip(*tracks, strict=True))[::-1]

    def hold(self):
        if self._remaining:
            raise RuntimeError("Cannot hold while a model motion is pending")
        self._advance([arm.held() for arm in self.arms])

    def tick(self):
        if not self._remaining:
            raise RuntimeError("Call start() before tick()")
        self._advance(self._remaining.pop())
        return not self._remaining

    def _advance(self, ticks):
        drives = {
            arm.side: arm.drives(tick)
            for arm, tick in zip(self.arms, ticks, strict=True)
        }
        for i in substeps(SUBSTEPS, PHYSICS_HZ, self.task.runtime.pacing):
            dense = {}
            for side, (_, joints, velocity, grip) in drives.items():
                dense[side + "_arm"] = {
                    "position": joints[i : i + 1],
                    "velocity": velocity[None],
                }
                dense[side + "_gripper"] = {
                    "result": grip[i : i + 1],
                    "num_step": 1,
                    "per_step": 1.0,
                }
            self.task.take_dense_action(dense, save_freq=None)
            self.task.on_substep()
            if self.task.render_substep:
                self.task.render_substep(i + 1)
        for arm, tick in zip(self.arms, ticks, strict=True):
            arm.target = tick.target
            arm._opening = tick.opening
        self._opening = self.arms[0]._opening
        self._action = {side: item[0] for side, item in drives.items()}
        self.step += 1
        self._frame = None
        self._evidence.sample(self.task.scene.get_contacts())

    def state(self):
        row = super().state()
        right = self.arms[1]
        xyz, yaw = right._tcp()
        row.update(
            right_eef=xyz.tolist(),
            right_yaw=yaw,
            right_opening_mm=right._jaw_mm(),
            right_drive_percent=100 * right._opening,
        )
        if self._projection is not None:
            row["right_film_tcp_px"] = project(self._projection, xyz)
        return row
