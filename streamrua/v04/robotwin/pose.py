"""Opt-in six-axis endpoint control, solved entirely before the first drive."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ...actions.robotwin import _LIMITS, _PAD_M, _hand_rotation
from ..pose6 import SYNTAX, PoseMove, PoseProgram
from .control import Interval
from .dual_env import Arm, DualDestination
from .dual_pose import SYNTAX as DUAL_SYNTAX, DualPoseMove, DualPoseProgram
from .environment import CheckedDestination

COMMON = (
    "Viewer left is positive X, viewer right is negative X, positive Y points "
    "toward the camera. Pad midpoint is 103.4 mm from the wrist along tool Z. "
    "Tips extend 8.9 mm beyond it along tool Z. Grip 0..100 drives 0..80 mm. "
    "Contact can stop a jaw before the drive position. A measurement is not a "
    "drive command. MOVE6 interpolates the pad linearly, orientation along a "
    "shortest rotation, and jaw opening with the same smooth time law. "
    "Choose every pose and duration. Avoid collisions yourself. An unreachable "
    "segment is rejected before it starts. Decide how to recover."
)
SINGLE = "Command the left Panda. Its counterpart is parked. " + COMMON
DUAL = (
    "Two independent Panda arms share one world frame. L and R select arms, "
    "not screen regions. LR commands both with one duration. A single-arm line "
    "holds the other arm's previous setpoints, including its jaw drive. "
    "If one selected arm fails IK, neither arm starts the line. " + COMMON
)
DOWN = Rotation.from_matrix(_hand_rotation(0))


def goal(move):
    """Rz(yaw) Ry(pitch) Rx(roll) R_down with extrinsic right-handed axes."""
    return (
        Rotation.from_euler("xyz", [move.roll, move.pitch, move.yaw], degrees=True)
        * DOWN
    )


def measured(driver):
    quat = np.asarray(driver.task.hand.entity_pose.q, dtype=float)
    return Rotation.from_quat(np.roll(quat, -1))


def angles(driver):
    return (measured(driver) * DOWN.inv()).as_euler("xyz", degrees=True).tolist()


def read_encoders(driver):
    xyz, _ = driver._tcp()
    joints = np.rad2deg(driver.task.arm.qpos[:7].astype(float)).round(2).tolist()
    roll, pitch, yaw = angles(driver)
    return (
        f"Pad XYZ mm {(1000 * xyz).round(2).tolist()}, "
        f"roll {roll:.2f}, pitch {pitch:.2f}, yaw {yaw:.2f} deg. "
        f"Measured opening {driver._jaw_mm():.2f} mm. Drive {100 * driver._opening:.2f}%.\n"
        f"Arm joints deg {joints}."
    )


def segment(driver, move, step):
    """Solve the exact interpolated endpoints using only pose and joint readings.

    No candidate is installed until all selected arms have complete tracks.
    Pinocchio is a kinematics copy and has no handle to the physical drives.
    """
    import sapien

    if not isinstance(move, PoseMove):
        raise ValueError("All three orientation angles must be explicit")
    move.validate(_LIMITS)
    task = driver.task
    xyz, _ = driver._tcp()
    delta = np.array([move.x, move.y, move.z], dtype=float) / 1000 - xyz
    initial = measured(driver)
    change = (initial.inv() * goal(move)).as_rotvec()
    previous = task.arm.qpos.astype(float)
    opening = driver._opening
    tracks = []
    for i in range(1, move.ticks + 1):
        u = i / move.ticks
        fraction = u * u * (3 - 2 * u)
        rotation = initial * Rotation.from_rotvec(fraction * change)
        wrist = xyz + fraction * delta - _PAD_M * rotation.as_matrix()[:, 2]
        wrist[2] += driver._table_z
        endpoint = sapien.Pose(wrist, np.roll(rotation.as_quat(), 1))
        q, ok, residual = task.pin.compute_inverse_kinematics(
            task.hand.index,
            task.arm.pose.inv() * endpoint,
            previous,
            eps=2e-6,
            dt=0.7,
            max_iterations=80,
        )
        if (
            not ok
            or not np.isfinite(q).all()
            or not np.isfinite(residual).all()
            or np.any(q[:7] < task.limits[:, 0])
            or np.any(q[:7] > task.limits[:, 1])
        ):
            raise ValueError(
                f"Unreachable MOVE6 pose at tick {step + i}, IK error {residual}"
            )
        aperture = opening + fraction * (move.grip / 100 - opening)
        tracks.append(Interval(previous[:7].copy(), q[:7].copy(), aperture))
        previous = q
    return tracks


class PoseDestination(CheckedDestination):
    program = PoseProgram
    proprioception = read_encoders

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.info.update(
            pose6d=True,
            move_syntax=SYNTAX,
            sensor_protocol=SINGLE,
            sensor_protocol_revision=6,
        )

    def start(self, move):
        self._remaining = segment(self, move, self.step)[::-1]

    def state(self):
        return dict(super().state(), tool_rpy_deg=angles(self))


class PoseArm(Arm):
    proprioception = read_encoders

    def validate_segment(self, command, ticks, step):
        if command is None:
            return [self.held()] * ticks
        return segment(self, command, step)


class DualPoseDestination(DualDestination):
    arm_type = PoseArm
    command_type = DualPoseMove
    program = DualPoseProgram

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.info.update(
            pose6d=True,
            move_syntax=DUAL_SYNTAX,
            sensor_protocol=DUAL,
            sensor_protocol_revision=7,
        )

    def state(self):
        return dict(
            super().state(),
            tool_rpy_deg=angles(self.arms[0]),
            right_tool_rpy_deg=angles(self.arms[1]),
        )
