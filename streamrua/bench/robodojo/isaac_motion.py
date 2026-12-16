"""CPU trajectory helper for the native RoboDojo arx_x5 General Pickup 0/3.

Only the caller advances Isaac. All coordinates are world metres and WXYZ.
The controller uses measured joints, link6 poses and object poses as assistance.
"""
from __future__ import annotations

import math

import numpy as np

from .kinematics import TCP, grasp_pose, ik

# Fast-RUA MotionController.TOOL_OFFSET_M, measured from link6 along local +X.
_TOOL = 0.155
_ABOVE = 0.940
_LIMIT = 200
# The rounded [0.707, 0, 0, 0.707] root in dual_x5.yml yields this small
# residual heading in the native link6 zero pose. The URDF IK uses exact pi/2.
_ROOT_YAW = 2 * math.atan2(0.707213521, 0.706999958) - math.pi / 2
# TCP offset in Z from the object centre, per-finger pre-open and closing
# targets (metres). The X5 CAD extends 2.57 mm beyond the tool point.
_GRIP = {"car": (-0.009, 0.030, 0.009), "shampoo": (-0.009, 0.044, 0.031)}


def _vector(values, size):
    v = np.asarray(values, dtype=float)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError(f"Expected {size} finite values")
    return v.copy()


def _pose(values):
    vec = _vector(values, 7)
    norm = np.linalg.norm(vec[3:])
    if norm < 1e-8:
        raise ValueError("Missing pose orientation")
    w, x, y, z = vec[3:] / norm
    rotation = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])
    return vec[:3], rotation


def _down(point, heading):
    # Convert the native tool point to the shorter URDF helper's convention.
    # Both offsets point down when link6 is in the grasp orientation.
    joints = ik(point + np.array([0., 0., _TOOL - TCP]), heading)
    joints[0] -= _ROOT_YAW
    return joints


def _ramp(t):
    """Trapezoidal speed with a short acceleration and braking phase."""
    t = min(1., max(0., t))
    blend = 0.15
    if t < blend:
        return t*t / (2*blend*(1-blend))
    if t > 1-blend:
        return 1 - (1-t)**2 / (2*blend*(1-blend))
    return (t - blend/2) / (1-blend)


def _opening(metres):
    # RoboDojo expands this scalar into two opposed prismatic drives.
    return (metres + 0.010) / 0.054


class NativeMotion:
    """Emit one native joint action per advance(). No simulator side effects."""

    def __init__(self, labels: dict[str, str], obs: dict):
        if set(labels) != {"A", "B"} or set(labels.values()) != set(_GRIP):
            raise ValueError("Expected the two labels for shampoo and car")
        self.labels = dict(labels)
        self._names = {}
        for label, kind in labels.items():
            matches = [key for key in obs["objects"] if key.startswith(kind + "_")]
            if len(matches) != 1:
                raise ValueError(f"Expected one native instance of {kind}")
            self._names[label] = matches[0]
        action = obs["joint_action"]
        self._left = _vector(action["left_arm_joint_state"], 6).tolist()
        self._left_ee = _vector(action["left_ee_joint_state"], 1).tolist()
        self.verb = self.label = None
        self.age = self.duration = 0

    @staticmethod
    def eef(obs: dict) -> list[float]:
        origin, rotation = _pose(obs["arms"]["right"])
        return (origin + _TOOL * rotation[:, 0]).tolist()

    def _grasp(self, obs, label):
        pos, rotation = _pose(obs["objects"][self._names[label]])
        return grasp_pose(self.labels[label], pos, rotation)

    def waypoints(self, obs: dict) -> dict[str, list[float]]:
        result = {}
        for label in self.labels:
            p, _ = self._grasp(obs, label)
            result[label] = [float(p[0]), float(p[1]), _ABOVE]
        return result

    def start(self, line: str, obs: dict) -> None:
        if line not in {f"{v} {k}" for v in ("APPROACH", "GRASP", "LIFT") for k in self.labels}:
            raise ValueError(f"Invalid native motion {line!r}")
        verb, label = line.split()
        if verb == "APPROACH":
            if self.verb not in (None, "APPROACH"):
                raise ValueError("Only the open approach can be replaced")
        elif (self.label != label or self.age != self.duration or
              self.verb != {"GRASP": "APPROACH", "LIFT": "GRASP"}[verb]):
            raise ValueError("Finish the preceding action on the same object first")

        remaining = _LIMIT - int(obs["step"])
        if verb == "APPROACH":
            # Reserve enough time for both contact phases, even on a late switch.
            duration = min(50, max(remaining - 68, min(26, remaining - 50)))
        elif verb == "GRASP":
            duration = min(34, remaining // 2)
        else:
            duration = min(34, remaining)
        if duration < (20 if verb == "APPROACH" else 25):
            raise RuntimeError("Insufficient native steps for the pickup trajectory")

        action = obs["joint_action"]
        current = _vector(action["right_arm_joint_state"], 6)
        tool = np.asarray(self.eef(obs))
        dz, pre, closed = _GRIP[self.labels[label]]
        if verb == "LIFT":
            # Freeze the grasp axis. A rolling object must not steer the wrist.
            goal = tool + [0., 0., 0.143]
            heading = self._heading
        else:
            goal, heading = self._grasp(obs, label)
            goal[2] = _ABOVE if verb == "APPROACH" else goal[2] + dz
        self._q1 = _down(goal, heading)
        self._q0 = current
        self._opening0 = float(_vector(action["right_ee_joint_state"], 1)[0])
        self._pre, self._closed = _opening(pre), _opening(closed)
        self._origin, self._goal, self._heading = tool, goal, heading
        if verb != "APPROACH":
            self._offset = current - _down(tool, heading)
        self.verb, self.label = verb, label
        self.age, self.duration = 0, duration

    def advance(self, obs: dict) -> tuple[dict[str, list[float]], bool]:
        if self.age >= self.duration:
            raise RuntimeError("Call start() before advancing another action")
        if int(obs["step"]) >= _LIMIT:
            raise RuntimeError("The official 200-step limit has been reached")
        i = self.age + 1
        if self.verb == "APPROACH":
            # Interpolate out of the folded reset pose in joint space. A new
            # approach starts at the observed angles, never at the old goal.
            t = _ramp(i / (self.duration - 2))
            q = self._q0 + t * (self._q1 - self._q0)
            opening = self._opening0 + (1.0 - self._opening0) * _ramp(i / 6)
        else:
            if self.verb == "GRASP":
                move = self.duration - 12
                # Narrow above the car to clear the can and phone stand.
                opening = self._opening0 + (self._pre - self._opening0) * _ramp(i / 7)
                opening += (self._closed - self._pre) * _ramp((i - move - 2) / 7)
            else:
                move = self.duration - 8
                opening = self._closed
            t = _ramp(i / move)
            point = self._origin + t * (self._goal - self._origin)
            q = _down(point, self._heading) + (1 - _ramp(i / 5)) * self._offset
        measured = _vector(obs["joint_action"]["right_arm_joint_state"], 6)
        delta = q - measured
        peak = float(np.max(np.abs(delta)))
        if peak > 0.30:
            q = measured + delta * (0.30 / peak)
        self.age = i
        return {
            "left_arm_joint_state": self._left.copy(),
            "left_ee_joint_state": self._left_ee.copy(),
            "right_arm_joint_state": q.tolist(),
            "right_ee_joint_state": [float(opening)],
        }, i == self.duration


__all__ = ["NativeMotion"]
