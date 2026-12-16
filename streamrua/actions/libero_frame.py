"""Panda frame conversions for Fast-RUA's standard LIBERO profile (51f1db0).

Reference conventions are defined in benches/pose.py, benches/arm.py and
benches/libero/sim.py. The official TCP is the fixed grip site. This project's
table TCP is the finger-pad midpoint, with the unpermuted MuJoCo site axes.
Only calibrate() needs a simulator. All transforms operate on numeric values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

PANDA_STROKE_M = 0.08


def _number(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError("Expected a finite number")
    return float(value)


def _opening(value, maximum):
    value = _number(value)
    if not 0 <= value <= maximum:
        raise ValueError(f"Opening outside [0, {maximum}]")
    return value


def grip_to_pct(grip: float) -> float:
    """Convert the requested opening without motor rounding."""
    return 100.0 * _opening(grip, 1)


def pct_to_grip(opening_pct: float) -> float:
    return _opening(opening_pct, 100) / 100.0


def width_to_grip(width_m: float) -> float:
    """Official measured opening from the finger joint difference in metres."""
    return min(1.0, max(0.0, _number(width_m) / PANDA_STROKE_M))


def _points(value):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or a.shape[-1:] != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected finite xyz points with shape (..., 3)")
    return np.asarray(a, dtype=float)


def _snapshot(value, shape):
    a = _points(value).copy()
    if a.shape != shape:
        raise ValueError(f"Expected shape {shape}")
    if a.ndim == 2 and (
        not np.allclose(a.T @ a, np.eye(3), atol=1e-7, rtol=0) or np.linalg.det(a) < 0
    ):
        raise ValueError("Expected a right-handed rotation matrix")
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class OfficialPose:
    """Grip site in the robot base frame, metres, degrees and fraction open."""

    x: float
    y: float
    z: float
    pitch: float
    yaw: float
    roll: float
    grip: float

    def __post_init__(self):
        for name in ("x", "y", "z", "pitch", "yaw", "roll"):
            object.__setattr__(self, name, _number(getattr(self, name)))
        object.__setattr__(self, "grip", _opening(self.grip, 1))

    @property
    def xyz(self):
        return self.x, self.y, self.z

    @property
    def angles(self):
        return self.pitch, self.yaw, self.roll


@dataclass(frozen=True, eq=False)
class TablePose:
    """Pad midpoint in mm, site-to-table rotation (x closing, z approach), % open."""

    xyz_mm: np.ndarray
    rotation: np.ndarray
    opening_pct: float

    def __post_init__(self):
        object.__setattr__(self, "xyz_mm", _snapshot(self.xyz_mm, (3,)))
        object.__setattr__(self, "rotation", _snapshot(self.rotation, (3, 3)))
        object.__setattr__(self, "opening_pct", _opening(self.opening_pct, 100))


@dataclass(frozen=True, eq=False)
class Calibration:
    """Base pose in table coordinates and site-to-pad translation in site axes."""

    base_xyz_mm: np.ndarray
    base_rotation: np.ndarray
    pad_offset_mm: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "base_xyz_mm", _snapshot(self.base_xyz_mm, (3,)))
        object.__setattr__(self, "base_rotation", _snapshot(self.base_rotation, (3, 3)))
        object.__setattr__(self, "pad_offset_mm", _snapshot(self.pad_offset_mm, (3,)))

    def arm_to_table(self, xyz_m):
        """Transform points, including camera measurements, without any TCP offset."""
        return self.base_xyz_mm + 1000.0 * (_points(xyz_m) @ self.base_rotation.T)

    def table_to_arm(self, xyz_mm):
        return ((_points(xyz_mm) - self.base_xyz_mm) @ self.base_rotation) / 1000.0


def calibrate(sim, *, table_z_m=0.0, gripper_prefix="gripper0_") -> Calibration:
    """Snapshot robot geometry from a settled robosuite MjSim.

    Use the unloaded reset for target conversions. For asymmetric finger travel
    a fresh snapshot also captures the instantaneous lateral pad displacement.
    The table origin is (0, 0, table_z_m) in world axes. Robosuite 1.5 names
    the standard Panda gripper with the prefix 'gripper0_right_'.
    """
    data = sim.data
    origin = np.asarray(data.get_body_xpos("robot0_base")) - [0, 0, _number(table_z_m)]
    base = data.get_body_xmat("robot0_base")
    name = gripper_prefix + "grip_site"
    site = data.get_site_xpos(name)
    axes = data.get_site_xmat(name)
    left, right = (
        data.get_geom_xpos(f"{gripper_prefix}finger{i}_pad_collision") for i in (1, 2)
    )
    offset = axes.T @ ((left + right) * 0.5 - site)
    return Calibration(origin * 1000, base, offset * 1000)


def tool_rotation(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Tool axes in the arm frame. Columns are approach, finger line and normal."""
    angles = [_number(a) for a in (yaw, pitch, roll)]
    return Rotation.from_euler("ZYX", angles, degrees=True).as_matrix()


def _wrap(a):
    a = math.remainder(a, 360.0)
    return 180.0 if a == -180.0 else a


def _nearest(angles, near):
    if near is None:
        return angles
    p, y, r = angles
    other = (_wrap(180 - p), _wrap(y + 180), _wrap(r + 180))
    return min(
        (angles, other),
        key=lambda a: sum(abs(_wrap(v - ref)) for v, ref in zip(a, near, strict=True)),
    )


def _hint(near):
    if near is None:
        return None
    if isinstance(near, OfficialPose):
        return near.angles
    return tuple(_snapshot(near, (3,)).tolist())


def _angles(tool, near, vertical):
    a, fingers, normal = tool.T
    horizontal = math.hypot(a[0], a[1])
    pitch = math.degrees(math.atan2(-a[2], horizontal))
    if horizontal < vertical:
        # At a pole only yaw - roll (down) or yaw + roll (up) is observable.
        yaw = math.degrees(math.atan2(-fingers[0], fingers[1]))
        roll = near[2] if near is not None else 0.0
        return pitch, _wrap(yaw + math.copysign(1, pitch) * roll), _wrap(roll)
    yaw = math.atan2(a[1], a[0])
    # Removing yaw first avoids dividing two nearly zero entries at the poles.
    cross = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    roll = math.atan2(-cross @ normal, cross @ fingers)
    return _nearest((pitch, _wrap(math.degrees(yaw)), _wrap(math.degrees(roll))), near)


def to_table(pose: OfficialPose, cal: Calibration) -> TablePose:
    """Convert absolute arm-frame TCP to table-frame pad midpoint and site axes."""
    tool = cal.base_rotation @ tool_rotation(*pose.angles)
    site = tool[:, [1, 2, 0]]
    pad = cal.arm_to_table(pose.xyz) + site @ cal.pad_offset_mm
    return TablePose(pad, site, grip_to_pct(pose.grip))


def to_official(pose: TablePose, cal: Calibration, near=None) -> OfficialPose:
    """Exact inverse. An optional OfficialPose or (pitch,yaw,roll) selects a branch."""
    site = pose.xyz_mm - pose.rotation @ cal.pad_offset_mm
    tool = cal.base_rotation.T @ pose.rotation[:, [2, 0, 1]]
    angles = _angles(tool, _hint(near), 1e-12)
    return OfficialPose(*cal.table_to_arm(site), *angles, pct_to_grip(pose.opening_pct))


def shown_angles(pose: OfficialPose, near=None) -> tuple[float, float, float]:
    """Fast-RUA's rounded display angles. The near-vertical fold loses tilt detail."""
    tool = tool_rotation(*pose.angles)
    angles = _angles(tool, None, math.sin(math.radians(1)))
    p, y, r = (round(a, 2) for a in angles)
    if abs(p) >= 80:
        return p, round(_wrap(y - r if p > 0 else y + r), 2), 0.0
    return tuple(round(a, 2) for a in _nearest((p, y, r), _hint(near)))
