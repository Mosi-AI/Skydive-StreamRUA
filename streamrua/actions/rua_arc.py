"""Literal Panda arcs, with geometric checks and a robot-only MuJoCo IK pass."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .libero_frame import TablePose, to_official
from .rua import Call, PoseMove, _grip, _number, _vector


@dataclass(frozen=True, kw_only=True)
class ArcCall(Call):
    center: list[float]
    angle: float
    axis: list[float]


@dataclass(frozen=True)
class ArcMove(PoseMove):
    """Table-frame line and signed rotation vector. The pad target is the endpoint."""

    center_m: list[float]
    turn_rad: list[float]


def parse_arc(positional, args):
    if len(positional) > 2:
        raise ValueError("Only center and angle can be positional")
    for key, value in zip(("center", "angle"), positional):
        if key in args:
            raise ValueError("Duplicate arc argument")
        args[key] = value
    dry = args.pop("dry_run", None)
    if dry is not None and not (isinstance(dry, ast.Constant) and dry.value is False):
        raise ValueError("Only dry_run=False is supported")
    required = {"center", "angle"}
    if not required <= args.keys() <= required | {"axis", "speed", "grip"}:
        raise ValueError("Expected arc(center, angle, *, axis, speed, grip)")
    angle = _number(args["angle"])
    speed = _number(args["speed"]) if "speed" in args else None
    if not 0 < abs(angle) <= 180 or (speed is not None and not 0.01 <= speed <= 0.25):
        raise ValueError("Arc needs 0 < |angle| <= 180 and speed in [0.01,0.25]")
    node = args.get("axis")
    if node is None:
        axis = [0.0, 0.0, 1.0]
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        name = node.value.lower()
        if not re.fullmatch(r"[+-]?[xyz]", name):
            raise ValueError("Invalid rotation axis")
        axis = [0.0] * 3
        axis["xyz".index(name[-1])] = -1.0 if name.startswith("-") else 1.0
    else:
        axis = _vector(node)
        size = math.hypot(*axis)
        if size < 1e-6:
            raise ValueError("Arc axis too small")
        axis = [x / size for x in axis]
    return ArcCall(
        "arc",
        center=_vector(args["center"]),
        axis=axis,
        angle=angle,
        grip=_grip(args["grip"]) if "grip" in args else None,
        speed=speed,
    )


def _sweep(origin, center, turn, limits, shoulder=None):
    """Check continuous extrema, including between consecutive servo samples."""
    angle = math.hypot(*turn)
    if not 0 < angle <= math.pi + 1e-14 or not np.isfinite(center).all():
        raise ValueError("Invalid arc")
    axis = turn / angle
    radial = origin - center
    radial -= (radial @ axis) * axis
    tangent = np.cross(axis, radial)
    # Each coordinate, and squared distance to a fixed point, is a constant
    # plus a*cos(theta) + b*sin(theta). Extrema are pi apart.
    phases = list(np.arctan2(tangent, radial) % math.pi)
    if shoulder is not None:
        offset = center - shoulder
        phases.append(math.atan2(offset @ tangent, offset @ radial) % math.pi)
    for phase in [0.0, angle, *(p for p in phases if 0 < p < angle)]:
        point = origin + (math.cos(phase) - 1) * radial + math.sin(phase) * tangent
        if not all(
            lo <= x * 1000 <= hi for x, (lo, hi) in zip(point, limits, strict=True)
        ):
            raise ValueError("Arc leaves workspace")
        if shoulder is not None and math.dist(point, shoulder) > 0.95:
            raise ValueError("Arc exceeds Panda shoulder reach")
    return angle * math.hypot(*radial)


def resolve_arc(call, info, cal, old, last):
    """Rotate both the TCP and the measured hand axes about the specified line."""
    center = cal.arm_to_table(call.center) / 1000
    turn = (cal.base_rotation @ call.axis) * math.radians(call.angle)
    pad = old.xyz_mm / 1000
    site = pad - old.rotation @ cal.pad_offset_mm / 1000
    length = max(_sweep(p, center, turn, info["limits"]) for p in (pad, site))
    swing = Rotation.from_rotvec(turn).as_matrix()
    axes = swing @ old.rotation
    grip = last.grip if call.grip is None else call.grip
    end = TablePose(1000 * (center + swing @ (pad - center)), axes, 100 * grip)
    target = to_official(end, cal, near=last)
    # Upstream scales its 60 deg/s turn limit with the requested linear speed.
    # Retain our slower linear cap and the existing acceleration and motor limits.
    speed = min(call.speed or 0.25, info["speed_limit_mps"])
    seconds = max(
        length / speed,
        abs(call.angle) / 60 * 0.25 / speed,
        abs(end.opening_pct - old.opening_pct) / 175,
    )
    move = ArcMove(
        *end.xyz_mm.tolist(),
        math.degrees(math.atan2(axes[1, 0], axes[0, 0])),
        end.opening_pct,
        max(3, math.ceil(seconds * info["hz"] / 0.82)),
        axes.tolist(),
        asdict(target),
        center.tolist(),
        turn.tolist(),
    )
    move.validate(info["limits"])
    return move


class _PandaIK:
    """Trace a continuous joint solution in scratch data, starting at the live arm."""

    def __init__(self, sim):
        import mujoco as mj

        self.m = m = sim.model._model
        self.d = d = mj.MjData(m)
        ids = [m.joint(f"robot0_joint{i}").id for i in range(1, 8)]
        self.site = m.site("gripper0_grip_site").id
        self.q = m.jnt_qposadr[ids]
        self.dofs = m.jnt_dofadr[ids]
        self.low, self.high = m.jnt_range[ids].T.copy()
        self.jac = np.empty((6, m.nv))
        # Only the seven joint readings enter this independent computation.
        d.qpos[self.q] = sim.data._data.qpos[self.q]
        # Squared shoulder-wrist span varies sinusoidally with joint 4.
        # Fit its phase from three FK evaluations on this exact Panda.
        angles = np.linspace(self.low[3], self.high[3], 3)
        spans = []
        for angle in angles:
            d.qpos[self.q[3]] = angle
            mj.mj_kinematics(m, d)
            spans.append(math.dist(d.xanchor[ids[1]], d.xanchor[ids[5]]) ** 2)
        fit = np.column_stack([np.ones(3), np.cos(angles), np.sin(angles)])
        _, a, b = np.linalg.solve(fit, spans)
        self.high[3] = min(self.high[3], math.atan2(b, a) - math.radians(30))
        self.shoulder = d.xanchor[ids[1]].copy()
        d.qpos[self.q] = sim.data._data.qpos[self.q]

    def check(self, point, axes):
        import mujoco as mj

        m, d, i = self.m, self.d, self.site
        start = d.qpos[self.q]
        for _ in range(20):
            q = d.qpos[self.q]
            if not np.all((self.low < q) & (q < self.high)):
                raise ValueError("Arc reaches a joint limit or elbow margin")
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            pos = point - d.site_xpos[i]
            rot = Rotation.from_matrix(
                axes @ d.site_xmat[i].reshape(3, 3).T
            ).as_rotvec()
            if np.linalg.norm(pos) <= 0.0002 and np.linalg.norm(rot) <= 0.001:
                return
            mj.mj_jacSite(m, d, self.jac[:3], self.jac[3:], i)
            j = self.jac[:, self.dofs]
            step = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), np.r_[pos, rot])
            d.qpos[self.q] = q + step
            if np.max(np.abs(d.qpos[self.q] - start)) > 0.10:
                raise ValueError("Discontinuous Panda IK along arc")
        raise ValueError("Arc has no verified continuous Panda IK solution")


def checked_path(move, sim, origin, axes, limits, progress):
    """Preflight every reference and the intervening path before any actuator tick."""
    center = np.asarray(move.center_m)
    turn = np.asarray(move.turn_rad)
    ik = _PandaIK(sim)
    site = sim.data.get_site_xpos("gripper0_grip_site").copy()
    pad_length = _sweep(origin, center, turn, limits)
    site_length = _sweep(site, center, turn, limits, ik.shoulder)
    # In addition to every servo target, check at most 3 mm / 1 degree apart.
    density = max(max(pad_length, site_length) / 0.003, math.degrees(math.hypot(*turn)))
    fractions = np.array([progress(k / move.ticks) for k in range(move.ticks + 1)])
    previous = 0.0
    for t in fractions:
        n = max(1, math.ceil((t - previous) * density))
        for k in range(1, n + 1):
            u = previous + (t - previous) * k / n
            r = Rotation.from_rotvec(turn * u).as_matrix()
            ik.check(center + r @ (site - center), r @ axes)
        previous = t
    rotations = Rotation.from_rotvec(fractions[:, None] * turn).as_matrix()
    path = center + rotations @ (origin - center)
    if not np.allclose(
        path[-1] * 1000, [move.x, move.y, move.z], rtol=0, atol=1e-6
    ) or not np.allclose(rotations[-1] @ axes, move.rotation, rtol=0, atol=1e-8):
        raise ValueError("Stale arc origin")
    return path
