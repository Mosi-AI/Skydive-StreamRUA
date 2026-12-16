"""Absolute table-frame commands for the native RoboDojo X5, layout 0/3.

Only the scorer consumes the named scene poses. Camera geometry and the
single-segment joint converter have no input for an instruction or object.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import MappingProxyType

import numpy as np
from PIL import Image

from ..bench.robodojo.isaac_protocol import RGBD_VERSION, Connection
from ..bench.robodojo.kinematics import TCP, ik
from .base import Move

_TABLE = np.array([0.0, 0.0, 0.765])
_LIMITS = ((-200, 700), (-400, 60), (0, 350))
_LAYOUT = "3df058fc65b8c241a5310d8b5f9bf1b402cd9ff8447a47dafb7367dd19a00072"
_HZ = 25
_MAX_STEPS = 200


def _tool(link):
    """Measured link6 XYZ WXYZ -> pad midpoint (table metres) and local X/Y axes."""
    p = np.asarray(link, dtype=float)
    if (
        p.shape != (7,)
        or not np.isfinite(p).all()
        or abs(np.linalg.norm(p[3:]) - 1) > 0.01
    ):
        raise ValueError("Invalid right wrist pose")
    w, x, y, z = p[3:] / np.linalg.norm(p[3:])
    forward = np.array(
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]
    )
    closing = np.array(
        [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)]
    )
    return p[:3] + TCP * forward - _TABLE, forward, closing


def _angle(direction):
    return math.atan2(direction[1], direction[0])


def _drive(percent):
    # robot_config.yml: 0..44 mm of physical travel per slide, but
    # RoboDojo maps a normalized command onto -10..44 mm per slide.
    return (10.0 + 44.0 * (percent / 100.0)) / 54.0


def _segment(move: Move, link, measured, drive, root_bias):
    """Convert exactly one MOVE to endpoint-inclusive references. No scene inputs."""
    move.validate(_LIMITS)
    current = np.asarray(measured, dtype=float)
    start, forward, _ = _tool(link)
    end = np.array([move.x, move.y, move.z], dtype=float) / 1000
    t = np.arange(1, move.ticks + 1, dtype=float) / move.ticks
    t = t * t * (3 - 2 * t)

    def solve(point):
        q = ik(point + _TABLE, math.radians(move.yaw))
        q[0] -= root_bias
        q[5] = math.remainder(q[5], math.tau)
        return q

    goal = solve(end)
    if forward[2] > -math.cos(math.radians(2)):
        # The native reset is folded and horizontal. Blend all six measured
        # joints until the requested downward pose, including on interruption.
        q = current + t[:, None] * (goal - current)
    else:
        # Interpolate XYZ with a downward tool. q6 = base heading + pi/2 - yaw.
        # Use the continuous yaw path ending on the requested wrist branch.
        q = np.array([solve(start + f * (end - start)) for f in t])
        q[:, 5] = q[:, 0] - (
            (1 - t) * (current[0] - current[5]) + t * (goal[0] - goal[5])
        )
    q[-1] = goal
    if (
        not np.isfinite(q).all()
        or np.max(abs(q[:, 5])) > 3.14
        or np.max(abs(q)) > math.tau
    ):
        raise ValueError("MOVE exceeds native X5 joint limits")
    opening = drive + t * (_drive(move.grip) - drive)
    opening[-1] = _drive(move.grip)
    return q, opening


def _camera(calibration):
    k = np.asarray(calibration["intrinsic_matrix"], dtype=float)
    transform = np.asarray(calibration["extrinsic_matrix"], dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 1
        or transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(
            transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5
        )
        or not np.allclose(transform[3], [0, 0, 0, 1])
    ):
        raise ValueError("Invalid head camera calibration")
    return k, transform[:3, :3], 1000 * (transform[:3, 3] - _TABLE)


def _cloud(depth, k, rotation, eye):
    """Unproject optical-axis depth from a USD pinhole. Return table mm."""
    z = np.asarray(depth, dtype=float)
    valid = np.isfinite(z) & (z > 0)
    if not valid.any():
        raise ValueError("Missing valid head depth")
    z = np.where(valid, z * 1000, np.nan)
    v, u = np.ogrid[: z.shape[0], : z.shape[1]]
    x = (u + 0.5 - k[0, 2]) * z / k[0, 0]
    y = (k[1, 2] - v - 0.5) * z / k[1, 1]
    return np.stack((x, y, -z), axis=-1) @ rotation.T + eye


def _patches(points):
    """4-connected depth surfaces, splitting discontinuous neighbours.

    Number horizontal runs then union touching runs. This only needs NumPy
    and works with the original lightweight Isaac client environment.
    """
    x, y, z = points.transpose(2, 0, 1)
    mask = (abs(x) < 700) & (abs(y + 50) < 550) & (z >= 3) & (z <= 350)
    starts = mask.copy()
    starts[:, 1:] &= ~(mask[:, :-1] & (abs(np.diff(z, axis=1)) < 20))
    runs = starts.cumsum().reshape(z.shape)
    links = mask[1:] & mask[:-1] & (abs(np.diff(z, axis=0)) < 20)
    parent = list(range(int(runs.max()) + 1))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = np.stack((runs[:-1][links], runs[1:][links]), axis=1)
    if pairs.size:
        # Long overlapping runs repeat the same adjacent pair many times.
        changed = np.r_[True, (pairs[1:] != pairs[:-1]).any(axis=1)]
        for above, below in pairs[changed].tolist():
            parent[root(below)] = root(above)
    v, u = np.nonzero(mask)
    labels = np.array([root(i) for i in range(len(parent))])[runs[v, u]]
    order = np.argsort(labels, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
        if len(group) >= 48:
            yield u[group], v[group], points[v[group], u[group]]


def _footprint(xy):
    """Smallest visible bounding rectangle sampled at one-degree intervals."""
    angles = np.radians(np.arange(90))
    axes = np.stack((np.cos(angles), np.sin(angles)))
    sample = xy[:: max(1, len(xy) // 1500)]
    span = np.ptp(sample @ axes, axis=0)
    perp = np.stack((-axes[1], axes[0]))
    index = np.argmin(span * np.ptp(sample @ perp, axis=0))
    basis = np.stack((axes[:, index], perp[:, index]))
    extents = np.ptp(xy @ basis.T, axis=0)
    long = int(extents.argmax())
    return extents[long], extents[1 - long], basis[long] * extents[long]


def _measure(points):
    rows = []
    for u, v, cloud in _patches(points):
        low, high = cloud.min(axis=0), cloud.max(axis=0)
        length, width, (dx, dy) = _footprint(cloud[:, :2])
        rows.append(
            (
                int(u.min()),
                (
                    f"uv=({u.min()},{v.min()})-({u.max()},{v.max()}) "
                    f"X={low[0]:.0f}..{high[0]:.0f} Y={low[1]:.0f}..{high[1]:.0f} "
                    f"Z={low[2]:.0f}..{high[2]:.0f} span={length:.0f}x{width:.0f} "
                    f"longXY=({dx:.0f},{dy:.0f})"
                ),
            )
        )
    return "\n".join(line for _, line in sorted(rows))


class _Evidence:
    """Isolate named layout records from the motion and vision paths."""

    names = MappingProxyType({"A": "shampoo", "B": "car"})

    def __init__(self, initial, score_target):
        self.initial = initial["objects"]
        self.instances = {}
        for label, kind in self.names.items():
            (name,) = [n for n in self.initial if n.startswith(kind + "_")]
            self.instances[label] = name
        self.target = initial["target"]
        if not self.target.startswith(score_target + "_") or len(self.initial) != 11:
            raise RuntimeError("Unexpected native reset or reward binding")
        self.peaks = dict.fromkeys(self.initial, 0.0)

    def record(self, obs):
        if obs["target"] != self.target or obs["objects"].keys() != self.initial.keys():
            raise RuntimeError("The native layout or reward binding changed")
        self.lifts = {n: p[2] - self.initial[n][2] for n, p in obs["objects"].items()}
        for name, height in self.lifts.items():
            self.peaks[name] = max(self.peaks[name], height)

    def poses(self, obs):
        labels = {n: k for k, n in self.instances.items()}
        return {
            labels.get(name, name): {
                "name": name,
                "pos": (np.array(p[:3]) - _TABLE).tolist(),
                "quat": p[3:],
                "dz": self.lifts[name],
            }
            for name, p in obs["objects"].items()
        }

    def score(self, target, obs):
        name = self.instances[target]
        lift = self.lifts[name]
        other = max(value for n, value in self.peaks.items() if n != name)
        success = obs["terminal"] and obs["success"] is True
        return {
            "passed": bool(
                success and self.target == name and lift > 0.10 and other <= 0.05
            ),
            "native": True,
            "target": target,
            "object": self.names[target],
            "lift_m": lift,
            "peak_lift_m": self.peaks[name],
            "other_peak_lift_m": other,
            "peak_by_object_m": dict(self.peaks),
            "original_target": name == self.instances["B"],
            "reward_rebound": self.target != self.instances["B"],
            "reward_target": self.target,
            "terminal": obs["terminal"],
            "native_success": obs["success"],
            "benchmark_score": False,
        }


class DojoIsaac:
    def __init__(self, connection, seed, run_dir, score_target):
        self._conn = connection
        self.run_dir = Path(run_dir)
        self.instructions = {
            "A": "Pick up the shampoo bottle and lift it more than 10 cm from its starting height without lifting anything else.",
            "B": "Pick up the toy car and lift it more than 10 cm from its starting height without lifting anything else.",
        }
        self.info = {
            "task": "RoboDojo General Pickup / arx_x5",
            "backend": "RoboDojo / Isaac Sim 5.1 (PhysX CPU, RTX RGB-D)",
            "native": True,
            "benchmark_score": False,
            "hz": _HZ,
            "substeps": 10,
            "action_limit": _MAX_STEPS,
            "protocol": RGBD_VERSION,
            "layout_set": 0,
            "layout_id": 3,
            "layout_sha256": _LAYOUT,
            "seed": int(seed),
            "seed_effect": "Fixed native layout and task order.",
            "limits": [list(b) for b in _LIMITS],
            "reset_count": 1,
            "camera": "cam_head",
            "image_size": [640, 480],
            "tcp_offset_m": TCP,
            "table_world_z_m": float(_TABLE[2]),
            "score_target": score_target,
            "assistance": (
                "Unmarked head RGB, calibrated axial RTX depth surface bounds and X5 proprioception. "
                "One numeric MOVE at a time. Downward analytical IK, measured joint interpolation "
                "from nonvertical poses, Cartesian interpolation when vertical, and linear jaw travel "
                "with the same time profile. Left arm parked. No object-based motion. "
                "Named poses are used only in logs and evaluation. Native reward is fixed at reset "
                "and may end the episode early. A non-original reward binding is a custom task."
            ),
        }
        self.step = 0
        self._action = self._segment = None
        self._obs, self._rgb = self._conn.request("reset", score_target=score_target)
        self._initial_steps = self._obs["sim_steps"]
        self._evidence = _Evidence(self._obs, score_target)
        self._record(None)
        # A folded reset points along base +X. Read the root rotation error
        # from proprioception instead of assuming an exact quarter turn.
        _, axis, _ = _tool(self._obs["arms"]["right"])
        joints = self._obs["joint_action"]
        self._root_bias = (
            _angle(axis) - joints["right_arm_joint_state"][0] - math.pi / 2
        )
        self._left = {
            key: list(q) for key, q in joints.items() if key.startswith("left_")
        }
        self._drive = float(joints["right_ee_joint_state"][0])

    def _record(self, previous_stamp):
        obs = self._obs
        if (
            obs["layout_sha256"] != _LAYOUT
            or obs["step"] != self.step
            or obs["sim_steps"] != self._initial_steps + 10 * self.step
            or obs["dispatcher_time"] == previous_stamp
            or self.step > _MAX_STEPS
        ):
            raise RuntimeError("Native layout, clock or exposure mismatch")
        self._evidence.record(obs)

    def start(self, move: Move):
        if self._obs["terminal"]:
            raise RuntimeError("Native episode already ended")
        self._segment = _segment(
            move,
            self._obs["arms"]["right"],
            self._obs["joint_action"]["right_arm_joint_state"],
            self._drive,
            self._root_bias,
        )
        self._age = 0

    def tick(self) -> bool:
        if self._segment is None or self._obs["terminal"] or self.step >= _MAX_STEPS:
            raise RuntimeError("No active numeric move or native episode ended")
        joints, openings = self._segment
        action = {
            **self._left,
            "right_arm_joint_state": joints[self._age].tolist(),
            "right_ee_joint_state": [float(openings[self._age])],
        }
        stamp = self._obs["dispatcher_time"]
        self._obs, self._rgb = self._conn.request("step", action)
        self._action = action
        self._drive = action["right_ee_joint_state"][0]
        self.step += 1
        self._age += 1
        self._record(stamp)
        done = self._age == len(joints) or self._obs["terminal"]
        if done:
            self._segment = None
        return done

    def frame(self):
        return Image.frombytes("RGB", (640, 480), self._rgb)

    def image(self):
        return self.frame()

    def observe(self) -> str:
        p, axis, closing = _tool(self._obs["arms"]["right"])
        joints = np.degrees(self._obs["joint_action"]["right_arm_joint_state"])
        width = 1000 * sum(self._obs["fingers"]["right"])
        k, rotation, eye = _camera(self._obs["cam_head"])
        depth = np.frombuffer(self._conn.depth, dtype="<f4").reshape(480, 640)
        points = _cloud(depth, k, rotation, eye)
        return (
            "Table frame in mm. Z=0 on the table, +Z up. +X right, +Y away (up image). "
            "Right X5, yaw is closing direction from +X toward +Y in degrees. Left arm parked.\n"
            f"Tick {self.step} of {_MAX_STEPS}. Measured pad midpoint TCP xyz={(1000 * p).round(1).tolist()}, "
            f"tool pointing vector={axis.round(3).tolist()}, projected closing yaw={math.degrees(_angle(closing)):.1f}, "
            f"joint angles deg={joints.round(1).tolist()}. Jaw gap={width:.1f} mm, full opening 88 mm, "
            f"drive={(54 * self._drive - 10) * 100 / 44:.1f}%. Fingertips extend about 13 mm past TCP. "
            "The folded arm rotates to vertical during a move. Downward reach requires "
            "hypot(R-20,Z+141.2) < 515 mm for horizontal distance R from base (300,-450).\n"
            "Head RGB-D 640x480, pixel (u right,v down) from top left. "
            f"Focal xy=({k[0, 0]:.3f},{k[1, 1]:.3f}) px, principal=({k[0, 2] - 0.5:g},{k[1, 2] - 0.5:g}) px, "
            f"eye mm={eye.round(2).tolist()}, world axes [right,up,back]={rotation.T.round(5).tolist()}.\n"
            "Measured from current camera optical-axis depth. Connected visible patches 3 to 350 mm "
            "above table. uv pixel bounds, XYZ ranges in mm, bounding length x width and long-edge "
            "XY vector in mm. Occlusions may split or merge surfaces. Robot parts may appear.\n"
            + _measure(points)
        )

    def state(self):
        obs = self._obs
        tcp, _, closing = _tool(obs["arms"]["right"])
        objects = self._evidence.poses(obs)
        return {
            "step": self.step,
            "sim_time": self.step / _HZ,
            "physx_step": obs["sim_steps"],
            "dispatcher_time": obs["dispatcher_time"],
            "eef": tcp.tolist(),
            "yaw": math.degrees(_angle(closing)),
            "width": sum(obs["fingers"]["right"]),
            "joints": obs["joint_action"],
            "action": self._action,
            "objects": objects,
            "distances": {k: math.dist(tcp[:2], objects[k]["pos"][:2]) for k in "AB"},
            "reward_target": obs["target"],
            "terminal": obs["terminal"],
            "success": obs["success"],
        }

    def score(self, target):
        return self._evidence.score(target, self._obs)

    def close(self):
        self._conn.close()


def create(seed: int, run_dir: Path, *, score_target="car") -> DojoIsaac:
    if score_target not in ("car", "shampoo"):
        raise ValueError("Unknown native scoring target")
    connection = Connection(depth=True)
    try:
        return DojoIsaac(connection, seed, run_dir, score_target)
    except BaseException:
        connection.close()
        raise
