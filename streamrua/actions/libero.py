"""Numerical Panda commands in the native LIBERO object scene."""

from __future__ import annotations

import math
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from time import monotonic_ns

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation

from ..bench.libero.score import MIN_FINAL_HEIGHT_M, Evidence, score
from ..camera.plant import expose
from ..camera.recording import Views
from ..physics import BASKET, CARTONS, HZ, JUICE, MILK, SETTLE, TASK, World
from .base import Move

_LIMITS = ((-350, 350), (-400, 400), (0, 450))


def _yaw(rotation):
    # The Panda finger pads separate along the grip site's local x axis.
    return math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))


def _down(yaw):
    a = math.radians(yaw)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def _progress(t):
    """Linear interpolation with symmetric acceleration and braking."""
    ramp = 0.18
    if t < ramp:
        return t * t / (2 * ramp * (1 - ramp))
    if t > 1 - ramp:
        return 1 - (1 - t) ** 2 / (2 * ramp * (1 - ramp))
    return (t - ramp / 2) / (1 - ramp)


class _Segment:
    """Exactly one command. Inputs are only the command and robot proprioception."""

    def __init__(self, move: Move, position, rotation, drive, *, sim=None):
        from .rua import WaitMove
        from .rua_arc import ArcMove, checked_path

        move.validate(_LIMITS)
        self.ticks = move.ticks
        self.age = 0
        self.origin = np.array(position, dtype=float)
        self.span = np.array([move.x, move.y, move.z]) / 1000 - self.origin
        self.heading = _yaw(rotation)
        self.turn = math.remainder(float(move.yaw) - self.heading, 360.0)
        self.opening = drive
        self.change = move.grip - drive
        self.axes = None
        self.path = None
        if isinstance(move, WaitMove):
            # Use the exact start sample as a stationary OSC reference.
            # No velocity feedforward, wrist leveling or finger travel.
            self.span.fill(0.0)
            self.axes = rotation.copy()
            self.arc = np.zeros(3)
            self.change = 0.0
        elif isinstance(move, ArcMove):
            if sim is None:
                raise ValueError("Arc requires the live Panda model")
            self.axes = rotation.copy()
            self.arc = np.asarray(move.turn_rad)
            self.path = checked_path(
                move, sim, self.origin, self.axes, _LIMITS, _progress
            )
        elif hasattr(move, "rotation"):
            self.axes = rotation.copy()
            self.arc = Rotation.from_matrix(
                np.array(move.rotation) @ self.axes.T
            ).as_rotvec()

    def command(self, position, rotation, drive, quantum):
        t = _progress((self.age + 1) / self.ticks)
        dt = t - _progress(self.age / self.ticks)
        yaw = self.heading + self.turn * t
        if self.path is None:
            target = self.origin + self.span * t
            delta = 2.0 * (target - position) + 1.8 * dt * self.span
        else:
            target = self.path[self.age + 1]
            delta = 2.0 * (target - position) + 1.8 * (target - self.path[self.age])
        if self.axes is None:
            error = Rotation.from_matrix(_down(yaw) @ rotation.T).as_rotvec()
            angular = 2.0 * error
            angular[2] += 1.8 * dt * math.radians(self.turn)
        else:
            target_axes = Rotation.from_rotvec(self.arc * t).as_matrix() @ self.axes
            error = Rotation.from_matrix(target_axes @ rotation.T).as_rotvec()
            angular = 2.0 * error + 1.8 * dt * self.arc
        # PandaGripper integrates only the sign at every physics substep.
        # Control its drive setpoint, so obstruction does not release a grip.
        gap = drive - (self.opening + self.change * t)
        finger = np.sign(gap) if abs(gap) > quantum / 2 else 0.0
        return np.clip(np.r_[delta / 0.05, angular / 0.5, finger], -1, 1).tolist()


def _measure(shot):
    """Report all visible patches of table relief without classifying them."""
    points = shot.cloud() * 1000
    x, y, z = points.transpose(2, 0, 1)
    surface = (abs(x) < 420) & (abs(y) < 420) & (z > 9) & (z < 204)
    components, _ = ndimage.label(surface)
    rows = []
    for i, (v, u) in enumerate(ndimage.find_objects(components), 1):
        mask = components[v, u] == i
        if mask.sum() < 65:
            continue
        cloud = points[v, u][mask]
        # The upper surface is less biased toward the camera than side walls.
        cap = cloud[cloud[:, 2] > np.percentile(cloud[:, 2], 98) - 2]
        top = np.percentile(cap, [1, 99], axis=0).mean(axis=0)
        low, high = np.percentile(cloud[:, :2], [1, 99], axis=0)
        rgb = np.median(shot.color[v, u][mask], axis=0).round().astype(int)
        reading = (
            f"uv=({u.start},{v.start})-({u.stop - 1},{v.stop - 1}) "
            f"rgb={rgb.tolist()} "
            f"top=({top[0]:.0f},{top[1]:.0f},{top[2]:.0f}) "
            f"seenXY={high[0] - low[0]:.0f}x{high[1] - low[1]:.0f}"
        )
        rows.append((u.start, reading))
    return "\n".join(line for _, line in sorted(rows))


def create(seed: int, run_dir: Path, *, rua=False) -> Libero:
    """The parent runner owns all files and the episode clock."""
    world = World(stream=True, seed=seed)
    try:
        for _ in range(SETTLE):
            world.step([0] * 6 + [-1])
        return Libero(world, seed, rua=rua)
    except BaseException:
        world.close()
        raise


class Libero:
    def __init__(self, world, seed, *, rua=False):
        self._world = world
        self.step = 0
        self._segment = None
        self._shot = expose(world.sim)
        self._frame = Future()
        self._frame.set_result((Image.fromarray(self._shot.color), monotonic_ns()))
        self._pads = tuple(
            world.gripper.important_geoms[key][0]
            for key in ("left_fingerpad", "right_fingerpad")
        )
        base = world.env.env
        substeps = int(base.control_timestep / base.model_timestep)
        self._quantum = 50 * world.gripper.speed * substeps
        self.info = {
            "task": "Place the requested carton in the basket and release it",
            "backend": "libero",
            "implementation": "LIBERO OffScreenRenderEnv / MuJoCo / Panda OSC_POSE",
            "native": True,
            "native_task": TASK,
            "benchmark_score": False,
            "seed": seed,
            "hz": HZ,
            "substeps": substeps,
            "camera": self._shot.metadata(),
            "grip_drive_increment_pct": self._quantum,
            "settle_ticks": SETTLE,
            "limits": [list(bounds) for bounds in _LIMITS],
            "assistance": (
                "Unmarked agentview RGB, calibrated depth patch measurements and "
                "Panda proprioception. One numeric segment at a time with pose "
                "feedback and native sign-driven finger motors. Named object poses "
                "and contact predicates are used only for logs and scoring."
            ),
        }
        if rua:
            from .libero_frame import calibrate

            calibration = calibrate(world.sim)
            self.info["arm_frame"] = {
                k: v.tolist() for k, v in vars(calibration).items()
            }
            self.info["speed_limit_mps"] = 0.14
            self.info["min_final_height_m"] = MIN_FINAL_HEIGHT_M
            self.info["visual_prompt_version"] = 2
            if rua in ("arm", "table"):
                self.info["rua_frame"] = rua
                self.info["base_calibration"] = self.info["arm_frame"]
                if rua == "table":
                    self.info["arm_frame"] = {
                        "base_xyz_mm": [0.0, 0.0, 0.0],
                        "base_rotation": np.eye(3).tolist(),
                        "pad_offset_mm": [0.0, 0.0, 0.0],
                    }
                self.info["assistance"] += (
                    " Fast-RUA calls in metres and degrees. All visible depth patches are "
                    "reported as measured. The table option moves the coordinate origin to "
                    "table center and controls the pad midpoint. Orientation follows a "
                    "shortest arc. All moves use the same rate limit."
                )
            else:
                self.info["assistance"] += (
                    " Fast-RUA tool calls in metres and degrees. All visible depth components "
                    "at least 100 mm tall are summarized with XY top midpoint and half-height. "
                    "Speed-limited linear position and shortest-arc orientation servo."
                )
        self._key = dict(zip("AB", CARTONS if seed % 2 else reversed(CARTONS)))
        names = {MILK: "milk", JUICE: "orange juice"}
        self.instructions = {
            key: f"Pick up the {names[body]} carton, carry it into the basket, "
            "release it there, and withdraw the open gripper clear of the basket. "
            "Leave the other carton untouched."
            for key, body in self._key.items()
        }
        self._evidence = {name: Evidence(world.pos(name).tolist()) for name in CARTONS}
        self._record(None)
        self._views = Views(self, self.info["camera"]["rgb"])

    def _pose(self):
        data = self._world.sim.data
        left, right = (data.get_geom_xpos(n) for n in self._pads)
        return (left + right) / 2, data.get_site_xmat("gripper0_grip_site")

    def _drive(self):
        return float(self._world.gripper.current_action[0] + 1) * 50

    def _width(self):
        return float(np.ptp(self._world.obs["robot0_gripper_qpos"]))

    def start(self, move: Move):
        self._segment = _Segment(
            move, *self._pose(), self._drive(), sim=self._world.sim
        )

    def tick(self) -> bool:
        segment = self._segment
        if segment is None:
            raise RuntimeError("No active numeric move")
        action = segment.command(*self._pose(), self._drive(), self._quantum)
        self._world.step(action)
        self.step += 1
        self._shot = self._frame = None
        segment.age += 1
        done = segment.age == segment.ticks
        if done:
            self._segment = None
        self._record(action)
        return done

    def _exposure(self):
        if self._shot is None:
            self._shot = expose(self._world.sim)
        return self._shot

    def render_args(self, scene=None):
        return self._world.sim.model._model, self._world.scene(scene)

    def future_frame(self) -> Future[tuple[Image.Image, int]]:
        """Detach each video frame on the physics thread, then render off-thread."""
        if self._frame is None:
            self._frame = self._views.capture()
        return self._frame

    def future_image(self):
        frame = self.future_frame()
        return lambda: frame.result()[0].copy()

    def frame(self) -> Image.Image:
        return self.future_frame().result()[0].copy()

    def image(self) -> Image.Image:
        return self.frame()

    def observe(self) -> str:
        shot = self._exposure()
        position, rotation = self._pose()
        fingers = self._world.obs["robot0_gripper_qpos"] * 1000
        joints = np.degrees(self._world.env.robots[0]._joint_positions)
        return (
            "World mm: tabletop Z=0, +Z up. +X toward camera (down image), "
            "+Y right in image. Downward Panda, closing yaw from +X toward +Y.\n"
            f"Tick {self.step}: pad midpoint TCP xyz mm={(1000 * position).round(1).tolist()}, "
            f"yaw={_yaw(rotation):.1f} deg, finger joints mm={fingers.round(1).tolist()}, "
            f"measured opening={self._width() * 1000:.1f} mm (full 80 mm), "
            f"drive={self._drive():.1f}% (changes by {self._quantum:g} percentage "
            "points per tick or holds, actual opening can lag or be obstructed), "
            f"arm joints deg={joints.round(1).tolist()}.\n"
            "Agentview 640x480, pixels (u right,v down) from upper left. "
            f"Focal={shot.focal:.2f} px, principal=(319.5,239.5), "
            f"eye mm={(1000 * shot.eye).round(1).tolist()}, "
            f"camera [right,up,back] axes in world={shot.rot.T.round(4).tolist()}.\n"
            "Current RGB-D measurements, visible patches 9..204 mm above table. "
            "uv pixel box, median RGB, top surface midpoint xyz mm, visible X by Y span in mm. "
            "Occlusion can shrink or merge patches. Robot parts may appear.\n"
            + _measure(shot)
        )

    def _record(self, action):
        # No feedback to the servo or camera. LIBERO's returned done is the
        # milk predicate, which can become true before release and withdrawal.
        row = self._world.state()
        position, rotation = self._pose()
        width = self._width()
        for name, evidence in self._evidence.items():
            evidence.observe(row["objects"][name]["pos"], row["contacts"][name], width)
        self._row = dict(
            row,
            step=self.step,
            sim_step=row["step"],
            terminal=bool(self._world.env.env.done),
            grip_site=row["eef"],
            arm_joints_rad=self._world.env.robots[0]._joint_positions.tolist(),
            eef=position.tolist(),
            eef_quat_xyzw=Rotation.from_matrix(rotation).as_quat().tolist(),
            yaw=_yaw(rotation),
            width=width,
            grip_drive_pct=self._drive(),
            action=action,
            objects={k: row["objects"][v] for k, v in self._key.items()},
            basket=row["objects"][BASKET],
            distances={
                k: math.dist(position[:2], row["objects"][v]["pos"][:2])
                for k, v in self._key.items()
            },
        )

    def state(self) -> dict:
        return deepcopy(self._row)

    def score(self, target: str) -> dict:
        # Preserve the original withdrawal test at the native grip site.
        return score(
            target,
            self._key,
            self._evidence,
            dict(self._row, eef=self._row["grip_site"]),
        )

    def close(self):
        if self._world is not None:
            self._views.close()
            self._world.close()
            self._world = None
