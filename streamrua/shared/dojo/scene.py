"""Client side of the continuous X5 simulation.

There are three paths. Perception reads only raster data, calibration and
proprioception. Motion uses one validated model line plus live joint feedback.
The recorder alone consumes the named body and contact evidence.
"""

from __future__ import annotations

import hashlib
import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

from ...actions.base import Move
from ...actions.dojo_isaac import (
    _LAYOUT,
    _LIMITS,
    _TABLE,
    _angle,
    _camera,
    _cloud,
    _footprint,
    _patches,
    _segment,
    _tool,
)
from ...bench.robodojo.isaac_protocol import check_action
from ..pose6 import SYNTAX, PoseMove, PoseProgram
from .delta import DELTA, FULL, DepthMemory
from .protocol import MAX_STEPS, SENSOR_SIZE, VERSION, Connection

SENSOR_PROTOCOL = (
    "Use the right ARX X5. The left arm stays parked. Table XYZ in mm, +X right, "
    "+Y away, -Y toward the operator, Z=0 tabletop. Yaw is the jaw closing axis "
    "from +X toward +Y. Measured jaw gap 0..88 mm, 100% drive requests 88 mm, "
    "0% requests zero gap. Contact can block closure. Fingertips extend about "
    "13 mm below the commanded pad midpoint TCP. A folded arm rotates downward "
    "during the first move. Top-down reach requires hypot(R-20,Z+141.2)<515 mm "
    "for horizontal distance R from base (300,-450). Motions interpolate the "
    "pose and aperture simultaneously. Joint steps are limited to 0.30 rad/tick. Jaw pressure persists only with a "
    "corresponding command. The latest camera may be partially occluded."
)

POSE_PROTOCOL = (
    "Use the right ARX X5. The left arm stays parked. Table XYZ in mm, "
    "+X right, +Y away, -Y toward the operator, Z=0 tabletop. "
    "Base (300,-450,100.5) mm. Measured gap 0..88 mm. Contact can block closure. "
    "Fingertips extend 13 mm beyond the pad midpoint along the pointing direction. "
    "Measured pointing and closing are tool X and Y in world axes. "
    "XYZ, shortest rotation and jaw drive use smoothstep interpolation. "
    "Unreachable paths, wrist outside ±3.14 rad, and joint steps over 0.5 rad "
    "per tick reject the entire command. The camera can be partially occluded."
)


def _sections(image, heading, long, low, high):
    # Report transverse spans for sufficiently resolved shapes only. There is
    # no semantic segmentation, grasp proposal or fit to an object catalogue.
    length, width = high - low
    if length < 45 or width < 15 or len(image) < 80:
        return ""
    fraction = (image[:, 0] - low[0]) / length
    if long @ [math.cos(math.radians(heading)), math.sin(math.radians(heading))] < 0:
        fraction = 1 - fraction
    widths = []
    for center in (0.1, 0.3, 0.5, 0.7, 0.9):
        band = image[abs(fraction - center) <= 0.05, 1]
        widths.append(f"{np.ptp(band):.0f}" if len(band) >= 4 else "?")
    return " spans=" + ",".join(widths)


def surfaces(points, *, revision=2):
    """Describe visible silhouettes uniformly, without object or target selection."""
    rows = []
    for u, v, cloud in _patches(points):
        xy = cloud[:, :2]
        length, width, vector = _footprint(xy)
        if length < 1 or width < 1:
            continue
        long = vector / length
        axes = np.stack((long, [-long[1], long[0]]))
        image = xy @ axes.T
        low, high = image.min(axis=0), image.max(axis=0)
        center = ((low + high) / 2) @ axes
        heading = (math.degrees(_angle(long)) + 90) % 180 - 90
        z = cloud[:, 2]
        rows.append(
            (
                int(u.min()),
                (
                    f"({u.min()},{v.min()})-({u.max()},{v.max()}) "
                    f"XY=({center[0]:.1f},{center[1]:.1f}) Z={z.min():.0f}..{z.max():.0f} "
                    f"{length:.1f}x{width:.1f} long={heading:.0f}deg"
                    + (
                        _sections(image, heading, long, low, high)
                        if revision >= 2
                        else ""
                    )
                ),
            )
        )
    return "\n".join(text for _, text in sorted(rows))


def describe(
    step, link, arm, gap, drive, calibration, depth, *, revision=2, pose6d=False
):
    """Format only camera and encoder observations for the model."""
    tcp, forward, closing = _tool(link)
    angles = np.degrees(arm)
    axis = f"closing {closing.round(3).tolist()}, " if pose6d else ""
    k, rotation, eye = _camera(calibration)
    return (
        f"Tick {step}. Measured TCP mm {(1000 * tcp).round(1).tolist()}, "
        f"pointing {forward.round(3).tolist()}, {axis}projected jaw yaw "
        f"{math.degrees(_angle(closing)):.1f} deg, arm joints deg {angles.round(1).tolist()}, "
        f"gap {gap:.1f} mm, drive {(54 * drive - 10) * 100 / 44:.1f}%.\n"
        "Head RGB-D 640x480, pixel u right and v down. Measured connected surfaces "
        "3..350 mm above the table, including possible robot parts. Pixel box, "
        "visible bounding rectangle centre XY, height range Z, length x width mm "
        "and long-axis heading from +X toward +Y. Occlusions may split or merge regions.\n"
        + (
            "Optional spans give visible transverse widths in mm at 10,30,50,70,90% "
            "along that heading (10% bands). Question mark means insufficient depth.\n"
            if revision >= 2
            else ""
        )
        + surfaces(_cloud(depth, k, rotation, eye), revision=revision)
    )


def film_pixel(calibration, tcp):
    """Project the measured tabletop TCP (metres) into the fixed film camera.

    The USD frame looks down local -Z and has +Y up. Pixel coordinates
    have their origin at the upper-left corner, including outside the crop.
    """
    k, rotation, eye = _camera(calibration)
    x, y, z = rotation.T @ (np.asarray(tcp) * 1000 - eye)
    if z >= 0:
        return None
    u, v, _ = k @ [x / -z, y / z, 1.0]
    return [float(u), float(v)]


class Scene:
    def __init__(
        self,
        connection,
        seed,
        run_dir,
        capture="continuous",
        *,
        depth_delta=False,
        pose6d=False,
    ):
        self._connection = connection
        self._cleanup = ExitStack()
        self.run_dir = Path(run_dir)
        self.step = 0
        self._action = self._segment = None
        self.capture = capture
        self.pose6d = pose6d
        self._depth_memory = DepthMemory() if depth_delta else None
        self._last_exposure = -math.inf
        self._saves = []
        self._encoder = ThreadPoolExecutor(1, thread_name_prefix="v04-exposure")
        if capture == "on_request":
            from .sparse import PhysicsWriter

            self.writer = PhysicsWriter
        self._record(connection.request("reset", seed=seed, capture=capture))
        packet = self._feedback
        self.info = {
            "backend": "RoboDojo / Isaac Sim 5.1, CPU PhysX and RTX RGB-D",
            "native": True,
            "benchmark_score": False,
            "task": "Undo and Replan · custom continuous General Pickup, dual X5",
            "protocol": VERSION,
            "sensor_revision": 3 if depth_delta else 2,
            "surface_encoding": DELTA if depth_delta else FULL,
            "capture": capture,
            "worker": packet.get("worker"),
            "seed": seed,
            "hz": 25,
            "substeps": 10,
            "physics_hz": 250,
            "joint_trace_hz": 250 if "substep_joints" in packet else 25,
            "action_limit": MAX_STEPS,
            "reset_count": 1,
            "layout_source_sha256": _LAYOUT,
            "layout_transform": packet["layout_transform"],
            "layout_sha256": packet["layout_sha256"],
            "table_world_z_m": float(_TABLE[2]),
            "head_camera": dict(packet["head"], size=list(SENSOR_SIZE)),
            "film_camera": dict(packet["film"], size=packet["film_size"]),
            "limits": [list(pair) for pair in _LIMITS],
            "sensor_protocol": SENSOR_PROTOCOL,
            "contact_masks": (
                "Bits 0 through 9 of each mask are the ten PhysX substeps in chronological "
                "order. Bilateral means contacts with both fingers of one gripper at the "
                "same substep. Supported means table contact. Minimum impulse 1e-5 N s."
            ),
            "qpos_order": "left arm radians, left fingers metres, right arm radians, right fingers metres",
        }
        if pose6d:
            self.program = PoseProgram
            self.info.update(sensor_protocol=POSE_PROTOCOL, move_syntax=SYNTAX)
        _, forward, _ = _tool(packet["arms"]["right"])
        initial = packet["joint_action"]
        self._reset = initial
        self._left = {k: q for k, q in initial.items() if k.startswith("left_")}
        self._root_bias = (
            _angle(forward) - initial["right_arm_joint_state"][0] - math.pi / 2
        )
        self._drive = initial["right_ee_joint_state"][0]

    def _record(self, payload):
        data, rgb, depth, film = payload
        if self.step == 0:
            self._clock = data["sim_steps"]
        if (
            data["step"] != self.step
            or data["sim_steps"] != self._clock + self.step * 10
        ):
            raise RuntimeError("Native step mismatch")
        if rgb is not None:
            exposure = data["dispatcher_time"]
            if not math.isfinite(exposure) or exposure <= self._last_exposure:
                raise RuntimeError("Stale RTX exposure")
            self._last_exposure = exposure
        elif self.capture != "on_request" or data["dispatcher_time"] is not None:
            raise RuntimeError("Missing RGB-D exposure")
        self._evidence = data.pop("evidence")
        self._feedback = data
        self._rgb, self._depth, self._film = rgb, depth, film
        self._observation = None
        if self.capture == "on_request" and rgb is not None:
            from .sparse import snapshot

            snapshot(self, data, rgb, depth, film)

    def _ensure_frame(self):
        if self._rgb is None:
            payload = self._connection.request("sample")
            current = payload[0]
            for key in (
                "arms",
                "fingers",
                "joint_action",
                "substep_joints",
                "sim_steps",
                "terminal",
            ):
                if current.get(key) != self._feedback.get(key):
                    raise RuntimeError(f"{key} changed without a physics tick")
            if self._evidence != current["evidence"]:
                raise RuntimeError("Rigid states changed without a physics tick")
            self._record(payload)

    def start(self, move: Move | PoseMove):
        if self._feedback["terminal"]:
            raise RuntimeError("The native episode is over")
        # Computing first leaves a rejected instruction free of actuator effects.
        arm = self._feedback["joint_action"]["right_arm_joint_state"]
        if self.pose6d:
            from .pose import segment as plan

            segment = plan(move, arm, self._drive, self._root_bias)
        else:
            if type(move) is not Move:
                raise ValueError("Expected one complete MOVE")
            segment = _segment(
                move, self._feedback["arms"]["right"], arm, self._drive, self._root_bias
            )
        self._age = 0
        self._segment = segment

    def _advance(self, action):
        if self._feedback["terminal"] or self.step >= MAX_STEPS:
            raise RuntimeError("Native episode ended")
        check_action(action)
        payload = self._connection.request("step", action=action)
        self.step += 1
        self._action = action
        self._drive = action["right_ee_joint_state"][0]
        self._record(payload)

    def tick(self) -> bool:
        if self._segment is None:
            raise RuntimeError("Start a model MOVE before ticking")
        angles, jaw = self._segment
        self._advance(
            {
                **self._left,
                "right_arm_joint_state": angles[self._age].tolist(),
                "right_ee_joint_state": [float(jaw[self._age])],
            }
        )
        self._age += 1
        done = self._age == len(jaw) or self._feedback["terminal"]
        if done:
            self._segment = None
        return done

    def hold(self):
        # Keep the last DRIVE, including closing pressure. Reading measured joint
        # positions and resubmitting those instead would relax a held object.
        self._advance(self._action or self._reset)

    def frame(self):
        self._ensure_frame()
        return Image.frombytes("RGB", tuple(self._feedback["film_size"]), self._film)

    def image(self):
        self._ensure_frame()
        return Image.frombytes("RGB", SENSOR_SIZE, self._rgb)

    def observe(self) -> str:
        self._ensure_frame()
        if self._observation is not None:
            return self._observation
        data = self._feedback
        gap = 1000 * sum(data["fingers"]["right"])
        depth = np.frombuffer(self._depth, dtype="<f4").reshape(SENSOR_SIZE[::-1])
        folder = self.run_dir / "depth"
        folder.mkdir(exist_ok=True)
        with (folder / f"step-{self.step:04d}.npy").open("xb") as f:
            np.save(f, depth, allow_pickle=False)
        self._observation = describe(
            self.step,
            data["arms"]["right"],
            data["joint_action"]["right_arm_joint_state"],
            gap,
            self._drive,
            data["head"],
            depth,
            pose6d=self.pose6d,
        )
        return self._observation

    def encode_observation(self, current, *, restore):
        """Change only the outgoing depth text. Retain every measured input."""
        if self._depth_memory is None:
            return current
        return self._depth_memory.transmit(current, restore=restore)

    def state(self):
        packet = self._feedback
        tcp, _, closing = _tool(packet["arms"]["right"])
        joints, fingers = packet["joint_action"], packet["fingers"]
        qpos = []
        for side in ("left", "right"):
            qpos.extend(joints[side + "_arm_joint_state"])
            qpos.extend(fingers[side])
        return {
            "step": self.step,
            "time_s": self.step / 25,
            "physx_step": packet["sim_steps"],
            "dispatcher_time": packet["dispatcher_time"],
            "capture": self.capture,
            "eef": tcp.tolist(),
            "film_tcp_px": film_pixel(self.info["film_camera"], tcp),
            "yaw": math.degrees(_angle(closing)),
            "opening_mm": 1000 * sum(fingers["right"]),
            "joints": joints,
            "qpos": qpos,
            **(
                {"substep_joints": packet["substep_joints"]}
                if "substep_joints" in packet
                else {}
            ),
            "arms": packet["arms"],
            "action": self._action,
            "objects": self._evidence,
            "terminal": packet["terminal"],
            "profile_ns": packet["profile_ns"],
            "depth_sha256": hashlib.sha256(self._depth).hexdigest()
            if self._depth is not None
            else None,
            "head_sha256": hashlib.sha256(self._rgb).hexdigest()
            if self._rgb is not None
            else None,
        }

    def close(self):
        self._connection.close()
        self._cleanup.close()
        self._encoder.shutdown(wait=True)
        for job in self._saves:
            job.result()


def create(seed: int, run_dir: Path, *, capture=None, pose6d=False) -> Scene:
    capture = capture or os.getenv("STREAMRUA_V04_DOJO_CAPTURE", "continuous")
    delta = os.getenv("STREAMRUA_V04_DOJO_DELTA", "0")
    if delta not in ("0", "1"):
        raise ValueError("STREAMRUA_V04_DOJO_DELTA must be 0 or 1")
    connection = Connection()
    try:
        with ExitStack() as stack:
            card = os.getenv("STREAMRUA_V04_DOJO_GPU_INDEX")
            if card is not None:
                if not card.isascii() or not card.isdecimal():
                    raise ValueError(
                        "Use the one physical GPU index visible to the host"
                    )
                from ..telemetry import gpu_trace

                stack.enter_context(gpu_trace(Path(run_dir), [card]))
            env = Scene(
                connection,
                seed,
                run_dir,
                capture,
                depth_delta=delta == "1",
                pose6d=pose6d,
            )
            env._cleanup = stack.pop_all()
            return env
    except BaseException:
        connection.close()
        raise
