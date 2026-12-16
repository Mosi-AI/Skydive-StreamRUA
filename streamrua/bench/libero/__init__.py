"""Native LIBERO-Object scene with a custom, interruptible two-carton task."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from time import monotonic_ns

import numpy as np
from PIL import Image

from ...camera.control import Drive, parse
from ...camera.control import target as waypoint
from ...camera.plant import expose
from ...camera.recording import Views
from ...motion import RESPONSE, kinematics, limited
from ...physics import CARTONS, HZ, JUICE, MILK, SETTLE, TASK, World, distance, servo
from .perception import Markers, locate
from .score import Evidence, score

__all__ = ["create"]

INSTRUCTIONS = {
    JUICE: "Put the orange juice carton in the basket.",
    MILK: "Put the milk carton in the basket.",
}
# C is the basket in the private RGB-D address book, never an output token.
RECIPE = {
    "APPROACH": ("MOVE {id} 250",),
    "GRASP": ("MOVE {id} 99", "CLOSE"),
    "LIFT": ("MOVE {id} 275",),
    "CARRY": ("MOVE C 275",),
    "PLACE": ("MOVE C 110", "OPEN", "MOVE C 270"),
}


def create(seed: int, run_dir: Path, *, swap_labels: bool = False) -> Libero:
    """Create one episode. The runtime owns the run directory and recording."""
    world = World(stream=True, seed=seed)
    try:
        for _ in range(SETTLE):
            world.step([0] * 6 + [-1])
        return Libero(world, seed, swap_labels=swap_labels)
    except BaseException:
        world.close()
        raise


class Libero:
    prompt = (
        "A and B mark the two cartons. The two corner close-ups show their initial "
        "appearance. Select the requested carton for placement in the basket. "
        "Write one action per line as a verb, a space and the selected carton "
        "letter. Use the same letter even for the fixed basket destination."
    )

    def __init__(self, world, seed, *, swap_labels=False):
        self._world = world
        shot = expose(world.sim)
        first = Image.fromarray(shot.color)
        self._frame = Future()
        self._frame.set_result((first, monotonic_ns()))
        book, self._key = locate(shot, seed)
        if swap_labels:
            book["A"], book["B"] = book["B"], book["A"]
            self._key["A"], self._key["B"] = self._key["B"], self._key["A"]
        self._markers = Markers(first, book)
        self._drive = Drive(book)
        self._approach = {
            label: waypoint(book, parse(RECIPE["APPROACH"][0].format(id=label), book))
            for label in self._key
        }
        self.instructions = {k: INSTRUCTIONS[v] for k, v in self._key.items()}
        self.info = {
            "backend": "libero",
            "task": "Place the requested carton in the basket",
            "native": True,
            "native_task": TASK,
            "implementation": "Native LIBERO OffScreenRenderEnv / MuJoCo, custom two-carton score",
            "assistance": (
                "First-frame RGB-D regions, color matching, scripted OSC_POSE waypoints "
                "and wrist feedback. Named object poses and contacts for logging and scoring only."
            ),
            "hz": HZ,
            "seed": seed,
            "settle_ticks": SETTLE,
            "labels": list(self._key),
            "commands": [op + " {id}" for op in RECIPE],
            "camera": shot.metadata(),
            "regions_mm": deepcopy(book),
        }
        self._active = None
        self._label = None
        self._next = 0
        self._reading = None
        self._hold_point = world.ee.copy()
        self._evidence = {obj: Evidence(world.pos(obj).tolist()) for obj in CARTONS}
        self._read()
        # Warm the offscreen workers and check each against the reset exposure.
        self._views = Views(self, self.info["camera"]["rgb"])

    def _read(self, action=None, setpoint=None, line=None, subcommand=None):
        w = self._world
        row = w.state()
        self._reading = dict(
            eef=row["eef"],
            width=float(np.ptp(row["gripper_qpos"])),
            rotation=w.sim.data.get_site_xmat("gripper0_grip_site").tolist(),
            wrench=w.env.robots[0].ee_force.tolist(),
            **kinematics(row["eef"], self._reading),
        )
        for obj, evidence in self._evidence.items():
            evidence.observe(
                row["objects"][obj]["pos"], row["contacts"][obj], self._reading["width"]
            )
        self._row = dict(
            row,
            **self._reading,
            sim_step=w.step_count,
            step=w.step_count - SETTLE,
            action=action,
            setpoint=setpoint,
            line=line,
            subcommand=subcommand,
            distances={k: distance(w.ee, p) for k, p in self._approach.items()},
        )

    def state(self) -> dict:
        return deepcopy(self._row)

    def score(self, target: str) -> dict:
        return score(target, self._key, self._evidence, self._row)

    def render_args(self, scene=None):
        """Views detaches the live geometry on the physics thread only."""
        return self._world.sim.model._model, self._world.scene(scene)

    def future_frame(self) -> Future[tuple[Image.Image, int]]:
        """Capture once on the owner thread. The shared RGB result is read-only."""
        if self._frame is None:
            self._frame = self._views.capture()
        return self._frame

    def future_image(self) -> Callable[[], Image.Image]:
        """Bind pixels and marker visibility now, resolve them on any thread."""
        frame = self.future_frame()
        draw = self._markers.draw
        moved = self._label if self._next >= 2 else None
        return lambda: draw(frame.result()[0].copy(), moved)

    def frame(self) -> Image.Image:
        return self.future_frame().result()[0].copy()

    def image(self) -> Image.Image:
        return self.future_image()()

    def start(self, line: str):
        op, _, label = line.strip().partition(" ")
        if label not in self._key or op not in RECIPE:
            raise ValueError(f"Unknown LIBERO command {line!r}")
        calls = [cmd.format(id=label) for cmd in RECIPE[op]]
        if op == "APPROACH" and self._next <= 1 and self._active in (None, "APPROACH"):
            drive = self._drive
            drive.handover(drive.owner + 1, calls[0], self._reading)
            # Scale the OSC translation bound to the remaining 3-D distance.
            # Keep the reversible part in flight for about six seconds at 20 Hz.
            if self._active != "APPROACH" or self._label != label:
                remaining = distance(self._world.ee, drive.goal)
                self._limit = max(0.003, remaining / (6.5 * HZ * RESPONSE))
            self._next = 0
        elif (
            self._active is not None
            or self._next >= len(RECIPE)
            or op != tuple(RECIPE)[self._next]
            or label != self._label
        ):
            raise ValueError(f"Out of order or inconsistent carton ID in {line!r}")
        else:
            self._drive.accept(calls[0], self._reading)
        self._active, self._label, self._calls = op, label, calls

    def _advance(self, action, setpoint, line, subcommand):
        self._world.step(action)
        self._frame = None
        self._read(action, setpoint, line, subcommand)

    def tick(self) -> bool:
        if not self._active:
            raise RuntimeError("Call start() before tick(), or use hold() while idle")
        drive = self._drive
        if drive.call is None:
            drive.accept(self._calls[0], self._reading)
        control = drive.command(self._reading)
        action = control["action"]
        if self._active == "APPROACH":
            # OSC_POSE normalizes translation by 5 cm.
            action[:3] = limited(np.asarray(action[:3]), self._limit / 0.05).tolist()
        self._advance(
            action,
            control["setpoint"],
            f"{self._active} {self._label}",
            control["line"],
        )
        self._hold_point = self._world.ee.copy()
        if drive.observe(self._reading):
            self._calls.pop(0)
            if not self._calls:
                self._next += 1
                self._active = None
                self._hold_point = drive.goal.copy()
                return True
        return False

    def hold(self):
        point = self._hold_point
        last = self._row["action"]
        grip = last[-1] if last is not None else -1
        error = limited((point - self._world.ee) * 1.35, 0.012)
        action = servo(self._world, error, grip)
        if self._label is None:
            action[3:6] = [0.0] * 3
        self._advance(action, point.tolist(), None, "HOLD")

    def close(self):
        if self._world is not None:
            self._views.close()
            self._views = None
            self._world.close()
            self._world = None
