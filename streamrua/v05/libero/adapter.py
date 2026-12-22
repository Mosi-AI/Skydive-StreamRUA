"""Single scene, single physics owner. No model, simulator or voice starts at import."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .fixture import HZ, JOINT, PANTRY_SEED, breakfast_force, force, open_scene
from .motion import SYNTAX, Motion, edit_due, parse, proprioception
from .observer import Observer
from .trace import Recorder, archive_sim, load_sim, restore
from .vision import Cameras


def panda_protocol(table_mm, measurements):
    return f"""Panda. Write one full absolute line per straight segment.
{SYNTAX}
TCP coordinates in mm from base, X forward [50,880], Y left [-650,650], Z up [10,720]. Table Z={table_mm:g}. IK required.
Degrees [-180,180]. Tool rotation Rz(yaw) Ry(pitch) Rx(roll). Pitch 90 points down. At pitch 90 and roll 0 the jaws close along Y at yaw 0, along X at yaw 90. Pads are 16 mm squares centered 3.6 mm behind TCP. Tips reach 9 mm beyond TCP. Palm begins 31 mm behind TCP and can hit high surfaces.
Speed 10..250 mm/s, trapezoidal limits, 20 Hz. Grip is drive percent in multiples of 10, 100 fully open (80 mm), 0 full squeeze. Fingers start with translation and change drive by 10 per tick. A blocked gap can differ from drive.
RGB-D pair, overhead left (+X down, +Y right), side right. Pixel uv relative to each 512 square. {measurements}"""


INSTRUCTIONS = panda_protocol(
    0,
    "Measurements are anonymous visible surfaces crossing Z 40..100 mm. A surface can split or "
    "merge with another, or include the hand. High Z is visible geometry, not necessarily the "
    "contact shell. Apparent displacement is measured between views. No tracking or lead is "
    "applied by the drive.",
)


class Adapter:
    instructions = INSTRUCTIONS
    depth_profile = "band"
    syntax = SYNTAX
    parse = staticmethod(parse)

    def __init__(
        self, run_dir: Path, *, continuous=False, breakfast=False, pantry=False,
        pantry_seed=PANTRY_SEED, native=None,
    ):
        import mujoco as mj

        with ExitStack() as stack:
            if native and (pantry or breakfast):
                raise ValueError("Select one physical scene")
            self.sim = native() if native else open_scene(
                breakfast=breakfast, pantry=pantry, pantry_seed=pantry_seed
            )
            carriage = not (pantry or native)
            self.force = (breakfast_force if breakfast else force) if carriage else None
            stack.callback(self.sim.close)
            self.motion = Motion(self.sim)
            self.recorder = Recorder(self.sim, carriage=carriage)
            stack.callback(self.recorder.close)
            if continuous:
                from .live_view import LiveView

                self.cameras = LiveView(run_dir / "depth", self.sim, profile=self.depth_profile)
                self.motion.smooth = True
            else:
                self.cameras = Cameras(run_dir / "depth", self.sim)
            stack.callback(self.cameras.close)
            self.viewer = None
            self.initial_tcp = self.sim.tcp()[:3, 3].copy()
            self.vector = None
            model = self.sim.model
            self.motor = (
                int(model.jnt_dofadr[model.joint(JOINT).id]) if carriage else None
            )
            self.info = {
                "backend": "LIBERO-PRO / robosuite / MuJoCo",
                "mujoco": mj.__version__,
                "task": "Moving tray" if carriage else "Continuous conversation",
                "seed": self.sim.facts["seed"],
                "hz": HZ,
                "offline_film": True,
                "scene_sha256": archive_sim(
                    run_dir, self.sim.scene_xml, model=model if native else None
                ),
                "joint_trace_hz": round(1 / model.opt.timestep),
                "sensor_protocol": self.instructions,
                "move_syntax": SYNTAX,
                "arm": "Franka Panda OSC_POSE",
                "film_size": [1920, 1080],
                "units": "base frame m, radians, sim seconds. opening_mm in mm",
                "contact_geoms": {
                    "pads": list(self.recorder.fingers),
                    "mat": self.recorder.mat,
                    "props": {k: sorted(v[1]) for k, v in self.recorder.props.items()},
                },
            }
            if continuous:
                self.info["continuous_rgbd"] = True
                self.info["depth_profile"] = self.depth_profile
            if not carriage:
                geoms = self.info["contact_geoms"]
                del geoms["mat"]
                gripper = self.sim.rs.robots[0].gripper["right"]
                geoms["gripper"] = sorted(
                    model.geom(n).id for n in gripper.contact_geoms
                )
                geoms["table"] = model.geom("floor" if pantry else "table_collision").id
            if breakfast:
                self.info.update(
                    task_id="breakfast",
                    task="帮我收拾一下早餐",
                    motor="breakfast_force",
                )
            self.resources = stack.pop_all()

    @property
    def step(self):
        return self.sim.steps

    def observe(self):
        return self.cameras.read(self.sim)[1]

    def image(self):
        return self.cameras.read(self.sim)[0]

    def read_hand(self):
        """Proprioception only. No simulation object labels, joints or scoring fields."""
        from ..runtime.physical import HandReading

        tcp = self.sim.tcp()
        return HandReading(
            tuple(float(x) * 1000 for x in tcp[:3, 3]),
            self.sim.finger_width() * 1000,
            50 * (1 - self.motion.robot.level()),
            axis=tuple(float(x) for x in tcp[:2, 1]),
        )

    def proprioception(self):
        return proprioception(self.sim, self.motion)

    def film(self):
        if self.viewer is None:
            self.viewer = Observer(self.sim.model)
            self.resources.callback(self.viewer.close)
        try:
            return self.viewer.draw(self.sim.data)
        finally:
            self.sim.rs.sim._render_context_offscreen.gl_ctx.make_current()

    def state(self):
        return self.recorder.state(self.vector)

    def cue(self, version, quiet, active):
        return edit_due(version, active, self.initial_tcp, self.sim.tcp()[:3, 3])

    def start(self, move):
        self.motion.start(move)

    def interrupt(self):
        self.motion.interrupt()

    def _advance(self, *, hold):
        import mujoco as mj

        command = self.motion.command(hold=hold)
        if command.shape != (7,) or not np.all(np.abs(command) <= 1.000001):
            raise RuntimeError("Invalid native actuator command")
        self.vector = command.tolist()
        # The only externally driven generalized force is the carriage motor.
        # No object pose, predicate, reward or contact enters either command.
        sim = self.sim
        if self.motor is not None:
            sim.data.qfrc_applied[self.motor] = self.force(sim.steps)
        sim.env.step(command)
        sim.steps += 1
        # Synchronize world transforms to the integrated qpos at the boundary.
        mj.mj_forward(sim.model, sim.data)

    def tick(self):
        self._advance(hold=False)
        return self.motion.after_tick()

    def hold(self):
        self._advance(hold=True)

    def close(self):
        self.resources.close()


def create(run_dir: Path):
    return Adapter(Path(run_dir))


def replay_frames(run_dir: Path, steps: list[int], *, lens=None, plane_z=0.0):
    """One exact display frame per requested source step, no simulation advance."""
    if not steps:
        return
    if any(type(i) is not int or i < 0 for i in steps) or steps != sorted(set(steps)):
        raise ValueError("Request strictly increasing original step numbers")
    model, data = load_sim(run_dir)
    camera = Observer(model, lens=lens, plane_z=plane_z)
    try:
        requested = iter(steps)
        upcoming = next(requested)
        with (run_dir / "states.jsonl").open() as rows:
            for index, row in enumerate(rows):
                sample = json.loads(row)
                if sample["step"] != index:
                    raise ValueError("Noncontiguous recording")
                if index != upcoming:
                    continue
                restore(model, data, sample["state"])
                yield index, camera.draw(data)
                upcoming = next(requested, None)
                if upcoming is None:
                    return
        raise ValueError("Requested frame is missing")
    finally:
        camera.close()
