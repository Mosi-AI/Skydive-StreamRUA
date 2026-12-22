"""A RoboTwin 2.0 custom task with two physical receiving bins.

Only initialization, rendering and generic joint drives live here. There is no
planner, learned policy, target assignment or success predicate on the scene.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import sapien
import torch
import yaml
from envs._base_task import Base_Task
from envs.robot import MplibPlanner, Robot
from envs.utils import create_box, create_cylinder, create_table

from .control import substeps
from .visuals import bin_body, can_finish, polish, workbench

PHYSICS_HZ = 250
SUBSTEPS = 25
TABLE = 0.740
BLOCK_HALF = 0.025
BIN_HALF = (0.085, 0.076)
BASE_H = 0.007
RIM_H = 0.045
FILM_SIZE = (640, 360)


class _Reset:
    # Native RoboTwin opens both grippers as part of its one-time scene reset.
    plan_grippers = MplibPlanner.plan_grippers


class SortingTable(Base_Task):
    """RoboTwin lifecycle with the two Panda embodiments and CPU-only PhysX."""

    head_x = -0.16
    bin_x = (0.044, -0.364)
    bin_y = -0.069
    block_xy = ((-0.16, -0.041), (-0.089, 0.085))
    can_xy = (-0.252, 0.088)
    eye_x = -0.248
    aim_x = -0.15
    observer_size = FILM_SIZE

    def __init__(self, seed: int, run_dir: Path):
        super().__init__()
        self.layout_seed = seed
        root = Path(os.environ["ROBOTWIN_SOURCE"])
        folder = root / "assets/embodiments/franka-panda"
        config = yaml.safe_load((folder / "config.yml").read_text())
        config["urdf_path"] = "panda_stream.urdf"
        config["static_camera_list"][0].update(
            position=[self.head_x, 0.315, 1.495],
            forward=[0, -0.44, -0.898],
            left=[1, 0, 0],
        )
        options = yaml.safe_load(
            (root / "env_cfg/task_config/demo_clean.yml").read_text()
        )
        options["camera"].update(
            collect_wrist_camera=False, head_camera_type="Large_D435"
        )
        options.update(
            seed=seed % 2**32,
            task_name="change_the_destination",
            save_path=str(run_dir),
            left_robot_file=str(folder),
            right_robot_file=str(folder),
            left_embodiment_config=config,
            right_embodiment_config=config,
            embodiment=["franka-panda", "franka-panda", 0.43],
            dual_arm_embodied=False,
            embodiment_dis=0.43,
        )
        numpy_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                self._init_task_env_(**options)
        finally:
            np.random.set_state(numpy_state)
        self.arm = self.robot.left_entity
        self.hand = self.arm.find_link_by_name("panda_hand")
        self.pin = self.arm.create_pinocchio_model()
        self.limits = self.arm.get_qlimits()[:7]
        self.target = np.array(self.robot.get_left_arm_jointState()[:7])
        self.velocity = np.zeros(7)
        if not np.isclose(self.scene.timestep, 1 / PHYSICS_HZ):
            raise RuntimeError("Unexpected RoboTwin physics rate")
        # The native head sensor is installed by load_camera during reset.
        # A separate live observer is optional for instruments with pose logs.
        self.film = self.camera(self.observer_size) if self.observer_size else None
        self.on_substep = None
        self.render_substep = None

    def setup_scene(self):
        super().setup_scene(
            shadow=False,
            ambient_light=[0.22, 0.243, 0.286],
            direction_lights=[],
            point_lights=[
                [[0.4, 0.175, 1.43], [0.25, 0.295, 0.355]],
                [[-0.43, -0.41, 1.38], [0.28, 0.24, 0.19]],
            ],
        )
        sapien.render.set_camera_shader_dir("default")
        self.device_name = self.scene.render_system.device.name
        if "llvmpipe" not in self.device_name.lower():
            raise RuntimeError(f"Expected CPU lavapipe, got {self.device_name}")
        self.scene.add_directional_light(
            [-0.79, -0.38, -1],
            [2.04, 1.91, 1.72],
            shadow=True,
            position=[-0.16, -0.08, 0.87],
            shadow_scale=0.58,
            shadow_map_size=1024,
        )

    def create_table_and_wall(self, table_xy_bias, table_height):
        # The wide worktop includes the robot bases in the composition.
        self.table_xy_bias = table_xy_bias
        self.table_texture = self.wall_texture = None
        self.table = create_table(
            self.scene,
            sapien.Pose([0, 0, table_height]),
            length=2.25,
            width=0.7,
            height=table_height,
            thickness=0.05,
        )

    def load_robot(self, **options):
        self.robot = Robot(self.scene, False, **options)
        self.robot.communication_flag = False
        self.robot.left_planner = self.robot.right_planner = _Reset()
        self.robot.init_joints()
        for arm in (self.robot.left_entity, self.robot.right_entity):
            for link in arm.get_links():
                link.set_mass(1.0)

    def load_actors(self):
        # Perturb only the initial layout, before the upstream settling steps.
        rng = np.random.default_rng(self.layout_seed % 2**32)
        workbench(self.scene, self.table, TABLE)
        self.bins = {}
        for side, x, tint in (
            ("left", self.bin_x[0], (0.012, 0.34, 0.55)),
            ("right", self.bin_x[1], (0.94, 0.36, 0.041)),
        ):
            xy = rng.uniform([-0.008, -0.012], [0.008, 0.012]) + [x, self.bin_y]
            self.bins[side] = bin_body(
                self.scene, side, (*xy, TABLE), BIN_HALF, BASE_H, RIM_H, tint
            )
        self.pieces = {}
        for name, xy, color in (
            ("red", self.block_xy[0], (0.95, 0.022, 0.024)),
            ("jade", self.block_xy[1], (0.024, 0.52, 0.235)),
        ):
            px, py = xy + rng.uniform([-0.021, -0.016], [0.021, 0.016])
            half_angle = rng.uniform(-0.21, 0.21)
            pose = sapien.Pose(
                [px, py, TABLE + 0.001 + BLOCK_HALF],
                [np.cos(half_angle), 0, 0, np.sin(half_angle)],
            )
            cube = create_box(self, pose, (BLOCK_HALF,) * 3, color, name=name)
            polish(cube.actor, BLOCK_HALF, color)
            self.pieces[name] = cube.actor
        self.pieces["violet"] = create_cylinder(
            self,
            sapien.Pose([*self.can_xy, TABLE + 0.026], [0.70710678, 0, 0.70710678, 0]),
            radius=0.022,
            half_length=0.025,
            color=(0.32, 0.096, 0.66),
            name="violet",
        )
        can_finish(self.pieces["violet"])

    def camera(self, size):
        cam = self.scene.add_camera("studio", *size, np.deg2rad(40.5), 0.02, 4.0)
        eye = np.array([self.eye_x, 0.493, 1.163])
        forward = [self.aim_x, -0.018, 0.845] - eye
        forward /= np.linalg.norm(forward)
        left = np.cross([0, 0, 1], forward)
        left /= np.linalg.norm(left)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
        pose[:3, 3] = eye
        cam.entity.set_pose(sapien.Pose(pose))
        return cam

    def _advance(self, start, end, grip):
        """Apply the numeric model command using the native dense executor."""
        self.previous = start.copy()
        self.target = end.copy()
        self.velocity = (end - start) * (PHYSICS_HZ / SUBSTEPS)
        self.grip_samples = grip["result"].tolist()
        positions = np.linspace(start, end, SUBSTEPS + 1)[1:]
        for i in substeps(SUBSTEPS, PHYSICS_HZ, self.runtime.pacing):
            self.take_dense_action(
                {
                    "left_arm": {
                        "position": positions[i : i + 1],
                        "velocity": self.velocity[None],
                    },
                    "left_gripper": {
                        **grip,
                        "result": grip["result"][i : i + 1],
                        "num_step": 1,
                    },
                    "right_arm": None,
                    "right_gripper": None,
                },
                save_freq=None,
            )
            if self.on_substep:
                self.on_substep()
            if self.render_substep:
                self.render_substep(i + 1)
