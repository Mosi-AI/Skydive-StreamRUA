"""RoboTwin scene setup and native dense joint control."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import sapien
import torch
import yaml
from envs.robot import MplibPlanner, Robot
from envs.stack_blocks_two import stack_blocks_two

# Pairs of episode seeds share a native scene but exchange the two labels.
# Keep the original selection first for exact replay of seeds 0 and 1.
LAYOUT_SEEDS = (91, 165, 400)
PHYSICS_HZ = 250
SUBSTEPS = 25


class _GripperRamp:
    # RoboTwin's gripper path is independent of the GPU motion planner.
    plan_grippers = MplibPlanner.plan_grippers


class LiftScene(stack_blocks_two):
    """Use upstream setup_demo, load_actors and take_dense_action."""

    def __init__(self, seed: int, run_dir: Path):
        super().__init__()
        self.layout_seed = LAYOUT_SEEDS[(seed // 2) % len(LAYOUT_SEEDS)]
        root = Path(os.environ["ROBOTWIN_SOURCE"])
        folder = root / "assets/embodiments/franka-panda"
        config = yaml.safe_load((folder / "config.yml").read_text())
        config["urdf_path"] = "panda_stream.urdf"
        # Look over the blocks towards the robots so the near wrist cannot
        # obscure a candidate during the model's second look.
        config["static_camera_list"][0].update(
            position=[0, 0.37, 1.42], forward=[0, -0.62, -0.7846018], left=[1, 0, 0]
        )
        options = yaml.safe_load(
            (root / "env_cfg/task_config/demo_clean.yml").read_text()
        )
        options["camera"].update(collect_wrist_camera=False, head_camera_type="D435")
        options.update(
            seed=seed % 2**32,
            task_name="stack_blocks_two",
            save_path=str(run_dir),
            left_robot_file=str(folder),
            right_robot_file=str(folder),
            left_embodiment_config=config,
            right_embodiment_config=config,
            embodiment=["franka-panda", "franka-panda", 0.35],
            dual_arm_embodied=False,
            embodiment_dis=0.35,
        )
        # The upstream reset seeds global generators. Leave callers' RNGs intact.
        numpy_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                self.setup_demo(**options)
        finally:
            np.random.set_state(numpy_state)
        self.arm = self.robot.left_entity
        self.hand = self.arm.find_link_by_name("panda_hand")
        self.pin = self.arm.create_pinocchio_model()
        self.limits = self.arm.get_qlimits()[:7]
        self.target = np.array(self.robot.get_left_arm_jointState()[:7])
        self.velocity = np.zeros(7)
        if not np.isclose(self.scene.timestep, 1 / PHYSICS_HZ):
            raise RuntimeError("Unexpected physics timestep")
        table_body = self.table.find_component_by_type(
            sapien.render.RenderBodyComponent
        )
        for shape in table_body.render_shapes:
            shape.material.base_color = [0.32, 0.43, 0.54, 1]

    def setup_scene(self):
        # RoboTwin's default RT shader needs a hardware ray tracing device.
        super().setup_scene(
            shadow=False,
            ambient_light=[0.31, 0.33, 0.35],
            direction_lights=[],
            point_lights=[
                [[0.5, 0.15, 1.42], [0.45, 0.45, 0.45]],
                [[-0.45, 0.3, 1.3], [0.18, 0.21, 0.23]],
            ],
        )
        sapien.render.set_camera_shader_dir("default")
        self.device_name = self.scene.render_system.device.name
        if "llvmpipe" not in self.device_name.lower():
            raise RuntimeError(f"Expected lavapipe, got {self.device_name}")
        self.scene.add_directional_light(
            [-0.85, 0.25, -1],
            [1.8, 1.67, 1.56],
            shadow=True,
            position=[0, 0, 0.9],
            shadow_scale=0.65,
            shadow_map_size=384,
        )

    def load_robot(self, **options):
        # Same URDF loader, home procedure, drives and link mass convention as
        # Base_Task.load_robot. Avoid its unconditional cuRobo initialization.
        self.robot = Robot(self.scene, False, **options)
        self.robot.communication_flag = False
        self.robot.left_planner = self.robot.right_planner = _GripperRamp()
        self.robot.init_joints()
        for arm in (self.robot.left_entity, self.robot.right_entity):
            for link in arm.get_links():
                link.set_mass(1.0)

    def load_actors(self):
        np.random.seed(self.layout_seed)
        super().load_actors()

    def _advance(self, start, end, grip=None):
        # One call to the native dense executor, exactly 25 x 4 ms.
        self.previous = start.copy()
        self.target = end.copy()
        self.velocity = (end - start) * (PHYSICS_HZ / SUBSTEPS)
        self.grip_samples = None if grip is None else grip["result"].tolist()
        self.take_dense_action(
            {
                "left_arm": {
                    "position": np.linspace(start, end, SUBSTEPS + 1)[1:],
                    "velocity": np.tile(self.velocity, (SUBSTEPS, 1)),
                },
                "left_gripper": grip,
                "right_arm": None,
                "right_gripper": None,
            },
            save_freq=None,
        )
