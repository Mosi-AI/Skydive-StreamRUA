"""RoboTwin scene, native action generation and CPU joint control."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import sapien
import torch
import yaml
from envs.robot import MplibPlanner, Robot
from envs.stack_blocks_two import stack_blocks_two
from envs.utils import ArmTag
from scipy.spatial.transform import Rotation, Slerp

# Pairs of episode seeds share a native scene but exchange the two labels.
# Keep the original selection first for exact replay of seeds 0 and 1.
LAYOUT_SEEDS = (91, 165, 400)
PHYSICS_HZ = 250
SUBSTEPS = 25
APPROACH_TICKS = 68
PRE_GRASP = 0.104
LIFT = 0.14


class _GripperRamp:
    # RoboTwin's gripper path is independent of the GPU motion planner.
    plan_grippers = MplibPlanner.plan_grippers


class LiftScene(stack_blocks_two):
    """Use setup_demo, load_actors, grasp_actor and take_dense_action upstream."""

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
        self.grip = None
        self.grip_index = 0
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

    def choose_best_pose(self, res_pose, center_pose, arm_tag):
        # Keep the canonical top-down contact pose. No GPU search over tilts.
        return res_pose

    def grasp_actions(self, actor):
        _, actions = self.grasp_actor(
            actor,
            ArmTag("left"),
            pre_grasp_dis=PRE_GRASP,
            grasp_dis=0.015,
            contact_point_id=0,
            gripper_pos=0.35,
        )
        return actions

    def begin_motion(self, goal, ticks):
        # Capture measured state here, even for a replacement during motion.
        self.start_pose = np.asarray(self.robot.get_left_ee_pose())
        self.goal = np.array(goal)
        quaternions = np.array([self.start_pose, self.goal])[:, [4, 5, 6, 3]]
        self.rotate = Slerp([0, 1], Rotation.from_quat(quaternions))
        self.reference = self.arm.qpos.astype(float)
        self.duration = ticks
        self.elapsed = 0

    def motion_tick(self):
        self.elapsed += 1
        u = self.elapsed / self.duration
        s = u * u * (3 - 2 * u)
        xyz = self.start_pose[:3] + s * (self.goal[:3] - self.start_pose[:3])
        pose = np.r_[xyz, self.rotate(s).as_quat()[[3, 0, 1, 2]]]
        hand_pose = self.robot._trans_from_gripper_to_endlink(pose, "left")
        q, ok, error = self.pin.compute_inverse_kinematics(
            self.hand.index,
            self.arm.pose.inv() * hand_pose,
            self.reference,
            eps=2e-6,
            dt=0.7,
            max_iterations=50,
        )
        if not ok or not np.all(
            (q[:7] >= self.limits[:, 0]) & (q[:7] <= self.limits[:, 1])
        ):
            raise RuntimeError(f"Unreachable Panda pose, IK error {error}, q {q}")
        self._advance(self.reference[:7], q[:7])
        self.reference = q
        return self.elapsed == self.duration

    def begin_close(self, value):
        self.grip = self.set_gripper(set_tag="left", left_pos=value)
        self.grip_index = 0

    def close_tick(self):
        g = self.grip
        values = g["result"][self.grip_index : self.grip_index + SUBSTEPS]
        self._advance(
            self.target, self.target, {**g, "num_step": len(values), "result": values}
        )
        self.grip_index += len(values)
        return self.grip_index == g["num_step"]

    def hold_tick(self):
        self._advance(self.target, self.target)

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
