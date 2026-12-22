"""A fixed, unmarked workbench. No scripted manipulation or planner."""

from __future__ import annotations

import numpy as np
import sapien
from envs._base_task import Base_Task
from sapien import render

from ...shared.robotwin.dual_env import DualTable
from ...shared.robotwin.scene import TABLE
from ...shared.robotwin.visuals import _material, _rounded, bin_body, workbench
from .layout import BAR_DENSITY, BAR_HALF, BAR_XY, BASE, RIM, TRAY_HALF, TRAYS


def _finish():
    """Fine grain on the rounded shell, in object coordinates on every view."""
    grain = np.random.default_rng(7).normal(224, 14, (384, 1024))
    grain[[21, 22, 23, -24, -23, -22]] *= 0.74
    pixels = np.full((*grain.shape, 4), 255, np.uint8)
    pixels[..., :3] = np.clip(grain[..., None] * [1, 0.042, 0.052], 0, 255)
    foam = _material((0.93, 0.038, 0.045), 0.78)
    foam.base_color_texture = render.RenderTexture2D(
        pixels, "R8G8B8A8Unorm", mipmap_levels=5
    )
    mesh = _rounded(BAR_HALF, 0.0024, foam)
    for part in mesh.parts:
        x, y, z = (part.vertices / BAR_HALF).T
        uv = np.column_stack([0.5 + 0.5 * x, 0.5 + 0.25 * (y + z)])
        part.set_vertex_uv(uv.astype("f"))
    return mesh


class Bench(DualTable):
    def together_open_gripper(self, save_freq=-1):
        # RoboTwin's one startup reset maps 1.0 to 50 mm per finger, past
        # the Panda's 40 mm joint stops. Initialize at the actual stops so
        # the very first hold, before speech, changes no drive register.
        positions = {}
        for side in ("left", "right"):
            lo, hi = getattr(self.robot, side + "_gripper_scale")
            travel = float(getattr(self.robot, side + "_entity").get_qlimits()[7, 1])
            positions[side + "_pos"] = (travel - lo) / (hi - lo)
        super().together_open_gripper(save_freq=save_freq, **positions)

    def setup_scene(self):
        Base_Task.setup_scene(
            self,
            shadow=False,
            ambient_light=[0.39, 0.435, 0.48],
            direction_lights=[],
            point_lights=[
                [[0.58, 0.35, 1.65], [0.36, 0.405, 0.44]],
                [[-0.53, -0.48, 1.62], [0.28, 0.26, 0.235]],
            ],
        )
        render.set_camera_shader_dir("default")
        self.device_name = self.scene.render_system.device.name
        if "llvmpipe" not in self.device_name.lower():
            raise RuntimeError("Expected Mesa lavapipe")
        self.scene.add_directional_light(
            [-0.58, -0.42, -1],
            [1.36, 1.3, 1.22],
            shadow=True,
            position=[0, -0.08, 0.87],
            shadow_scale=0.68,
            shadow_map_size=1024,
        )

    def load_camera(self, **options):
        # Fixed head camera, wide enough to show both outer rims.
        mount = options["left_embodiment_config"]["static_camera_list"][0]
        mount["position"] = [0, 0.347, 1.595]
        super().load_camera(**options)

    def background(self):
        workbench(self.scene, self.table, TABLE)
        for entity in self.scene.get_entities():
            tone = {
                "backdrop": (0.395, 0.485, 0.584),
                "mount finish": (0.26, 0.338, 0.413),
                "mount": (0.294, 0.37, 0.435),
            }.get(entity.name)
            if tone:
                for mesh in entity.find_component_by_type(
                    render.RenderBodyComponent
                ).render_shapes:
                    mesh.material.base_color = [*tone, 1]

    def worktop(self):
        self.background()
        self.bins = {
            side: bin_body(self.scene, side, (*xy, TABLE), TRAY_HALF, BASE, RIM, tint)
            for side, (xy, tint) in TRAYS.items()
        }

    def load_actors(self):
        self.worktop()
        # One free body with its own rectangular collision geometry. Let
        # PhysX derive both mass and inertia from a uniform material density.
        bar = sapien.Entity()
        bar.name = "bar"
        bar.pose = sapien.Pose([*BAR_XY, TABLE + BAR_HALF[2] + 0.001])
        solid = sapien.physx.PhysxRigidDynamicComponent()
        shape = sapien.physx.PhysxCollisionShapeBox(
            half_size=BAR_HALF, material=self.scene.default_physical_material
        )
        shape.density = BAR_DENSITY
        solid.attach(shape)
        bar.add_component(solid)
        shell = render.RenderBodyComponent()
        shell.attach(_finish())
        bar.add_component(shell)
        self.scene.add_entity(bar)
        self.pieces = {"bar": bar}

    def camera(self, size):
        camera = self.scene.add_camera("studio", *size, np.deg2rad(33.8), 0.02, 4.0)
        eye = np.array([0.075, 0.739, 1.39])
        forward = [0.0, -0.048, 0.847] - eye
        forward /= np.linalg.norm(forward)
        left = np.cross([0, 0, 1], forward)
        left /= np.linalg.norm(left)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
        pose[:3, 3] = eye
        camera.entity.set_pose(sapien.Pose(pose))
        return camera
