"""Display-only lighting rig. It has no access to the controller or prompt."""

from __future__ import annotations

from copy import copy

import numpy as np
from PIL import Image


class Observer:
    """A three-quarter fixed lens on a separate copy of the MuJoCo model."""

    # World-space position, diffuse, specular, spotlight cutoff and exponent.
    fixtures = (
        ((0.34, -0.515, 1.76), (0.454, 0.39, 0.326), (0.13, 0.108, 0.08), 39, 2),
        ((1.18, -0.36, 0.72), (0.398, 0.38, 0.36), (0.06, 0.059, 0.046), 53, 2),
        ((-0.36, -1.6, 0.56), (0.16, 0.21, 0.268), (0.084, 0.104, 0.174), 46, 1),
        ((-1.22, 0.66, 0.91), (0.12, 0.155, 0.194), (0.084, 0.10, 0.126), 46, 1),
    )

    def __init__(self, model, *, width=1920, height=1080):
        import mujoco as mj

        self.model = model = copy(model)
        model.vis.global_.offwidth = width
        model.vis.global_.offheight = height
        model.vis.global_.fovy = 34
        model.vis.quality.offsamples = 4
        model.vis.quality.shadowsize = 4096
        model.vis.map.shadowscale = 1.03
        model.vis.headlight.ambient[:] = (0.275, 0.278, 0.284)
        model.vis.headlight.diffuse[:] = (0.19, 0.185, 0.18)
        model.vis.headlight.specular[:] = (0.012, 0.012, 0.012)
        # Retain the Panda's molded panel detail under the large key light.
        for i in range(model.nmat):
            mat = model.mat(i)
            if mat.name.startswith("robot0_") and min(mat.rgba[:3]) > 0.8:
                mat.rgba[:3] *= 0.79
                mat.specular[0] *= 0.70
        table = model.mat("table_texture")
        table.rgba[:3] = (0.825, 0.802, 0.742)
        table.reflectance[0] = 0
        table.specular[0] = 0.075
        table.shininess[0] = 0.23
        model.mat("walls_mat").rgba[:3] = (0.251, 0.361, 0.42)
        self.camera = mj.MjvCamera()
        self.camera.azimuth = 122
        self.camera.elevation = -21.2
        self.camera.distance = 1.785
        self.camera.lookat[:] = (-0.154, -0.056, 0.252)
        self.options = mj.MjvOption()
        self.options.geomgroup[0] = 0
        self.options.sitegroup[:] = 0
        self.renderer = mj.Renderer(model, width=width, height=height)

    def draw(self, data) -> Image.Image:
        import mujoco as mj

        self.renderer.update_scene(data, camera=self.camera, scene_option=self.options)
        scene = self.renderer.scene
        if not scene.lights[0].headlight:
            raise RuntimeError("Expected a MuJoCo headlight")
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
        scene.nlight = 1 + len(self.fixtures)
        for i, (pos, color, specular, cutoff, exponent) in enumerate(self.fixtures, 1):
            light = scene.lights[i]
            light.pos[:] = pos
            axis = np.array([-0.105, -0.03, 0.08]) - pos
            light.dir[:] = axis / np.linalg.norm(axis)
            light.directional = False
            light.headlight = False
            light.castshadow = i == 1
            light.cutoff = cutoff
            light.exponent = exponent
            light.attenuation[:] = (1, 0, 0)
            light.ambient[:] = 0
            light.diffuse[:] = color
            light.specular[:] = specular
        return Image.fromarray(self.renderer.render())

    def close(self) -> None:
        self.renderer.close()
