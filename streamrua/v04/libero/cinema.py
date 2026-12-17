"""Render an independent observer from an exact, checked replay. CPU OSMesa only."""

from __future__ import annotations

import json
from copy import copy
from pathlib import Path
from typing import ClassVar

import mujoco as mj
import numpy as np
from PIL import Image

from ...bench.recorder import hashes, hashfile
from .evidence import prepare_output, replay, verify
from .services import save


class Camera:
    """All visual options apply solely to this copy of the MuJoCo model."""

    def __init__(self, sim, width=1920, height=1080):
        self.width, self.height = width, height
        model = copy(sim.model)
        self.model = model
        model.vis.global_.offwidth = width
        model.vis.global_.offheight = height
        model.vis.quality.offsamples = 4
        model.vis.quality.shadowsize = 3072
        model.vis.global_.fovy = 34
        model.vis.map.shadowscale = 1.03
        model.vis.headlight.ambient[:] = (0.27, 0.275, 0.295)
        model.vis.headlight.diffuse[:] = (0.25, 0.25, 0.25)
        model.vis.headlight.specular[:] = (0.06, 0.065, 0.07)
        # The default plane is named floor even in a tabletop task. Use the
        # same scene's wood surface as a planar material, without editing texels.
        tabletop = model.mat("table_texture").id
        texture = model.mat_texid[tabletop, mj.mjtTextureRole.mjTEXROLE_RGB]
        if texture < 0:
            raise ValueError("Missing table texture")
        model.tex_type[texture] = mj.mjtTexture.mjTEXTURE_2D
        model.mat_texuniform[tabletop] = 1
        model.mat_texrepeat[tabletop] = (1.0, 1.0)
        model.mat_specular[tabletop] = 0.18
        model.geom_matid[model.geom("floor").id] = tabletop
        self.camera = mj.MjvCamera()
        self.camera.azimuth = 159
        self.camera.elevation = -34
        self.camera.distance = 1.17
        self.camera.lookat[:] = (0, 0.015, 0.138)
        self.options = mj.MjvOption()
        self.options.geomgroup[0] = 0  # Collision shapes
        self.options.sitegroup[:] = 0  # Debug markers
        self.renderer = mj.Renderer(model, width=width, height=height)

    def light(self):
        scene = self.renderer.scene
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
        if not scene.lights[0].headlight:
            raise ValueError("Unexpected lighting layout")
        # One warm key with a shadow and a cooler soft fill.
        scene.nlight = 3
        for number in (1, 2):
            lamp = scene.lights[number]
            key = number == 1
            lamp.pos[:] = (1.18, 0.68, 1.55) if key else (-0.7, 0.4, 1.25)
            lamp.dir[:] = -lamp.pos / np.linalg.norm(lamp.pos)
            lamp.directional = not key
            lamp.headlight = 0
            lamp.cutoff = 29 if key else 40
            lamp.exponent = 4 if key else 1
            lamp.attenuation[:] = (1, 0, 0)
            lamp.ambient[:] = 0
            lamp.castshadow = key
            lamp.diffuse[:] = (0.45, 0.407, 0.36) if key else (0.16, 0.195, 0.235)
            lamp.specular[:] = (0.12, 0.1, 0.075) if key else (0.06, 0.1, 0.16)

    def draw(self, sim):
        self.renderer.update_scene(
            sim.data, camera=self.camera, scene_option=self.options
        )
        self.light()
        self.view = mj.mjv_averageCamera(*self.renderer.scene.camera)
        self.base = np.linalg.inv(sim.to_start)
        try:
            return self.renderer.render()
        finally:
            # robosuite 1.5 keeps its context current between sensor reads.
            sim.rs.sim._render_context_offscreen.gl_ctx.make_current()

    def project(self, xyz):
        """Arm frame metres to observer pixels. This method only runs offline."""
        view = self.view
        relative = (self.base @ np.array([*xyz, 1.0]))[:3] - view.pos
        depth = np.dot(relative, view.forward)
        if depth <= 0:
            return None
        right = np.cross(view.forward, view.up)
        focal = (
            self.height * view.frustum_near / (view.frustum_top - view.frustum_bottom)
        )
        u = self.width / 2 + focal * np.dot(relative, right) / depth
        v = self.height / 2 - focal * np.dot(relative, view.up) / depth
        return [round(float(u), 3), round(float(v), 3)]

    def close(self):
        self.renderer.close()


class Studio(Camera):
    """Three-quarter observer with a low sightline over the rim of the basket."""

    # World-space positions, RGB diffuse and specular terms. One shadow-casting
    # key, a front fill for packaging labels and two cooler lights from behind.
    lights = (
        ((0.28, -0.43, 1.73), (0.286, 0.256, 0.22), (0.061, 0.049, 0.035)),
        ((1.00, -0.52, 0.64), (0.317, 0.302, 0.276), (0.088, 0.076, 0.067)),
        ((-0.09, 1.76, 1.45), (0.188, 0.21, 0.243), (0.07, 0.097, 0.113)),
        ((-0.91, -0.24, 0.73), (0.113, 0.123, 0.154), (0.095, 0.122, 0.171)),
    )
    table_rgb = (0.258, 0.353, 0.44)
    wall_rgb = (0.112, 0.201, 0.253)

    def __init__(self, sim, width=1920, height=1080):
        super().__init__(sim, width, height)
        self.camera.azimuth = 132
        self.camera.elevation = -13
        self.camera.distance = 1.75
        self.camera.lookat[:] = (-0.165, -0.054, 0.175)
        self.model.mat("table_texture").rgba[:3] = self.table_rgb
        self.model.mat("table_texture").specular[0] = 0.065
        self.model.mat("walls_mat").rgba[:3] = self.wall_rgb

    def light(self):
        scene = self.renderer.scene
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
        head = scene.lights[0]
        if not head.headlight:
            raise ValueError("Unexpected lighting layout")
        head.ambient[:] = (0.365, 0.378, 0.381)
        head.diffuse[:] = (0.212, 0.201, 0.188)
        head.specular[:] = (0.01, 0.012, 0.016)
        scene.nlight = 1 + len(self.lights)
        for i, (position, diffuse, specular) in enumerate(self.lights, 1):
            lamp = scene.lights[i]
            key = i == 1
            lamp.pos[:] = position
            lamp.dir[:] = -lamp.pos / np.linalg.norm(lamp.pos)
            lamp.directional = not key
            lamp.headlight = 0
            lamp.cutoff = 31 if key else 45
            lamp.exponent = 2 if key else 1
            lamp.attenuation[:] = (1, 0, 0)
            lamp.ambient[:] = 0
            lamp.castshadow = key
            lamp.diffuse[:] = diffuse
            lamp.specular[:] = specular


class Cove(Studio):
    """Leave headroom during the lift and light the labels below the wrist."""

    lights = (
        ((0.60, 0.794, 1.45), (0.362, 0.335, 0.299), (0.038, 0.033, 0.026)),
        ((1.10, -0.41, 1.04), (0.385, 0.37, 0.34), (0.014, 0.015, 0.017)),
        ((-0.09, 1.76, 1.45), (0.116, 0.142, 0.152), (0.07, 0.097, 0.113)),
        ((-0.91, -0.24, 0.73), (0.092, 0.176, 0.239), (0.095, 0.122, 0.171)),
        ((0.52, -0.34, 0.595), (0.34, 0.32, 0.30), (0.005, 0.005, 0.005)),
    )
    table_rgb = (0.349, 0.459, 0.524)
    wall_rgb = (0.103, 0.181, 0.226)
    spots = ((1, 41, 2), (2, 41, 2), (5, 24, 6))
    ambient = (0.24, 0.25, 0.28)
    diffuse = (0.187, 0.172, 0.157)
    finish: ClassVar[dict[str, float]] = {
        "reflectance": 0.072,
        "specular": 0.106,
        "shininess": 0.22,
    }

    def __init__(self, sim, width=1920, height=1080):
        super().__init__(sim, width, height)
        self.camera.azimuth = 131
        self.camera.elevation = -14
        self.camera.distance = 1.95
        self.camera.lookat[:] = (-0.182, -0.044, 0.205)
        table = self.model.mat("table_texture")
        for name, amount in self.finish.items():
            getattr(table, name)[0] = amount

    def light(self):
        super().light()
        lights = self.renderer.scene.lights
        lights[0].ambient[:] = self.ambient
        lights[0].diffuse[:] = self.diffuse
        for i, cutoff, exponent in self.spots:
            lights[i].directional = False
            lights[i].cutoff = cutoff
            lights[i].exponent = exponent


def render(root, target, width=1920, height=1080, *, observer="classic"):
    views = {"classic": Camera, "studio": Studio, "cove": Cove}
    if observer not in views:
        raise ValueError("Unknown LIBERO observer")
    root, target = Path(root).resolve(), Path(target).resolve()
    if root in target.parents or root == target:
        raise ValueError("Render outside the immutable source recording")
    if not (
        640 <= width <= 3840 and 360 <= height <= 2160 and 1.3 <= width / height <= 1.8
    ):
        raise ValueError("Unsupported frame size")
    lineage = verify(root)
    prepare_output(target)
    camera = None
    try:
        with (target / "frames.jsonl").open("x", encoding="utf8") as index:

            def capture(sim, row):
                nonlocal camera
                if camera is None:
                    camera = views[observer](sim, width, height)
                rgb = camera.draw(sim)
                step = row["step"]
                name = f"{step:05d}.png"
                with (target / name).open("xb") as file:
                    Image.fromarray(rgb).save(file, format="PNG", compress_level=1)
                item = {
                    "file": name,
                    "step": step,
                    "host_ns": row["end"],
                    "sim_s": row["sim_time"],
                    "tcp_px": camera.project(row["eef"]),
                    "opening_mm": row["opening_mm"],
                    "objects_px": {
                        n: camera.project(v["pos"]) for n, v in row["objects"].items()
                    },
                }
                print(json.dumps(item, allow_nan=False), file=index, flush=True)
                if step % 50 == 0:
                    print(f"Frame {step}/{lineage['steps']}", flush=True)

            verified = replay(root, capture=capture)
    finally:
        if camera is not None:
            camera.close()
    report = {
        "source": root.name,
        "source_sha256": hashfile(root / "hashes.json"),
        "width": width,
        "height": height,
        "format": "RGB PNG",
        "control_hz": 20,
        "host_clock": "monotonic_ns",
        "mujoco": mj.__version__,
        "camera": "independent LIBERO observer",
        "observer": {
            "preset": observer,
            "azimuth_deg": camera.camera.azimuth,
            "elevation_deg": camera.camera.elevation,
            "distance_m": camera.camera.distance,
            "lookat_m": camera.camera.lookat.tolist(),
            "vertical_fov_deg": camera.model.vis.global_.fovy,
            "msaa": camera.model.vis.quality.offsamples,
            "shadow_size": camera.model.vis.quality.shadowsize,
        },
        "material": (
            f"scene table_texture and walls_mat with {observer} tints"
            if isinstance(camera, Studio)
            else "scene table_texture"
        ),
        "frames": lineage["steps"] + 1,
        **verified,
    }
    if isinstance(camera, Studio):
        report["observer"].update(
            lights=camera.lights,
            table_rgb=camera.table_rgb,
            wall_rgb=camera.wall_rgb,
            renderer_sha256=hashfile(Path(__file__)),
        )
    if isinstance(camera, Cove):
        report["observer"].update(
            table_finish=camera.finish,
            spots=camera.spots,
            head_ambient=camera.ambient,
            head_diffuse=camera.diffuse,
        )
    save(target / "render.json", report)
    hashes(target)
    return report
