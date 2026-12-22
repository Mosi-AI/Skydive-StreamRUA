"""Display-only lighting rig. It has no access to the controller or prompt."""

from __future__ import annotations

import json
import os
from copy import copy
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Dolly:
    """Offline camera move between two named views on the recorded host clock."""

    source: str
    target: str
    begin_ns: int
    end_ns: int
    initial_fovy: float = 34
    final_fovy: float = 34

    def __post_init__(self):
        if not (
            0 <= self.begin_ns < self.end_ns
            and 15 <= self.initial_fovy <= 70
            and 15 <= self.final_fovy <= 70
        ):
            raise ValueError("Invalid camera move bounds")

    def fraction(self, ns):
        t = min(1.0, max(0.0, (ns - self.begin_ns) / (self.end_ns - self.begin_ns)))
        return t * t * (3 - 2 * t)


def _stabilize(points):
    """Smooth the camera only within moving intervals. Pin both ends and stops."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Invalid camera tracking measurements")
    moving = np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.00015
    # Freeze the framing during submillimetric encoder jitter at rest.
    anchor = np.maximum.accumulate(np.where(np.r_[True, moving], np.arange(len(p)), 0))
    p = p[anchor]
    out = p.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, moving, False]))
    for begin, end in edges.reshape(-1, 2):
        for i in range(begin + 1, end):
            n = min(i - begin, end - i, 3)
            weights = (n + 1) - np.abs(np.arange(-n, n + 1))
            out[i] = weights @ p[i - n : i + n + 1] / weights.sum()
    return out


class Shot:
    """A deterministic offline camera. Poses depend on the source clock, never on seek order."""

    def __init__(self, root, info, lenses, view):
        self.move = view if isinstance(view, Dolly) else None
        names = (view.source, view.target) if self.move else (view,)
        if any(k not in lenses for k in names):
            raise ValueError("Unknown LIBERO observer view")
        self.lenses = [lenses[k] for k in names]
        self.openings = [1 / 7.1 if k == "macro" else 0 for k in names]
        self.track = None
        if "follow" not in names and self.move is None:
            return
        self.hz = info["hz"]
        times, points = [], []
        with (root / "states.jsonl").open() as lines:
            for step, line in enumerate(lines):
                row = json.loads(line)
                if row["step"] != step:
                    raise ValueError("Noncontiguous camera source")
                if step == 0:
                    self.t0 = row["state"]["sim_time"]
                times.append(row["end"])
                if "follow" in names:
                    points.append(row["state"]["eef"])
        if points:
            self.track = _stabilize(points)
        if self.move:
            self.clock, self.rate = times, self.hz
            if "integration" in info:
                from .trace import checkpoint_map

                self.clock = checkpoint_map(root, info)["host_ns"]
                self.rate = info["joint_trace_hz"]

    def _fraction(self, data):
        index = round((data.time - self.t0) * self.rate)
        return self.move.fraction(int(self.clock[index]))

    def relative_aperture(self, data):
        """The iris opens with the dolly. Fixed lenses require no timeline."""
        start, end = self.openings[0], self.openings[-1]
        return start if start == end else start + (end - start) * self._fraction(data)

    def pose(self, data, origin):
        """Interpolate camera parameters only. The scene is the exact restored state."""
        aim = None
        if self.track is not None:
            u = min(len(self.track) - 1, max(0, (data.time - self.t0) * self.hz))
            k = int(u)
            center = (1 - u + k) * self.track[k] + (u - k) * self.track[min(k + 1, len(self.track) - 1)]
            base = data.body("robot0_base")
            aim = base.xpos + base.xmat.reshape(3, 3) @ center
            aim[2] = max(aim[2] - 0.02, origin[2] + 0.09)
        poses = [
            np.array((a, b, d, *(aim if target is None else origin + target)))
            for a, b, d, target in self.lenses
        ]
        if not self.move:
            return poses[0], 34
        fraction = self._fraction(data)
        fovy = (1 - fraction) * self.move.initial_fovy + fraction * self.move.final_fovy
        return (1 - fraction) * poses[0] + fraction * poses[1], fovy


def _defocus(pixels, depth, distance, fovy, opening):
    """Thin-lens approximation using the observer's own metric depth buffer."""
    import cv2

    if depth.shape != pixels.shape[:2] or not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("Invalid observer depth")
    # 36 mm sensor cropped to 16:9. The focus ring stays a fixed fraction of
    # the camera's look-at distance. No segmentation or subject tracking.
    sensor = 0.02025
    focal = sensor / (2 * np.tan(np.deg2rad(fovy / 2)))
    focus = 0.88 * distance
    scale = 1080 * focal**2 * opening / (2 * sensor * (focus - focal))
    # Ignore subpixel confusion circles, measured here at a 1080-line output.
    radius = np.maximum(0, np.abs(1 - focus / depth) * scale - 0.7).astype(np.float32)
    light = cv2.LUT(pixels, np.arange(256, dtype=np.float32) ** 2)
    out = light
    for low, high in ((0, 1.8), (1.8, 5.4)):
        # Normalize each blur within its depth layer to protect sharp edges.
        mix = np.clip((radius - low) / (high - low), 0, 1)
        mask = (radius > low).astype(np.float32)
        sigma = high * 0.48 * len(depth) / 1080
        weight = np.maximum(cv2.GaussianBlur(mask, (0, 0), sigma), 1e-5)
        weighted = cv2.multiply(light, cv2.merge((mask, mask, mask)))
        field = cv2.GaussianBlur(weighted, (0, 0), sigma)
        layer = cv2.divide(field, cv2.merge((weight, weight, weight)))
        out = cv2.blendLinear(out, layer, 1 - mix, mix)
    return cv2.convertScaleAbs(cv2.sqrt(out))


def _softbox():
    # Four sample positions on the key light soften penumbrae. The remaining
    # lights and the headlight use the four other fixed-function OpenGL slots.
    center = np.array((0.44, -0.62, 1.89))
    diffuse = np.array((0.365, 0.325, 0.282)) / 4
    specular = np.array((0.089, 0.08, 0.064)) / 4
    keys = tuple(
        (center + np.array((u, v, 0)) * 0.008, diffuse, specular, 34, 1.5)
        for u, v in ((-1, -0.33), (0.33, -1), (1, 0.33), (-0.33, 1))
    )
    return (
        *keys,
        ((1.18, -0.31, 0.82), (0.235, 0.224, 0.211), (0.052, 0.049, 0.041), 56, 2),
        ((-0.38, -1.6, 0.76), (0.11, 0.142, 0.18), (0.078, 0.105, 0.142), 42, 1),
        ((-1.22, 0.61, 1.27), (0.094, 0.125, 0.166), (0.178, 0.193, 0.219), 45, 1),
    )


class Observer:
    """A three-quarter fixed lens on a separate copy of the MuJoCo model."""

    # World-space position, diffuse, specular, spotlight cutoff and exponent.
    fixtures = (
        ((0.34, -0.515, 1.76), (0.454, 0.39, 0.326), (0.13, 0.108, 0.08), 39, 2),
        ((1.18, -0.36, 0.72), (0.398, 0.38, 0.36), (0.06, 0.059, 0.046), 53, 2),
        ((-0.36, -1.6, 0.56), (0.16, 0.21, 0.268), (0.084, 0.104, 0.174), 46, 1),
        ((-1.22, 0.66, 0.91), (0.12, 0.155, 0.194), (0.084, 0.10, 0.126), 46, 1),
    )

    def __init__(self, model, *, width=1920, height=1080, lens=None, plane_z=0.0):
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
        self.shot = lens if isinstance(lens, Shot) else None
        if self.shot:
            self.fixtures = _softbox()
            if os.environ.get("MUJOCO_GL") == "egl":
                model.vis.quality.offsamples = 8
                model.vis.quality.shadowsize = 8192
            model.vis.headlight.ambient[:] = (0.253, 0.261, 0.273)
            model.vis.headlight.diffuse[:] = (0.112, 0.105, 0.10)
            model.vis.headlight.specular[:] = (0.013, 0.014, 0.015)
            # Fixed, scene-independent camera response. Keep headroom at both ends.
            self.curve = np.interp(
                np.arange(256),
                [0, 12, 45, 90, 135, 195, 230, 255],
                [8, 20, 54, 103, 149, 208, 231, 245],
            ).round().astype(np.uint8)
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
        self.origin = np.array((0, 0, plane_z))
        self.camera = mj.MjvCamera()
        if not self.shot:
            self.camera.azimuth = 122
            self.camera.elevation = -21.2
            self.camera.distance = 1.785
            self.camera.lookat[:] = self.origin + np.array((-0.154, -0.056, 0.252))
        self.options = mj.MjvOption()
        self.options.geomgroup[0] = 0
        self.options.sitegroup[:] = 0
        self.renderer = mj.Renderer(model, width=width, height=height)

    def draw(self, data) -> Image.Image:
        import mujoco as mj

        if self.shot:
            pose, fovy = self.shot.pose(data, self.origin)
            self.camera.azimuth, self.camera.elevation, self.camera.distance = pose[:3]
            self.camera.lookat[:] = pose[3:]
            self.model.vis.global_.fovy = fovy
        self.renderer.update_scene(data, camera=self.camera, scene_option=self.options)
        scene = self.renderer.scene
        if not scene.lights[0].headlight:
            raise RuntimeError("Expected a MuJoCo headlight")
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
        scene.nlight = 1 + len(self.fixtures)
        for i, (pos, color, specular, cutoff, exponent) in enumerate(self.fixtures, 1):
            light = scene.lights[i]
            light.pos[:] = self.origin + pos
            axis = np.array([-0.105, -0.03, 0.08]) - pos
            light.dir[:] = axis / np.linalg.norm(axis)
            light.directional = False
            light.headlight = False
            light.castshadow = i <= (4 if self.shot else 1)
            light.cutoff = cutoff
            light.exponent = exponent
            light.attenuation[:] = (1, 0, 0)
            light.ambient[:] = 0
            light.diffuse[:] = color
            light.specular[:] = specular
        pixels = self.renderer.render()
        if self.shot:
            import cv2

            pixels = cv2.LUT(pixels, self.curve)
            opening = self.shot.relative_aperture(data)
            if opening:
                # Same scene and sample, no physics advancement between passes.
                self.renderer.enable_depth_rendering()
                try:
                    depth = self.renderer.render()
                finally:
                    self.renderer.disable_depth_rendering()
                pixels = _defocus(pixels, depth, self.camera.distance, fovy, opening)
        return Image.fromarray(pixels)

    def close(self) -> None:
        self.renderer.close()
