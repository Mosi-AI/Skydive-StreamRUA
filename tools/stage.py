"""Render alternate MuJoCo views for the Skydive StreamRUA site from verified controls.

After sourcing tools/env.sh, run "$SIM_PY" tools/stage.py FRESH_DIRECTORY.
The completely separate output directory contains a transparent PNG, a side-by-side
H.264 video (premultiplied RGB | grayscale alpha) per case, and the stage.json and
stage.js indexes. Samples use wall-clock milliseconds since the first active step
and 960 × 768 image coordinates starting at the top left of the color plane.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import av
import cv2
import mujoco as mj
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamrua.audit import FIRST
from streamrua.evidence import Movie, encode
from streamrua.physics import BASKET, JUICE, MILK, TASK, World
from streamrua.replay import require
from tools.traces import TRACE_DIR, load

W, H = 960, 768
CENTER_X = -0.225


class View(NamedTuple):
    azimuth: float
    elevation: float
    span: float
    height: float
    surface: tuple
    stripe: tuple


VIEWS = {
    "D05": View(72, 28, 1.2, 0.25, (0.97, 0.708, 0.465), (0.197, 0.389, 0.73)),
    "D07": View(-84, 30, 1.17, 0.24, (0.90, 0.85, 0.766), (0.059, 0.538, 0.52)),
    "D08": View(-27, 26, 1.315, 0.28, (0.858, 0.89, 0.948), (0.93, 0.523, 0.16)),
}


def slab(scene, z, thickness, hx, hy, radius, color):
    """Add a rounded layer to the display platform in the detached draw list."""
    half = thickness / 2

    def add(x, y, size, kind=mj.mjtGeom.mjGEOM_BOX):
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mj.mjv_initGeom(
            geom,
            kind,
            np.array(size, float),
            np.array([CENTER_X + x, y, z]),
            np.eye(3).ravel(),
            np.array([*color, 1], np.float32),
        )
        geom.specular, geom.shininess = 0.035, 0.3

    add(0, 0, (hx - radius, hy, half))
    for side in (-1, 1):
        add(side * (hx - radius / 2), 0, (radius / 2, hy - radius, half))
        for end in (-1, 1):
            # Recess corner caps by 25 microns so coincident faces never flicker.
            add(
                side * (hx - radius),
                end * (hy - radius),
                (radius, half - 0.000025, 0),
                mj.mjtGeom.mjGEOM_CYLINDER,
            )


def studio(scene, view, bodies):
    """Only the detached MjvScene is restyled. The contact plane remains at z=0."""
    for i in range(scene.ngeom):
        geom = scene.geoms[i]
        if geom.objtype != mj.mjtObj.mjOBJ_GEOM:
            continue
        name = bodies[geom.objid]
        if name in ("world", "floor"):
            geom.pos[2] = -20  # clip room walls and infinite plane
        elif name.endswith("_1_main"):
            geom.emission = 0.11 if name == BASKET + "_main" else 0.33
            geom.specular = 0.075
        elif name.startswith("gripper0_"):
            geom.emission = 0.06
        else:
            geom.specular, geom.shininess = 0.2, 0.22
    slab(scene, -0.012, 0.024, 0.517, 0.392, 0.034, view.surface)
    slab(scene, -0.031, 0.014, 0.517, 0.392, 0.034, (0.13, 0.155, 0.209))
    slab(scene, -0.044, 0.012, 0.514, 0.389, 0.033, view.stripe)
    slab(scene, -0.054, 0.008, 0.507, 0.382, 0.031, (0.079, 0.095, 0.126))
    for flag in ("SKYBOX", "HAZE", "REFLECTION", "FOG", "SHADOW"):
        scene.flags[getattr(mj.mjtRndFlag, "mjRND_" + flag)] = False
    head, key, rim = scene.lights[:3]
    head.ambient[:] = (0.104, 0.124, 0.15)
    head.diffuse[:] = (0.36, 0.37, 0.384)
    head.specular[:] = 0.25
    key.pos[:] = (-0.25, 1.15, 3.1)
    key.dir[:] = np.array([0, -1.15, -2.84]) / np.linalg.norm([0, -1.15, -2.84])
    key.cutoff, key.exponent = 23, 2
    key.diffuse[:] = (0.576, 0.553, 0.495)
    key.specular[:] = 0.4
    rim.pos[:] = (1.4, -2.0, 1.12)
    rim.dir[:] = np.array([-1.62, 2, -0.95]) / np.linalg.norm([-1.62, 2, -0.95])
    rim.cutoff, rim.exponent = 31, 2
    rim.diffuse[:] = (0.255, 0.319, 0.433)
    rim.specular[:] = 0.82


class Camera:
    near, far, distance = 0.3, 6.0, 3.0

    def __init__(self, azimuth, elevation, span, height):
        a, b = np.deg2rad([azimuth, elevation])
        self.forward = np.array(
            [-np.cos(a) * np.cos(b), -np.sin(a) * np.cos(b), -np.sin(b)]
        )
        self.up = np.array([-np.cos(a) * np.sin(b), -np.sin(a) * np.sin(b), np.cos(b)])
        self.right = np.cross(self.forward, self.up)
        self.center = np.array([CENTER_X, 0.0, height])
        self.span = span

    def apply(self, scene):
        for camera in scene.camera:
            camera.forward[:] = self.forward
            camera.up[:] = self.up
            camera.pos[:] = self.center - self.forward * self.distance
            camera.orthographic = True
            camera.frustum_near, camera.frustum_far = self.near, self.far
            camera.frustum_top, camera.frustum_bottom = self.span / 2, -self.span / 2
        scene.lights[0].dir[:] = self.forward
        scene.lights[0].pos[:] = scene.camera[0].pos

    def depth(self, d):
        return d * (self.far - self.near) + (self.near - self.distance)

    def project(self, xyz):
        p = (np.asarray(xyz) - self.center) * (H / self.span)
        return [
            round(float(W / 2 + p @ self.right), 2),
            round(float(H / 2 - p @ self.up), 2),
        ]


def axis(n, pitch):
    return (np.arange(n, dtype=np.float32) + 0.5 - n / 2) * pitch


class Renderer:
    def __init__(self, world, view):
        self.view = view
        model = world.sim.model._model
        self.bodies = [model.body(i).name for i in model.geom_bodyid]
        # Render at 2x for subpixel coverage. No camera or geometry edits in MjModel.
        model.vis.quality.shadowsize = 512
        model.vis.global_.offwidth, model.vis.global_.offheight = 2 * W, 2 * H
        context = world.sim._render_context_offscreen
        context.con.free()
        context._set_mujoco_context_and_buffers()
        self.con = context.con
        self.rect = mj.MjrRect(0, 0, 2 * W, 2 * H)
        self.light_rect = mj.MjrRect(0, 0, W, H)
        self.light_depth = np.empty((H, W), np.float32)
        self.rgb = np.empty((2 * H, 2 * W, 3), np.uint8)
        self.depth = np.empty((2 * H, 2 * W), np.float32)
        self.camera = Camera(*view[:4])
        self.light = Camera(90, 87, 1.34, 0)
        self.maps = self.plane_maps()
        self.scene = None

    def plane_maps(self):
        """Intersect view rays with z=0 and precompute the tabletop-to-light lookup."""
        camera, light = self.camera, self.light
        up, forward = camera.up, camera.forward
        high_y = axis(2 * H, camera.span / (2 * H))[:, None]
        self.plane = -(camera.center[2] + up[2] * high_y) / forward[2]
        x = axis(W, camera.span / H)[None, :]
        y = axis(H, camera.span / H)[:, None]
        t = -(camera.center[2] + up[2] * y) / forward[2]
        dx = x * camera.right[0] + y * up[0] + t * forward[0]
        dy = x * camera.right[1] + y * up[1] + t * forward[1]
        # The light looks almost straight down, tilted 3 degrees toward -Y.
        u = W / 2 - 0.5 - dx * (H / light.span)
        v = H / 2 - 0.5 + light.up[1] * dy * (H / light.span)
        return cv2.convertMaps(u.astype(np.float32), v.astype(np.float32), cv2.CV_16SC2)

    def shadow(self):
        """Project a second MuJoCo depth pass. Taller objects cast softer shadows."""
        light = self.light
        light.apply(self.scene)
        mj.mjr_render(self.light_rect, self.scene, self.con)
        mj.mjr_readPixels(None, self.light_depth, self.light_rect, self.con)
        y = axis(H, light.span / H)[:, None]
        z = y * light.up[2] + light.forward[2] * light.depth(self.light_depth)
        shadow = np.zeros_like(self.light_depth)
        bands = (0.001, 0.034, 0.096, 0.178, 0.365, 0.65, 1.0)
        for lo, hi in itertools.pairwise(bands):
            layer = ((z > lo) & (z <= hi)).astype(np.float32)
            k = 2 * max(1, round((lo + hi) * 0.5 * 0.118 * H / light.span)) + 1
            for _ in range(3):
                layer = cv2.blur(layer, (k, k))
            shadow += layer
        return cv2.remap(shadow, *self.maps, cv2.INTER_LINEAR)

    def draw(self, world):
        self.scene = world.scene(self.scene)
        studio(self.scene, self.view, self.bodies)
        shade = self.shadow()
        self.camera.apply(self.scene)
        mj.mjr_render(self.rect, self.scene, self.con)
        mj.mjr_readPixels(self.rgb, self.depth, self.rect, self.con)
        plane = abs(self.camera.depth(self.depth) - self.plane) < 0.00035

        def down(a):
            return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)

        dim = 1 - 0.56 * np.minimum(1, shade) * down(plane.astype(np.float32))
        rgba = np.empty((H, W, 4), np.uint8)
        rgba[:, :, :3] = np.rint(down(self.rgb) * dim[:, :, None])
        rgba[:, :, 3] = down((self.depth < 0.9999).astype(np.uint8) * 255)
        return rgba[::-1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_video(path, rows):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        require(
            stream.width == W * 2
            and stream.height == H
            and stream.codec.name == "h264",
            "Unexpected packed video format",
        )
        times = [frame.pts * frame.time_base * 1000 for frame in video.decode(video=0)]
    expected = [r["begin_ns"] / 1e6 for r in rows]
    require(
        times == [round(t) for t in expected],
        "Frame count or presentation time mismatch",
    )
    return max(abs(float(t) - u) for t, u in zip(times, expected, strict=True))


def render(label, episode, folder, trace_dir=TRACE_DIR):
    trace = load(label, trace_dir)
    rows, meta = trace["steps"], trace["metadata"]
    require(
        meta["case"] == label
        and meta["scene"] == TASK
        and episode["run"] == trace["run"],
        "Wrong episode",
    )
    times = [[round(r["begin_ns"] / 1e6), r["step"]] for r in rows[FIRST:]]
    require(times == [s[:2] for s in episode["samples"]], "Viewer timeline mismatch")
    video, poster = (folder / f"stage-{label}.{ext}" for ext in ("mp4", "png"))
    require(not video.exists() and not poster.exists(), f"Render exists for {label}")
    samples = []
    chain = hashlib.sha256()
    margins = np.array([W, H, W, H])
    packed = np.empty((H, W * 2, 3), np.uint8)
    view = VIEWS[label]
    with closing(World(stream=True)) as world:
        require(sha(world.bddl) == trace["task_sha256"], "LIBERO task mismatch")
        renderer = Renderer(world, view)
        with closing(Movie(video, size=(W * 2, H))) as movie:
            for i, row in enumerate(rows):
                if i:
                    world.step(row["action"])
                state = world.state()
                for key, value in state.items():
                    require(row[key] == value, f"{label} step {i} mismatch in {key}")
                chain.update(bytes.fromhex(state["state_sha256"]))
                if i < FIRST:
                    continue
                rgba = renderer.draw(world)
                x, y, w, h = cv2.boundingRect(np.ascontiguousarray(rgba[:, :, 3]))
                margins = np.minimum(margins, [x, y, W - x - w, H - y - h])
                require(
                    w > 0 and h > 0 and margins.min() > 0, f"Clipped {label} step {i}"
                )
                if i == FIRST:
                    with poster.open("xb") as file:
                        Image.fromarray(rgba, "RGBa").convert("RGBA").save(file, "PNG")
                packed[:, :W], packed[:, W:] = rgba[:, :, :3], rgba[:, :, 3:]
                movie.push(packed, row["begin_ns"])
                sample = times[i - FIRST].copy()
                for point in (
                    world.ee,
                    world.pos(MILK),
                    world.pos(JUICE),
                    world.pos(BASKET),
                ):
                    sample.extend(renderer.camera.project(point))
                samples.append(sample)
                if len(samples) % 50 == 1:
                    print(
                        label,
                        len(samples),
                        "/",
                        len(times),
                        margins.tolist(),
                        flush=True,
                    )
    if label == "D07":
        from tools.showcase import audio

        spoken = folder / f"voice-{video.name}"
        audio(
            video,
            spoken,
            SimpleNamespace(events=trace["events"], start=rows[FIRST]["begin_ns"]),
        )
        spoken.replace(video)
    error = verify_video(video, rows[FIRST:])
    print(label, len(times), "frames checked, max timing error (ms)", error, flush=True)
    return {
        "run": trace["run"],
        "width": W,
        "height": H,
        "first": FIRST,
        "last": rows[-1]["step"],
        "frames": len(samples),
        "states_verified": len(rows),
        "state_chain_sha256": chain.hexdigest(),
        "max_pts_error_ms": round(error, 6),
        "min_margins_ltrb": margins.tolist(),
        "trace_sha256": sha(trace_dir / (label + ".json.gz")),
        "video_sha256": sha(video),
        "poster_sha256": sha(poster),
        "view": {
            **view._asdict(),
            "center_x": CENTER_X,
            "description": (
                "Alternate orthographic MuJoCo camera with a display platform, "
                "studio lighting and projected shadows. The model saw agentview."
            ),
        },
        "columns": [
            "pts_ms",
            "step",
            "eef_x",
            "eef_y",
            "milk_x",
            "milk_y",
            "juice_x",
            "juice_y",
            "basket_x",
            "basket_y",
        ],
        "samples": samples,
    }


def write_browser_index(folder, result):
    with (folder / "stage.js").open("x", encoding="utf8") as file:
        file.write("window.STAGE=" + encode(result) + ";\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="New directory for renders and metadata"
    )
    parser.add_argument("--data", type=Path, default=ROOT / "docs/data")
    args = parser.parse_args()
    try:
        args.output.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"{args.output} already exists. Choose a new output directory.")
    cv2.setNumThreads(1)
    js = (args.data / "viewer.js").read_text(encoding="utf8")
    episodes = json.loads(js.removeprefix("window.EPISODES=").strip().removesuffix(";"))
    result = {}
    for label in VIEWS:
        result[label] = render(
            label, episodes[label], args.output, args.data / "traces"
        )
        with (args.output / f"{label}.json").open("x", encoding="utf8") as file:
            file.write(encode(result[label]) + "\n")
    with (args.output / "stage.json").open("x", encoding="utf8") as file:
        file.write(encode(result) + "\n")
    write_browser_index(args.output, result)


if __name__ == "__main__":
    main()
