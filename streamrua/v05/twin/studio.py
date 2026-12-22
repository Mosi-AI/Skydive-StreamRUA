"""Offline exposures of recorded rigid transforms. No simulation stepping."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import sapien
from sapien import render

from ...shared.robotwin.environment import HEAD_ONLY, capture, projection
from ...shared.robotwin.scene import TABLE
from .feedback import LINKS, read_samples, rows, sample_times, schema
from .layout import FILM
from .scene import Bench, _finish

# Hash of the name -> SHA256 map for the original Panda visual GLBs from
# embodiments.zip pinned by tools/setup_robotwin.sh. A head-only capture has
# no live high-resolution observer, so this check belongs to the reshoot.
PANDA_VISUALS_SHA256 = "9c2306fba2359cf86faf6150424e3349b31a8aaba05f4b6b7e5b3c09767ae191"


def mesh_path(link):
    folder = Path(os.environ["ROBOTWIN_SOURCE"]) / "assets/embodiments/franka-panda"
    name = "finger" if link.endswith("finger") else link.removeprefix("panda_")
    return folder / f"franka_description/meshes/visual/{name}.glb"


def assets():
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in {mesh_path(link) for link in LINKS}
    }


class Exposure(Bench):
    """Same static set, lights and optical projection. No robot or dynamics.

    Moving geometry consists exclusively of render components. The original
    RoboTwin GLBs replace the decimated arm meshes used on the D435 feed.
    """

    def __init__(self):
        self.random_light = False
        self.render_freq = 0
        self.setup_scene()
        self.create_table_and_wall([0, 0], TABLE)
        self._set_dressing()
        self.film = self.camera(FILM)
        self.links = []
        for _ in range(2):
            arm = []
            for link in LINKS:
                mesh = render.RenderShapeTriangleMesh(str(mesh_path(link)), np.ones(3))
                # Local visual origin in the pinned Panda URDF.
                if link == "panda_rightfinger":
                    mesh.local_pose = sapien.Pose([0, 0, 0], [0, 0, 0, 1])
                arm.append(self._part(mesh))
            self.links.append(arm)

    def _set_dressing(self):
        self.worktop()
        self.bar = self._part(_finish())

    def _part(self, *meshes):
        entity = sapien.Entity()
        shell = render.RenderBodyComponent()
        for mesh in meshes:
            shell.attach(mesh)
        entity.add_component(shell)
        self.scene.add_entity(entity)
        return entity

    @staticmethod
    def _set(entity, row):
        pose = sapien.Pose(row[:3], row[3:])
        entity.pose = pose
        actual = entity.pose
        if not (
            np.array_equal(actual.p, row[:3])
            and np.allclose(actual.q, row[3:], atol=3e-7, rtol=0)
        ):
            raise ValueError("Render transform does not match recorded body")

    def expose(self, sample):
        self._set(self.bar, sample["bar"])
        return self._capture(sample)

    def _capture(self, sample):
        for arm, group in zip(self.links, sample["links"], strict=True):
            for link, row in zip(arm, group, strict=True):
                self._set(link, row)
        return capture(self.scene, self.film)


def render_samples(run_dir, samples):
    from .provenance import check_links

    controls = rows(run_dir / "states.jsonl")
    stamps = sample_times(run_dir, controls)
    measured = read_samples(run_dir, controls)
    check_links(measured)
    info = json.loads((run_dir / "meta.json").read_text())["info"]
    if not (
        info["joint_feedback"] == schema()
        and info["studio_meshes_sha256"] == assets()
        and info["film_size"] == list(FILM)
        and len(stamps) == len(measured)
    ):
        raise ValueError("Studio configuration differs from capture")
    if any(type(idx) is not int or idx < 0 or idx >= len(measured) for idx in samples):
        raise ValueError("Unknown physical sample")
    studio = Exposure()
    try:
        if not np.allclose(
            projection(studio.film, TABLE),
            info["film_projection_from_table_m"],
            rtol=0,
            atol=0.001,
        ):
            raise ValueError("Unexpected camera projection")
        for idx in samples:
            yield idx, studio.expose(measured[idx])
    finally:
        studio.close_env()


def _subject(schema, samples):
    """Frame the union of moving props. Smooth only the camera's aim point."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    cloud = []
    for pose, points in zip(samples["body"][0], schema["hulls_m"], strict=True):
        if points:
            r = Rotation.from_quat(np.roll(pose[3:], -1))
            cloud.append(r.apply(points) + pose[:3])
    cloud = np.vstack(cloud)
    center = (cloud.min(axis=0) + cloud.max(axis=0)) / 2
    diameter = 2 * np.linalg.norm(cloud - center, axis=1).max()
    poses = samples["body"][:, 0]
    frames = Rotation.from_quat(np.roll(poses[:, 3:], -1, axis=-1))
    offset = frames[0].inv().apply(center - poses[0, :3])
    targets = frames.apply(offset) + poses[:, :3]
    targets = gaussian_filter1d(targets, schema["hz"] * 0.15, axis=0, mode="nearest")
    # Prefer an oblique broadside so elongated forms read at full length.
    _, axes = np.linalg.eigh(np.cov(cloud[:, :2], rowvar=False))
    angle = np.arccos(np.clip(abs(axes[0, 1]), 0, 1))
    return targets, diameter, 0.27 + 0.58 * angle


class NativeExposure(Exposure):
    """Film from the stored link transforms, never load a task or step PhysX."""

    def __init__(self, layout, schema, samples, view):
        self.layout = layout
        self.names = schema["bodies"]
        self.view = view
        if view == "body":
            # The complete take determines the orbit, even for sharded renders.
            # No object pose or decision is needed to frame the workstation.
            self.last_sample = max(1, len(samples) - 1)
        elif view != "wide":
            self.targets, self.diameter, self.angle = _subject(schema, samples)
        super().__init__()

    def setup_scene(self):
        from envs._base_task import Base_Task

        Base_Task.setup_scene(
            self, shadow=False, ambient_light=[0.24, 0.27, 0.32],
            direction_lights=[],
            point_lights=[
                [[0.1, -0.604, 1.43], [0.39, 0.44, 0.52]],
                [[-0.54, 0.225, 1.32], [0.25, 0.24, 0.22]],
            ],
        )
        render.set_camera_shader_dir("default")
        # SAPIEN's default shader supports one shadow-casting directional
        # source. The warm key, cool rim and fill affect only this observer.
        self.scene.add_directional_light(
            [-0.52, -0.37, -1], [1.22, 1.1, 0.96],
            shadow=True, position=[0, -0.05, 0.91], shadow_scale=0.57,
            shadow_map_size=2048,
        )
        self.scene.add_directional_light(
            [0.50, 0.49, -1], [0.30, 0.36, 0.41], shadow=False
        )

    def camera(self, size):
        if self.view in ("wide", "body"):
            return super().camera(size)
        if self.view == "top":
            elevation = np.deg2rad(79)
            span, angle = max(0.285, 1.5 * self.diameter), 0.10
        elif self.view == "front":
            # Grazing, head-on sightline below the two wrist housings.
            elevation = np.deg2rad(1)
            span, angle = max(0.216, 1.22 * self.diameter), 0.0
        elif self.view == "side":
            elevation = np.deg2rad(16)
            span, angle = max(0.25, 1.42 * self.diameter), 1.01
        else:
            elevation = np.deg2rad(37)
            span, angle = max(0.216, 1.22 * self.diameter), self.angle
        radius = 0.76
        fov = 2 * np.arctan(span / (2 * radius))
        forward = -np.array([
            np.sin(angle) * np.cos(elevation),
            np.cos(angle) * np.cos(elevation),
            np.sin(elevation),
        ])
        left = np.cross([0, 0, 1], forward)
        left /= np.linalg.norm(left)
        self.matrix = np.eye(4)
        self.matrix[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
        self.offset = -radius * forward + 0.065 * span * self.matrix[:3, 2]
        return self.scene.add_camera("studio", *size, fov, 0.02, 4.0)

    def _set_dressing(self):
        from xml.etree import ElementTree

        from scipy.spatial.transform import Rotation

        self.background()
        for entity in self.scene.get_entities():
            color = {
                "mount": (0.115, 0.166, 0.214),
                "mount finish": (0.06, 0.09, 0.13),
                "backdrop": (0.066, 0.094, 0.134),
            }.get(entity.name)
            if color:
                for shape in entity.find_component_by_type(render.RenderBodyComponent).render_shapes:
                    shape.material.base_color = [*color, 1]
                    shape.material.roughness = 0.7
        folder = Path(os.environ["ROBOTWIN_SOURCE"]) / "assets/objects" / self.layout.folder
        source = folder / "mobility.urdf"
        self.bodies = []
        if not source.exists():
            suffix = self.layout.model
            metadata = json.loads((folder / f"model_data{suffix}.json").read_bytes())
            mesh = render.RenderShapeTriangleMesh(
                str(folder / "visual" / f"base{suffix}.glb"), np.array(metadata["scale"])
            )
            self.bodies.append(self._part(mesh))
            return
        scale = json.loads((folder / "model_data.json").read_bytes())["scale"]
        definitions = {n.get("name"): n for n in ElementTree.parse(source).findall("link")}
        for name in self.names:
            meshes = []
            for visual in definitions[name].findall("visual"):
                spec = visual.find("geometry/mesh")
                factors = scale * np.fromstring(spec.get("scale", "1 1 1"), sep=" ")
                mesh = render.RenderShapeTriangleMesh(str(folder / spec.get("filename")), factors)
                origin = visual.find("origin")
                if origin is not None:
                    p = scale * np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    q = np.roll(Rotation.from_euler("xyz", rpy).as_quat(), 1)
                    mesh.local_pose = sapien.Pose(p, q)
                meshes.append(mesh)
            self.bodies.append(self._part(*meshes) if meshes else None)

    def expose(self, sample, index):
        if self.view == "body":
            angle = -0.19 * np.cos(np.pi * index / self.last_sample)
            eye = np.array([1.8 * np.sin(angle), 1.8 * np.cos(angle) - 0.28, 1.64])
            forward = [0.0, -0.28, 1.01] - eye
            forward /= np.linalg.norm(forward)
            left = np.cross([0, 0, 1], forward)
            left /= np.linalg.norm(left)
            pose = np.eye(4)
            pose[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
            pose[:3, 3] = eye
            self.film.entity.set_pose(sapien.Pose(pose))
        elif self.view != "wide":
            self.matrix[:3, 3] = self.targets[index] + self.offset
            self.film.entity.set_pose(sapien.Pose(self.matrix))
        for body, pose in zip(self.bodies, sample["body"], strict=True):
            if body is not None:
                self._set(body, pose)
        return self._capture(sample)


def _verify_assets(info, state, layout):
    from .telemetry import asset_digests

    records = (info, state)
    objects = asset_digests(layout)
    if not objects or any(row.get("object_assets_sha256") != objects for row in records):
        raise ValueError("Assets differ from the recorded scene")

    if any("capture_protocol" in row for row in records):
        # Do not let a partially edited legacy log waive its recorded checks.
        if (
            any(row.get("capture_protocol") != HEAD_ONLY for row in records)
            or any("studio_meshes_sha256" in row for row in records)
            or "film_projection_from_table_m" in info or "film_size" in info
            or "film_tcp_px" in state or "right_film_tcp_px" in state
        ):
            raise ValueError("Inconsistent RoboTwin capture protocol")
        mesh_map = json.dumps(assets(), sort_keys=True).encode()
        if hashlib.sha256(mesh_map).hexdigest() != PANDA_VISUALS_SHA256:
            raise ValueError("Unexpected offline Panda visual meshes")
    else:
        meshes = assets()
        if not meshes or any(row.get("studio_meshes_sha256") != meshes for row in records):
            raise ValueError("Studio meshes differ from the recorded scene")


def native_frames(root, indices, view):
    from .provenance import check_links
    from .release import LAYOUTS
    from .telemetry import read

    if view not in ("wide", "close", "side", "top", "front", "body"):
        raise ValueError("Unknown RoboTwin observer view")
    controls, _, samples = read(root)
    check_links(samples)
    state = controls[0]["state"]
    schema = state["instrument"]
    layout = next(
        l for l in LAYOUTS.values()
        if l.folder == schema["layout"]["folder"] and l.model == schema["layout"]["model"]
    )
    info = json.loads((root / "meta.json").read_text())["info"]
    _verify_assets(info, state, layout)
    if any(type(i) is not int or not 0 <= i < len(samples) for i in indices):
        raise ValueError("Unknown physical sample")
    studio = NativeExposure(layout, schema, samples, view)
    try:
        for i in indices:
            yield i, studio.expose(samples[i], i)
    finally:
        studio.close_env()
