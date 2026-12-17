"""Offline exposures of recorded rigid transforms. No simulation stepping."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import sapien
from sapien import render

from ...v04.robotwin.environment import capture, projection
from ...v04.robotwin.scene import TABLE
from .feedback import LINKS, read_samples, rows, sample_times, schema
from .layout import FILM
from .scene import Bench, _finish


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
        self.worktop()
        self.film = self.camera(FILM)
        self.bar = self._part(_finish())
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

    def _part(self, mesh):
        entity = sapien.Entity()
        shell = render.RenderBodyComponent()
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
