"""Original tabletop and lights, replaying exact samples without a reset or step."""

from __future__ import annotations

import json

import numpy as np
import sapien

from ...shared.robotwin.dual_env import DualTable
from ...shared.robotwin.environment import capture, projection
from ...shared.robotwin.feedback import BODIES
from ...shared.robotwin.scene import TABLE, SortingTable
from .feedback import LINKS, rows, sample_times
from .layout import FILM
from .provenance import check_links
from .samples import read, schema
from .showcase import SEEDS
from .studio import Exposure, assets, mesh_path


def render_samples(root, samples):
    info = json.loads((root / "meta.json").read_text())["info"]
    key = info["task_id"]
    if not (
        key in SEEDS
        and info["seed"] == SEEDS[key]
        and info["joint_feedback"] == schema()
        and info["studio_meshes_sha256"] == assets()
        and info["film_size"] == list(FILM)
    ):
        raise ValueError("Unexpected recorded geometry or assets")
    controls = rows(root / "states.jsonl")
    measured = read(root, controls, sample_times(root, controls))
    check_links(measured)
    if any(type(i) is not int or not 0 <= i < len(measured) for i in samples):
        raise ValueError("Unknown physical sample")
    table = DualTable if key == "team" else SortingTable

    class Set(table):
        def __init__(self):
            # No task initialization, robot construction, settling or integration.
            self.layout_seed = SEEDS[key]
            self.random_light = False
            self.render_freq = 0
            self.table_z_bias = 0.0
            self.setup_scene()
            self.create_table_and_wall([0, 0], TABLE)
            self.load_actors()
            self.film = self.camera(FILM)
            for entity in self.pieces.values():
                rigid = entity.find_component_by_type(
                    sapien.physx.PhysxRigidDynamicComponent
                )
                entity.remove_component(rigid)
            self.links = []
            for _ in range(2):
                arm = []
                for name in LINKS:
                    mesh = sapien.render.RenderShapeTriangleMesh(
                        str(mesh_path(name)), np.ones(3)
                    )
                    if name == "panda_rightfinger":
                        mesh.local_pose = sapien.Pose([0, 0, 0], [0, 0, 0, 1])
                    arm.append(Exposure._part(self, mesh))
                self.links.append(arm)

    studio = Set()
    try:
        for side, entity in studio.bins.items():
            center = controls[0]["state"]["bins"][side]["center_xy_m"]
            if not np.array_equal(entity.pose.p[:2], center):
                raise ValueError("Static fixture differs from the record")
        if not np.allclose(
            projection(studio.film, TABLE),
            info["film_projection_from_table_m"],
            rtol=0,
            atol=0.001,
        ):
            raise ValueError("Spectator optics differ from the capture")
        for i in samples:
            frame = measured[i]
            for name, pose in zip(BODIES, frame["body"], strict=True):
                Exposure._set(studio.pieces[name], pose)
            for arm, group in zip(studio.links, frame["links"], strict=True):
                for entity, pose in zip(arm, group, strict=True):
                    Exposure._set(entity, pose)
            yield i, capture(studio.scene, studio.film)
    finally:
        studio.close_env()
