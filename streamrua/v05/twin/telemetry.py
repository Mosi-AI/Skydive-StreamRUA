"""Write-only RoboTwin instrumentation and standalone, checked offline decoding."""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .feedback import ARMS, FILE, HZ, LINKS, SUBSTEPS, rows, sample_times
from .samples import DTYPE, JOINTS, Recorder


def asset_digests(layout):
    folder = Path(os.environ["ROBOTWIN_SOURCE"]) / "assets/objects" / layout.folder
    return {
        str(f.relative_to(folder)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(folder.rglob("*"))
        if f.suffix.lower() in {".urdf", ".obj", ".mtl", ".glb", ".png", ".jpg", ".json"}
    }


def dtype(bodies, dof):
    return np.dtype(
        [
            *DTYPE.descr[:-1],
            ("body", "<f4", (bodies, 7)),
            ("velocity", "<f4", (bodies, 6)),
            ("object_q", "<f4", (dof,)),
            ("object_qd", "<f4", (dof,)),
            ("qf", "<f4", (2, 9)),
            ("wrench", "<f4", (2, 2, 6)),
            ("pad_velocity", "<f4", (2, 2, 3)),
            ("pad_accel", "<f4", (2, 2, 3)),
            ("impulse", "<f8", (bodies, 6, 3)),
            ("magnitude", "<f8", (bodies, 6)),
            ("points", "<u2", (bodies, 6)),
            ("impact", "<f8", (4,)),
        ]
    )


def _shape_vertices(body):
    """Support hull for independent exact clearance checks after a run."""
    from scipy.spatial import ConvexHull

    points = []
    for shape in body.get_collision_shapes():
        xyz = shape.vertices * shape.scale
        matrix = shape.local_pose.to_transformation_matrix()
        points.append(xyz @ matrix[:3, :3].T + matrix[:3, 3])
    if not points:
        return []
    points = np.vstack(points)
    return points[ConvexHull(points).vertices].tolist()


def _markers(asset):
    out = {}
    for kind in ("contact", "functional"):
        group = []
        for marker in asset.config.get(asset.POINTS[kind], []) or []:
            ref = marker if isinstance(marker, dict) else {"matrix": marker, "base": "body"}
            if ref["matrix"] is not None:
                point = np.asarray(ref["matrix"])[:3, 3] * asset.config["scale"]
                group.append([ref["base"], point.tolist()])
        out[kind] = group
    return out


class Instrument(Recorder):
    def __init__(self, task, root):
        import _streamrua_wrench
        import sapien

        self.scene = task.scene
        self.art = task.articulation
        self.table = task.table
        self.solids = list(task.solids.values())
        self.dynamic = {body: i for i, body in enumerate(task.pieces.values())}
        self.robot, self.pads = {}, {}
        self.read = _streamrua_wrench.read
        fingers = []
        for i, side in enumerate(ARMS):
            arm = getattr(task.robot, side + "_entity")
            self.robot.update({link.entity: i for link in arm.get_links()})
            group = [arm.find_link_by_name(name) for name in LINKS[-2:]]
            self.pads.update({p.entity: 2 * i + j for j, p in enumerate(group)})
            fingers.append(group)
        dof = len(self.art.qpos) if self.art is not None else 0
        fields = dtype(len(self.solids), dof)
        self.schema = {
            "schema": "twin.asset.1",
            "layout": asdict(task.layout),
            "file": FILE,
            "hz": HZ,
            "bytes_per_sample": fields.itemsize,
            "fields": [[k, t, list(d)] for k, t, d in fields.descr],
            "arms": list(ARMS),
            "links": list(LINKS),
            "joints": list(JOINTS),
            "bodies": list(task.solids),
            "body_mass_kg": [float(b.mass) for b in self.solids],
            "hulls_m": [_shape_vertices(b) for b in self.solids],
            "table_z_m": float(task.table.pose.p[2]),
            "object_dof": dof,
            "references_m": _markers(task.asset),
            "pad_mass_kg": [[float(p.mass) for p in arm] for arm in fingers],
            "pad_damping": [[float(p.linear_damping) for p in arm] for arm in fingers],
            "gravity": sapien.physx.get_scene_config().gravity.tolist(),
            "poses": "world XYZ m and quaternion WXYZ, velocity world m/s and rad/s",
            "joints_units": "7 rad then 2 m, velocities /s, qf applied N m then N",
            "wrench": "PhysX incoming pad joint force and torque, world XYZ N then N m",
            "pad_accel": "world acceleration at each pad COM, m/s^2",
            "impulse": "normal Ns on body by L0,L1,R0,R1,table,others; internal excluded",
            "impact": "Ns body/non-pad, arm-arm, arm-self, arm-fixture",
            "clock": "host monotonic_ns at reset and physics-clock.jsonl after solver steps",
            "reset_ns": time.monotonic_ns(),
        }
        super().__init__(task, root, bodies=task.pieces, dtype=fields)

    def _instrument(self, row):
        for i, (arm, _, links) in enumerate(self.arms):
            row["qf"][i] = arm.qf
            wrenches = self.read(arm, [f.index for f in links[-2:]])
            for j, finger in enumerate(links[-2:]):
                reading = wrenches[finger.index]
                row["wrench"][i, j] = reading[:6]
                row["pad_accel"][i, j] = reading[6:]
                row["pad_velocity"][i, j] = finger.linear_velocity
        for v, body in zip(row["velocity"], self.solids, strict=True):
            v[:3], v[3:] = body.linear_velocity, body.angular_velocity
        if self.art is not None:
            row["object_q"] = self.art.qpos
            row["object_qd"] = self.art.qvel
        self._contacts(row)

    def _contacts(self, row):
        for name in ("impulse", "magnitude", "points", "impact"):
            row[name].fill(0)
        for contact in self.scene.get_contacts():
            a, b = (c.entity for c in contact.bodies)
            if a in self.dynamic and b in self.dynamic:
                continue
            impulses = [point.impulse for point in contact.points]
            if not impulses:
                continue
            magnitude = sum(float(np.linalg.norm(v)) for v in impulses)
            if a in self.dynamic or b in self.dynamic:
                sign = 1
                if b in self.dynamic:
                    a, b, sign = b, a, -1
                i = self.dynamic[a]
                j = self.pads.get(b, 4 if b == self.table else 5)
                row["impulse"][i, j] += sign * np.sum(impulses, axis=0)
                row["magnitude"][i, j] += magnitude
                row["points"][i, j] += len(impulses)
                if j != 5:
                    continue
                category = 0
            elif a in self.robot and b in self.robot:
                if a in self.pads and b in self.pads and self.robot[a] == self.robot[b]:
                    continue  # Expected pad-to-pad contact at the jaw stop.
                category = 2 if self.robot[a] == self.robot[b] else 1
            elif a in self.robot or b in self.robot:
                category = 3
            else:
                continue
            row["impact"][category] += magnitude


def clock(root, controls=None):
    if controls is None:
        controls = rows(root / "states.jsonl")
    times = sample_times(root, controls)
    initial = controls[0]["state"]["instrument"]["reset_ns"]
    if not (type(initial) is int and 0 < initial <= times[0]):
        raise ValueError("Invalid settled reset timestamp")
    times[0] = initial
    return times


def read(root):
    """Fail closed on missing samples, discontinuity or a changed solver block."""
    controls = rows(root / "states.jsonl")
    times = clock(root, controls)
    schema = controls[0]["state"]["instrument"]
    data_type = dtype(len(schema["bodies"]), schema["object_dof"])
    path = root / FILE
    if (
        schema["schema"] != "twin.asset.1"
        or schema["hz"] != HZ
        or schema["fields"] != [[k, t, list(d)] for k, t, d in data_type.descr]
        or path.stat().st_size != len(times) * data_type.itemsize
    ):
        raise ValueError("Incomplete or incompatible solver recording")
    data = np.memmap(path, dtype=data_type, mode="r", shape=(len(times),))
    if any(not np.isfinite(data[name]).all() for name in data.dtype.names):
        raise ValueError("Invalid physical measurement")
    for name in ("links", "body"):
        if not np.allclose(np.linalg.norm(data[name][..., 3:], axis=-1), 1, atol=2e-6, rtol=0):
            raise ValueError("Invalid recorded rotation")
    for step, control in enumerate(controls):
        state = control["state"]
        idx = step * SUBSTEPS
        block = data[max(0, idx - SUBSTEPS + 1) : idx + 1]
        if (
            state["physics_steps"] != idx
            or state["sim_time"] != idx / HZ
            or state["solver_sha256"] != hashlib.sha256(block.tobytes()).hexdigest()
            or not np.array_equal(data["q"][idx], [state["qpos"], state["right_qpos"]])
            or not np.array_equal(data["qd"][idx], [state["qvel"], state["right_qvel"]])
        ):
            raise ValueError(f"Inconsistent solver interval at step {step}")
    return controls, np.asarray(times, dtype=np.int64), data
