"""Write-only physical telemetry and exact, no-integration pose reconstruction."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ...bench.recorder import hashfile
from .fixture import HZ, JOINT


def _roots():
    return {
        package: Path(importlib.util.find_spec(package).origin).parent
        for package in ("robosuite", "liberopro")
    }


def archive_sim(run_dir, xml):
    """Keep the MJCF and hashes. Never copy meshes, textures or absolute paths."""
    roots = _roots()
    tree = ET.fromstring(xml)
    assets = {}
    for node in tree.iterfind(".//*[@file]"):
        path = Path(os.path.abspath(node.get("file")))
        for package, base in roots.items():
            if path.is_relative_to(base):
                key = (Path(package) / path.relative_to(base)).as_posix()
                if key not in assets:
                    assets[key] = hashfile(path)
                node.set("file", key)
                break
        else:
            raise ValueError("Unexpected MJCF dependency")
    doc = {"xml": ET.tostring(tree, encoding="unicode"), "assets": assets}
    dest = run_dir / "scene.json"
    with dest.open("x", encoding="utf8") as out:
        json.dump(doc, out, sort_keys=True)
    return hashfile(dest)


def load_sim(run_dir):
    import mujoco as mj

    info = json.loads((run_dir / "meta.json").read_text())["info"]
    path = run_dir / "scene.json"
    if hashfile(path) != info["scene_sha256"]:
        raise ValueError("Recorded scene hash mismatch")
    doc = json.loads(path.read_text())
    roots = _roots()
    tree = ET.fromstring(doc["xml"])
    checked = set()
    for node in tree.iterfind(".//*[@file]"):
        key = node.get("file")
        package, *rest = Path(key).parts
        if package not in roots or ".." in rest:
            raise ValueError("Unexpected MJCF dependency")
        physical = roots[package].joinpath(*rest)
        if key not in checked:
            if hashfile(physical) != doc["assets"][key]:
                raise ValueError(f"Asset changed: {key}")
            checked.add(key)
        node.set("file", str(physical))
    if checked != set(doc["assets"]):
        raise ValueError("Recorded scene asset list mismatch")
    model = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    return model, mj.MjData(model)


def digest(*arrays):
    out = hashlib.sha256()
    for values in arrays:
        out.update(np.asarray(values, dtype="<f8", order="C").tobytes())
    return out.hexdigest()


def restore(model, data, state):
    """Load only a recorded state. Forward kinematics must match every geometry."""
    import mujoco as mj

    if digest(state["qpos"]) != state["qpos_sha256"]:
        raise ValueError("Recorded qpos hash mismatch")
    for field in ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "qfrc_applied"):
        dst = getattr(data, field)
        values = np.asarray(state[field], dtype=float)
        if values.shape != dst.shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid recorded {field} vector")
        dst[:] = values
    data.time = state["sim_time"]
    mj.mj_forward(model, data)
    if (
        digest(data.qpos) != state["qpos_sha256"]
        or digest(data.geom_xpos, data.geom_xmat) != state["geometry_sha256"]
    ):
        raise ValueError("Reconstructed geometry differs from recorded sample")


class Recorder:
    """Sample each solver interval on this instance, including genuine contacts."""

    def __init__(self, sim, *, carriage=True):
        self.sim = sim
        self.initial_time = sim.data.time
        self.stride = round(1 / (sim.model.opt.timestep * HZ))
        self.samples = []
        self.fingers = tuple(
            sim.model.geom(f"gripper0_right_finger{i}_pad_collision").id for i in (1, 2)
        )
        self.mat = sim.model.geom("mat").id if carriage else None
        self.slide = sim.model.joint(JOINT).id if carriage else None
        self.props = {
            name: (
                sim.model.body(name + "_main").id,
                {sim.model.geom(n).id for n in sim.rs.get_object(name).contact_geoms},
            )
            for name in sim.rs.objects_dict
        }
        self.name = "step2" if sim.rs.lite_physics else "step"
        self.native = getattr(sim.rs.sim, self.name)
        setattr(sim.rs.sim, self.name, self._substep)

    def close(self):
        setattr(self.sim.rs.sim, self.name, self.native)

    def _substep(self, *args, **kwargs):
        # mj_step2 solves contacts from the interval's start, then integrates
        # qpos to its end. Keep the two timestamps distinct in the evidence.
        before = self.sim.data.time
        result = self.native(*args, **kwargs)
        host_ns = time.monotonic_ns()
        d = self.sim.data
        self.samples.append(
            {
                "host_ns": host_ns,
                "contact_time": float(before),
                "sim_time": float(d.time),
                "joints": d.qpos[self.sim.arm_qpos].tolist(),
                "fingers": d.qpos[self.sim.finger_qpos].tolist(),
                "ctrl": d.ctrl.tolist(),
                "pairs": d.contact.geom.tolist(),
            }
        )
        return result

    def state(self, vector):
        sim = self.sim
        if len(self.samples) != (self.stride if sim.steps else 0):
            raise ValueError("Incomplete substep telemetry")
        d = sim.data
        if abs(d.time - self.initial_time - sim.steps / HZ) > 1e-7:
            raise ValueError("Discontinuous MuJoCo clock")
        pairs = d.contact.geom.tolist()
        objects = {}
        for name, (body, ids) in self.props.items():
            touching = {
                other
                for a, b in pairs
                for geom, other in ((a, b), (b, a))
                if geom in ids
            }
            pose = sim.body(body)
            objects[name] = {
                "pos": pose[:3, 3].tolist(),
                "rotation": pose[:3, :3].tolist(),
                "left_pad": self.fingers[0] in touching,
                "right_pad": self.fingers[1] in touching,
                "touching": sorted(touching),
            }
            if self.mat is not None:
                objects[name]["mat"] = self.mat in touching
        audit = {"objects": objects, "contact_pairs": pairs}
        if self.slide is not None:
            audit["slide_m"] = float(d.qpos[sim.model.jnt_qposadr[self.slide]])
            audit["slide_v"] = float(d.qvel[sim.model.jnt_dofadr[self.slide]])
        samples, self.samples = self.samples, []
        tcp = sim.tcp()
        return {
            "sim_time": float(d.time),
            "action": vector,
            "qpos": d.qpos.tolist(),
            "qvel": d.qvel.tolist(),
            "ctrl": d.ctrl.tolist(),
            "qfrc_applied": d.qfrc_applied.tolist(),
            "mocap_pos": d.mocap_pos.tolist(),
            "mocap_quat": d.mocap_quat.tolist(),
            "qpos_sha256": digest(d.qpos),
            "geometry_sha256": digest(d.geom_xpos, d.geom_xmat),
            "eef": tcp[:3, 3].tolist(),
            "orientation": tcp[:3, :3].tolist(),
            "joints": sim.arm_joints().tolist(),
            "opening_mm": sim.finger_width() * 1000,
            "substeps": samples,
            "audit": audit,
        }
