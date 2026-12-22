"""Native PhysX instrumentation and pose-only rendering for ARX X5.

All rigid, robot link and contact positions are world metres. Orientations
are WXYZ. Velocity is COM linear followed by world angular velocity. Only
anonymous pad readings and measured encoder channels leave the audit path.
"""

from __future__ import annotations

import math
import time

import numpy as np

from tools.v05.dojo import server


def _wxyz(pose):
    return [*pose[:3], pose[6], *pose[3:6]]


def _vector(values):
    # Iterating a pybind carb.Float3 raises an exception at index three.
    # Bounded indexing avoids this cost at every PhysX manifold point.
    return [float(values[i]) for i in range(len(values))]


class Solver:
    """Sample every completed physics substep, including holds and pauses."""

    def __init__(self, env):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools

        self.env = env
        self.offset = int(env.sim.unwrapped.common_step_counter)
        self.report = get_physx_simulation_interface().get_contact_report
        self.to_path = PhysicsSchemaTools.intToSdfPath
        self.samples = []
        self.alias = {}
        self.names = {}
        self.pads = {}
        self.gripper = {}
        self.arms = {}
        self.bodies = {}
        self.layout = {}
        self.links = {}
        self.clock = self.offset
        scene = env.scene_manager.layout_manager
        views = server._rigid_views(env)
        for kind in ("Rigid", "Geometry"):
            for record in scene.get_layout_records(0, kind):
                name = record["inst_name"]
                label = record.get("label") or name
                if label in self.layout:
                    raise ValueError("Ambiguous scene label")
                root = scene.get_scene_object(0, name)._prim_path
                self.names[str(root)] = label
                pos, rot = scene.get_instance_pose(0, inst_name=name)
                spec = {"instance": name, "kind": kind, "pose": _vector([*pos, *rot])}
                if kind == "Rigid":
                    view = self.bodies[label] = views[name]
                    spec.update(
                        com_local=view.get_coms()[0, :3].tolist(),
                        mass=float(view.get_masses()[0, 0]),
                    )
                # Native numeric evaluation regions in the object's local
                # axes. They are written only to the independent audit file.
                metadata = scene.get_instance_metadata(inst_name=name, env_idx=0) or {}
                for role in ("active", "passive"):
                    local = metadata.get(role, {}).get("functional", {})
                    if local:
                        spec[role] = {
                            tag: [_vector(point[:3]) for point in value["frame"]]
                            for tag, value in local.items()
                            if value.get("frame") and not value.get("base_link")
                        }
                self.layout[label] = spec
        for path, (_, label) in env.placement_monitor._actors.items():
            if isinstance(label, str):
                self.names[str(path)] = label
        manager = env.robot_manager
        for index, robot in enumerate(manager.robot_list):
            if robot.type != "target":
                continue
            side = robot.arm_name.split("_")[0]
            arm = manager.robot_key[index]
            if list(map(int, (*robot.arm_joint_indices, *robot.gripper_joint_indices))) != list(
                range(8)
            ):
                raise RuntimeError("Unsupported X5 DOF order")
            self.arms[side] = arm
            self.links[side] = list(arm.body_names)
            for link in arm.body_names:
                token = f"{side}/{link}"
                self.names[f"{arm.root_physx_view.prim_paths[0]}/{link}"] = token
                if link in (*robot.gripper_finger_links, robot.ee_link_name):
                    self.gripper[token] = side
                if link in robot.gripper_finger_links:
                    self.pads[token] = (side, list(robot.gripper_finger_links).index(link))
        if set(self.arms) != {"left", "right"} or len(self.pads) != 4:
            raise RuntimeError("Expected two X5s with instrumented fingers")
        self.native = env.contact_monitor
        if self.native and not self.native.is_env_ready(0):
            raise RuntimeError("Native contact monitor unavailable")
        self.native_start = self.native.current_step if self.native else None
        # Keep the upstream registration and its existing chained callback.
        # Replace only the per-frame reduction with lossless actuator/force reads.
        env.placement_monitor.record_substep = self._record

    def _actor(self, token):
        if token not in self.alias:
            path = str(self.to_path(token))
            root = path
            while root and root not in self.names:
                root = root.rpartition("/")[0]
            self.alias[token] = self.names.get(root, path)
        return self.alias[token]

    def _contacts(self, skin=None):
        headers, data = self.report()
        contacts = []
        pads = {side: [0.0, 0.0] for side in self.arms}
        for header in headers:
            if not header.num_contact_data:
                continue
            a, b = self._actor(header.actor0), self._actor(header.actor1)
            begin = header.contact_data_offset
            for point in data[begin : begin + header.num_contact_data]:
                impulse = _vector(point.impulse)
                norm = math.hypot(*impulse)
                if norm == 0:
                    continue
                # Keep the raw manifold. A pad striking its own opposing pad
                # or palm is not an external touch. Contacts with another
                # hand still appear independently on every affected sensor.
                for actor, other in ((a, b), (b, a)):
                    if actor in self.pads:
                        side, index = self.pads[actor]
                        if self.gripper.get(other) != side:
                            pads[side][index] += norm / self.env.dt
                            if skin is not None:
                                # Simulated tactile surface. No opposing actor,
                                # collision pair, object pose or evaluation region.
                                skin[side][index].append(_vector(point.position))
                contacts.append(
                    [
                        a,
                        b,
                        _vector(point.position),
                        impulse,
                        _vector(point.normal),
                        float(point.separation),
                    ]
                )
        return contacts, pads

    def snapshot(self):
        stamp = time.monotonic_ns()
        arms = {}
        for side, robot in self.arms.items():
            view = robot.root_physx_view
            arms[side] = {
                "q": view.get_dof_positions()[0].tolist(),
                "qd": view.get_dof_velocities()[0].tolist(),
                "target": robot.data.joint_pos_target[0].tolist(),
                "links": [_wxyz(p) for p in view.get_link_transforms()[0].tolist()],
            }
        rigid = {
            label: {
                "pose": _wxyz(view.get_transforms()[0].tolist()),
                "velocity": view.get_velocities()[0].tolist(),
            }
            for label, view in self.bodies.items()
        }
        skin = {side: [[], []] for side in self.arms}
        contacts, pads = self._contacts(skin)
        return {
            "ns": stamp,
            "clock": self.clock,
            "arms": arms,
            "rigid": rigid,
            "contacts": contacts,
            "pads": pads,
            "pad_xyz": skin,
            "native": [],
        }

    def _record(self):
        self.clock += 1
        self.samples.append(self.snapshot())

    def advance(self, action, step, pulse):
        self.samples.clear()
        if pulse is not None:
            self._pulse(pulse)
        self.env.take_action(action)
        clock = int(self.env.sim.unwrapped.common_step_counter)
        if (
            self.env.unstable_envs
            or self.env.take_action_cnt[0] != step
            or len(self.samples) != 10
            or clock != self.clock
            or clock != self.offset + step * 10
        ):
            raise RuntimeError("Unstable physics or missing native solver tick")
        if self.native:
            first = self.native_start + (step - 1) * 10
            if not self.native.is_env_ready(0) or self.native.current_step != first + 10:
                raise RuntimeError("Discontinuous native contact clock")
            for a, b in self.native.contact_pairs:
                impacts = self.native.get_contact_samples(
                    0, a, b, after_step=first, upto_step=first + 10
                )
                for impact in impacts:
                    sample = self.samples[impact["step"] - first - 1]
                    sample["native"].append(
                        {
                            "pair": [a, b],
                            "step": impact["step"],
                            "states": {
                                k: {key: _vector(value) for key, value in body.items()}
                                for k, body in impact["states"].items()
                                if body is not None
                            },
                            **{
                                k: np.asarray(impact[k]).tolist()
                                for k in ("positions", "forces", "prev_positions", "prev_forces")
                            },
                        }
                    )
        if pulse is not None:
            self.samples[0]["pulse"] = pulse
        return self.samples

    def _pulse(self, pulse):
        """A registered body-local force for exactly one solver interval."""
        import torch

        def vector(key):
            arr = torch.tensor([pulse[key]], dtype=torch.float32)
            if arr.shape != (1, 3) or not torch.isfinite(arr).all():
                raise ValueError("Invalid perturbation vector")
            return arr

        view = self.bodies[pulse["label"]]
        if not view.apply_forces_and_torques_at_position(
            vector("force_n"), None, vector("point_m"), torch.tensor([0], dtype=torch.int32), False
        ):
            raise RuntimeError("PhysX rejected perturbation")

    def restore(self, sample):
        """Private offline worker only. Update transforms, never integrate a step."""
        import torch

        index = torch.tensor([0], dtype=torch.int32)
        if (
            sample["arms"].keys() != self.arms.keys()
            or sample["rigid"].keys() != self.bodies.keys()
        ):
            raise ValueError("Replay actor topology mismatch")
        for side, arm in self.arms.items():
            values = sample["arms"][side]["q"]
            if len(values) != 8 or not all(map(math.isfinite, values)):
                raise ValueError("Invalid recorded joint values")
            arm.root_physx_view.set_dof_positions(
                torch.tensor([values], dtype=torch.float32), index
            )
        for label, view in self.bodies.items():
            x, y, z, w, i, j, k = sample["rigid"][label]["pose"]
            view.set_transforms(torch.tensor([[x, y, z, i, j, k, w]], dtype=torch.float32), index)
        self.env.sim.unwrapped.sim.forward()
        if int(self.env.sim.unwrapped.common_step_counter) != self.offset:
            raise RuntimeError("Replay advanced physics")
        for side, arm in self.arms.items():
            actual = arm.root_physx_view.get_link_transforms()[0].tolist()
            self._verify([_wxyz(p) for p in actual], sample["arms"][side]["links"])
        for label, view in self.bodies.items():
            self._verify(
                [_wxyz(view.get_transforms()[0].tolist())], [sample["rigid"][label]["pose"]]
            )

    @staticmethod
    def _verify(poses, expected):
        for actual, want in zip(poses, expected, strict=True):
            a, b = np.asarray(actual), np.asarray(want)
            if (
                a.shape != (7,)
                or b.shape != (7,)
                or not np.isfinite([a, b]).all()
                or math.dist(a[:3], b[:3]) > 0.0005
                or min(math.dist(a[3:], b[3:]), math.dist(a[3:], -b[3:])) > 0.001
            ):
                raise RuntimeError("Restored link or rigid pose disagrees with native recording")
