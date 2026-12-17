"""Native LIBERO-PRO/Panda. Keep control inputs separate from passive scoring data."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import monotonic_ns as now
from time import sleep

import numpy as np
from rua_harness.benches.armserver import Refused
from rua_harness.benches.libero.server import Server
from rua_harness.benches.libero.session import LiberoSession
from rua_harness.benches.session import SimRefused
from rua_harness.runtime.episode import Settings

from ...physics import BASKET, contact_flags

TASK = "libero_object_t7"  # Fixed for both orders. Only the assets and initial states are used.
HZ = 20


class Witness:
    """Only the writer and independent replay use these named quantities."""

    def __init__(self, sim):
        def ids(names):
            return {sim.model.geom(name).id for name in names}

        self.sim = sim
        self.items = {
            name: ids(sim.rs.get_object(name).contact_geoms)
            for name in sim.rs.objects_dict
        }
        gripper = sim.rs.robots[0].gripper["right"]
        self.groups = {
            "any_gripper": ids(gripper.contact_geoms),
            "left_pad": ids(gripper.important_geoms["left_fingerpad"]),
            "right_pad": ids(gripper.important_geoms["right_fingerpad"]),
            "on_basket": self.items[BASKET],
            "on_table": ids(["floor"]),
        }

    def sample(self):
        sim = self.sim
        pairs = sim.data.contact.geom.tolist()
        contacts = contact_flags(pairs, self.items, self.groups)
        objects = {}
        for name in self.items:
            body = sim.model.body(name + "_main").id
            obj = sim.body(body)
            if name != BASKET:
                contacts[name]["in_basket"] = bool(
                    sim.rs._eval_predicate(["in", name, "basket_1_contain_region"])
                )
            objects[name] = {
                "pos": obj[:3, 3].tolist(),
                "rotation": obj[:3, :3].tolist(),
                "contacts": contacts[name],
            }
        return {
            "step": sim.steps,
            "sim_time": float(sim.data.time),
            "eef": sim.tcp()[:3, 3].tolist(),
            "opening_mm": sim.finger_width() * 1000,
            "orientation": sim.tcp()[:3, :3].tolist(),
            "qpos": sim.data.qpos.tolist(),
            "qvel": sim.data.qvel.tolist(),
            "joints": sim.arm_joints().tolist(),
            "ctrl": sim.data.ctrl.tolist(),
            "contact_pairs": pairs,
            "objects": objects,
        }


def open_scene(seed, budget, layout="stock"):
    """Keep the same controller after LIBERO's built-in check first becomes true.

    An in-basket predicate may fire while still gripping the object. No reward
    or simulator verdict enters the policy. Both orders use exactly this world.
    """
    server = Server()
    try:
        if layout in ("market", "pantry"):
            from .market import arrange

            arrange(server, TASK, seed, layout)
        elif layout != "stock":
            raise ValueError("Unexpected LIBERO layout")
        opened = server.open(task=TASK, seed=seed, profile="libero")
        sim = server.sim
        sim.horizon = opened["facts"]["horizon"] = budget
        sim.rs.ignore_done = True
        sim.rs.horizon = budget + 11
        # Never advertise the benchmark's hidden goal or task number, including
        # to a program explicitly asking for robot.task.
        for name in (
            "task",
            "task_index",
            "task_label",
            "suite",
            "instruction",
            "seed",
            "init_state",
        ):
            opened["facts"].pop(name, None)
        return server, opened
    except BaseException:
        if server.sim is not None:
            server.sim.close()
        raise


def advance(sim, action):
    """The same LIBERO environment step as upstream, without early goal termination."""
    if sim.over:
        return False
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (7,) or not np.all(np.abs(action) <= 1.000001):
        raise ValueError("Bad OSC_POSE control vector")
    sim.env.step(action)
    sim.steps += 1
    return not sim.over


class World(LiberoSession):
    """Single physics owner. The sandbox still talks to the official LiberoHost."""

    def __init__(
        self,
        root,
        recorder,
        seed,
        budget,
        sam_url,
        attach,
        camera_threads,
        layout,
        *,
        cpu_sam=False,
        parallel_cameras=False,
        background_wrist=False,
    ):
        super().__init__(
            {"task_name": TASK, "eval_seed": seed}, python="", profile="libero"
        )
        self.root, self.rec = root, recorder
        self.attachment, self.seed, self.budget = attach, seed, budget
        self.settings = Settings(sam3_url=sam_url, depth=True, skills=False)
        self.due_ns = 0
        self.layout = layout
        self.cpu_sam = cpu_sam
        self.parallel_cameras = parallel_cameras or background_wrist
        self.background_wrist = background_wrist
        self.wrist_logged = False
        self.renderer = None
        self.camera_threads = camera_threads
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sam-upload")
        self.preloads = []
        self.latest_images = None
        self.owner = None
        self.before_tick = self.after_tick = None
        self.fault = None

    def start(self):
        self.core, opened = open_scene(self.seed, self.budget, self.layout)
        self.sim = self.core.sim
        self.witness = Witness(self.sim)
        self.sim.step = self._tick
        # The stock guard may request a retreat when jammed. Stop the command
        # instead and leave the next decision to the model.
        self.core.robot.give_way = self._refuse_recovery
        self.status = self.core.status()
        self.facts = dict(opened["facts"])
        if self.cpu_sam:
            from .sam_cpu import depth_scene

            scene = depth_scene(
                self.settings.sam3_url, list(self.cams), self.check_cam, self.rec.event
            )
        else:
            scene = self._scene(self.settings)
        if scene is None:
            raise RuntimeError(f"SAM3 required for native control: {self.errors}")
        self.host = self.host_class(
            self, opened, scene=scene, log=self.rec.event, attach=self.attachment
        )
        t = now()
        self.rec.step(
            dict(
                self.witness.sample(),
                owner=0,
                seq=None,
                cell=None,
                index=None,
                line=None,
                action=None,
                begin=t,
                end=t,
            )
        )
        self.first = self.host.pictures()

    def _refuse_recovery(self, *_):
        arm = self.core.robot
        _, arm.hold = arm.site_now()
        arm.integral[:] = 0.0
        arm.take_history()
        raise Refused(
            "Motion stopped at a joint or torque limit. Inspect the state and replan."
        )

    def _tick(self, vector):
        try:
            if not self.owner or not self.after_tick or not self.before_tick:
                raise RuntimeError("Unattributed actuator input")
            # The previous tick may have completed up to 50 ms ago. A pending
            # final transcript revokes the old owner's next OSC input, even
            # when it arrives between planning and applying that input.
            while True:
                if self.before_tick():
                    return False
                wait = (self.due_ns - now()) / 1e9
                if wait <= 0:
                    break
                sleep(min(wait, 0.005))
            start = now()
            alive = advance(self.sim, vector)
            end = now()
            self.status = self.core.status()
            self.due_ns = start + 1_000_000_000 // HZ
            self.rec.step(
                dict(
                    self.witness.sample(),
                    **self.owner,
                    action=vector.tolist(),
                    begin=start,
                    end=end,
                )
            )
            # No named poses, contacts or scores cross this boundary.
            interrupt = self.after_tick(self.sim.steps, self.sim.tcp()[:3, 3].copy())
            return alive and not interrupt
        except Exception as exc:
            # Kernel.run catches ordinary host errors for model feedback. Never
            # swallow a recording, timing or simulator error that way.
            self.fault = exc
            raise

    def _preload(self, pair):
        sam = self.host.scene.sam
        self.latest_images = (self.sim.steps, pair)
        for cam, rgb in pair.items():
            if self.camera_threads:
                self.preloads.append(
                    (self.sim.steps, cam, self.pool.submit(sam.upload, rgb))
                )
        self._flush(False)

    def _flush(self, wait):
        pending, self.preloads = self.preloads, []
        for step, cam, future in pending:
            if not wait and not future.done():
                self.preloads.append((step, cam, future))
                continue
            try:
                key = future.result()
            except Exception as exc:  # noqa: BLE001 - optional upload, native path retries
                self.rec.event(
                    {
                        "kind": "prefetch_miss",
                        "error": str(exc),
                        "step": step,
                        "cam": cam,
                    }
                )
            else:
                self.rec.event(
                    {"kind": "prefetch", "image_id": key, "step": step, "cam": cam}
                )

    def call(self, op, **args):
        if self.fault is not None:
            raise RuntimeError("Simulation failed") from self.fault
        if op == "observe":
            # No instance segmentation, geom IDs or object names, including
            # the optional synthetic robot mask. Only RGB, metric depth and K/T.
            args["robot_mask"] = False
        begin = now()
        try:
            if op == "observe" and self.parallel_cameras:
                if self.renderer is None:
                    from .sensors import ParallelCameras

                    self.renderer = ParallelCameras(
                        self.sim, background=self.background_wrist
                    )
                reply = {"obs": self.renderer.observe(**args)}
            else:
                reply = self.core.handle(op, args)
        except Refused as exc:
            self.host.proprio = self.sim.proprio()
            raise SimRefused(str(exc)) from None
        except Exception as exc:
            self.fault = exc
            raise
        finally:
            self.status = self.core.status()
        if op == "observe":
            obs = reply["obs"]
            self.rec.event(
                {
                    "kind": "sensors",
                    "step": obs["step"],
                    "begin": begin,
                    "end": now(),
                    "rgb": {
                        k: sha256(v.tobytes()).hexdigest()
                        for k, v in obs["images"].items()
                    },
                    "depth": {
                        k: sha256(v.tobytes()).hexdigest()
                        for k, v in obs["depth"].items()
                    },
                    "calibration": obs["cameras"],
                }
            )
            self._log_warmup()
            self._preload(obs["images"])
        return reply

    def _log_warmup(self):
        if self.renderer is None or self.wrist_logged:
            return
        timing = self.renderer.timeline
        if timing and "checked" in timing:
            self.rec.event({"kind": "wrist_warmup", **timing})
            self.wrist_logged = True

    def close(self):
        try:
            self.pool.shutdown(wait=True)
            self._flush(True)
            if self.host is not None and self.host.scene is not None:
                self.rec.event({"kind": "sam3_total", **self.host.scene.sam.stats})
            super().close()
        finally:
            try:
                if self.renderer is not None:
                    self.renderer.close()
                    self._log_warmup()
            finally:
                if hasattr(self, "sim"):
                    self.sim.close()
