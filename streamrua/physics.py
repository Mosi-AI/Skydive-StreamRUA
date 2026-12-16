"""Single-owner LIBERO world. All motion goes through 7-D OSC_POSE env.step."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

TASK = "libero_object/pick_up_the_milk_and_place_it_in_the_basket.bddl"
CAMERA = "agentview"
WIDTH, HEIGHT, HZ, SEED = 640, 480, 20, 0
SETTLE = 12
MILK, JUICE, BASKET = "milk_1", "orange_juice_1", "basket_1"
CARTONS = (MILK, JUICE)
NAMES = {MILK: "牛奶", JUICE: "橙汁"}
DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def distance(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def contact_flags(pairs, cartons, groups):
    """Evaluate the Panda's contact predicates on one current MuJoCo snapshot."""
    contacts = {}
    for obj, ids in cartons.items():
        neighbors = set()
        for a, b in pairs:
            if a in ids:
                neighbors.add(b)
            if b in ids:
                neighbors.add(a)
        flags = {key: not neighbors.isdisjoint(group) for key, group in groups.items()}
        # robosuite's Panda grasp requires both finger pads on the same object.
        flags["grasp"] = flags["left_pad"] and flags["right_pad"]
        contacts[obj] = flags
    return contacts


def make_scene(seed):
    """The same LIBERO installation, task and controller in both input modes."""
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = Path(get_libero_path("bddl_files")) / TASK
    random.seed(seed)
    np.random.seed(seed)
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_names=[CAMERA],
        use_camera_obs=False,
        hard_reset=False,
        control_freq=HZ,
        controller="OSC_POSE",
        ignore_done=True,
    )
    env.seed(seed)
    return bddl, env


def stream_camera(sim):
    # Change only the offscreen antialiasing. Physics, textures and meshes stay intact.
    ctx = sim._render_context_offscreen
    sim.model._model.vis.quality.offsamples = 0
    ctx.con.free()
    ctx._set_mujoco_context_and_buffers()


def detach_scene(sim, scene=None):
    """Detach the current agentview geometry. Render threads never see live MjData."""
    import mujoco

    ctx = sim._render_context_offscreen
    ctx.cam.fixedcamid = sim.model.camera_name2id(CAMERA)
    ctx.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    model = sim.model._model
    if scene is None:
        scene = mujoco.MjvScene(model, maxgeom=1000)
    mujoco.mjv_updateScene(
        model,
        sim.data._data,
        ctx.vopt,
        ctx.pert,
        ctx.cam,
        mujoco.mjtCatBit.mjCAT_ALL,
        scene,
    )
    return scene

class World:
    def __init__(self, *, stream=False, seed=SEED):
        self.bddl, self.env = make_scene(seed)
        self.obs = self.env.reset()
        self.step_count = 0
        self.reward, self.done = 0.0, False
        self.sim = self.env.sim
        self.gripper = self.env.robots[0].gripper
        self.objects = list(self.env.env.objects_dict)
        self._cartons, self._groups = self._contact_groups()
        if stream:
            stream_camera(self.sim)

    def _contact_groups(self):
        # Geometry identifiers are fixed after the single reset. Contact
        # pairs and the placement predicates must be read again on every tick.
        def ids(names):
            names = (names,) if isinstance(names, str) else names
            return frozenset(int(self.sim.model.geom_name2id(n)) for n in names)

        obj = self.env.env.get_object
        pads = self.gripper.important_geoms
        return (
            {name: ids(obj(name).contact_geoms) for name in CARTONS},
            dict(
                left_pad=ids(pads["left_fingerpad"]),
                right_pad=ids(pads["right_fingerpad"]),
                any_gripper=ids(self.gripper.contact_geoms),
                on_table=ids("floor"),
                on_basket=ids(obj(BASKET).contact_geoms),
            ),
        )

    def scene(self, scene=None):
        return detach_scene(self.sim, scene)

    def close(self):
        self.env.close()

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.all(np.abs(action) <= 1.000001):
            raise ValueError(f"Invalid OSC action {action}")
        self.obs, self.reward, self.done, _ = self.env.step(action)
        self.step_count += 1
        if abs(self.sim.data.time - self.step_count / HZ) > 1.0e-6:
            raise RuntimeError("MuJoCo clock discontinuity")

    def camera(self):
        # robosuite renders OpenGL rows bottom-up. Return a new upright RGB image.
        array = self.sim.render(width=WIDTH, height=HEIGHT, camera_name=CAMERA)
        return Image.fromarray(np.ascontiguousarray(array[::-1]))

    @property
    def ee(self):
        return self.obs["robot0_eef_pos"]

    def pos(self, obj):
        return self.obs[obj + "_pos"]

    def project(self, point):
        cid = self.sim.model.camera_name2id(CAMERA)
        f = 0.5 * HEIGHT / np.tan(np.deg2rad(self.sim.model.cam_fovy[cid]) / 2)
        x, y, z = self.sim.data.get_camera_xmat(CAMERA).T @ (
            np.asarray(point) - self.sim.data.get_camera_xpos(CAMERA)
        )
        if z >= 0:
            raise ValueError("Point behind camera")
        return [round(WIDTH / 2 - f * x / z), round(HEIGHT / 2 + f * y / z)]

    def candidates(self):
        # Use simulator truth only to locate proposals. No labels are passed to the model.
        items = []
        for name in CARTONS:
            u, v = self.project(self.pos(name))
            box = [u - 32, v - 48, u + 32, v + 48]
            if not (0 <= box[0] < box[2] <= WIDTH and 0 <= box[1] < box[3] <= HEIGHT):
                raise ValueError("Carton out of view")
            items.append({"body": name, "center_uv": [u, v], "crop_xyxy": box})
        return sorted(items, key=lambda item: item["center_uv"][0])

    def contacts(self):
        env, data = self.env.env, self.sim.data
        pairs = data._data.contact.geom.tolist()
        contacts = contact_flags(pairs, self._cartons, self._groups)
        for obj in CARTONS:
            contacts[obj]["in_basket"] = bool(
                env._eval_predicate(["in", obj, "basket_1_contain_region"])
            )
        return contacts

    def state(self):
        data = self.sim.data
        return {
            "step": self.step_count,
            "sim_s": float(data.time),
            "eef": self.ee.tolist(),
            "eef_quat_xyzw": self.obs["robot0_eef_quat"].tolist(),
            "gripper_qpos": self.obs["robot0_gripper_qpos"].tolist(),
            "objects": {
                obj: {
                    "pos": self.pos(obj).tolist(),
                    "quat_xyzw": self.obs[obj + "_quat"].tolist(),
                }
                for obj in self.objects
            },
            "contacts": self.contacts(),
            "libero_success": bool(self.env.check_success()),
            "reward": float(self.reward),
            "done": bool(self.done),
            "state_sha256": hashlib.sha256(
                self.env.get_sim_state().tobytes()
            ).hexdigest(),
        }


@dataclass(frozen=True)
class Waypoint:
    name: str
    xyz: tuple
    grip: int
    limit: float
    tolerance: float = 0.005
    dwell: int = 1
    max_steps: int = 90


def servo(world, delta, grip):
    current = world.sim.data.get_site_xmat("gripper0_grip_site")
    return servo_action(current, delta, grip)


def servo_action(current, delta, grip):
    rot = Rotation.from_matrix(DOWN @ current.T).as_rotvec()
    # robosuite OSC_POSE normalizes translations by 5 cm and rotations by 0.5 rad.
    return np.clip(np.r_[delta / 0.05, rot / 0.5, grip], -1.0, 1.0).tolist()
