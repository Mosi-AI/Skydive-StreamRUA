"""Only the sensor side of the simulator. Goal signals never leave env.step."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..physics import (
    make_scene,
    stream_camera,
    detach_scene,
    HEIGHT,
    WIDTH,
    CAMERA,
    HZ,
    SETTLE,
)
from ..motion import kinematics
from .sensors import Exposure


class Plant:
    def __init__(self, seed):
        _, self._env = make_scene(seed)
        self.reading = None
        self.step = 0
        try:
            self._env.reset()
            stream_camera(self._env.sim)
            for _ in range(SETTLE):
                self.apply([0] * 6 + [-1])
            self.reading.update(kinematics(self.reading["eef"], None))
        except BaseException:
            self.close()
            raise

    def close(self):
        self._env.close()

    def apply(self, action):
        vector = np.asarray(action, dtype=float)
        if vector.shape != (7,) or not np.all(np.abs(vector) <= 1):
            raise ValueError("Invalid OSC command")
        obs = self._env.step(vector)[0]
        self.step += 1
        sim = self._env.sim
        if abs(sim.data.time - self.step / HZ) > 1e-6:
            raise RuntimeError("Unexpected physics clock")
        p = obs["robot0_eef_pos"].tolist()
        self.reading = dict(
            step=self.step,
            eef=p,
            rotation=sim.data.get_site_xmat("gripper0_grip_site").tolist(),
            width=float(np.ptp(obs["robot0_gripper_qpos"])),
            wrench=self._env.robots[0].ee_force.tolist(),
            **kinematics(p, self.reading),
        )
        return self.reading

    def render_args(self, scene=None):
        sim = self._env.sim
        return sim.model._model, detach_scene(sim, scene)

    def color(self):
        rgb = self._env.sim.render(width=WIDTH, height=HEIGHT, camera_name=CAMERA)
        return Image.fromarray(np.ascontiguousarray(rgb[::-1]))

    def expose(self):
        return expose(self._env.sim)


def expose(sim):
    """Unproject OpenGL's non-linear z buffer with the camera near/far planes."""
    rgb, z = sim.render(width=WIDTH, height=HEIGHT, camera_name=CAMERA, depth=True)
    m = sim.model
    fov = m.cam_fovy[m.camera_name2id(CAMERA)]
    f = 0.5 * HEIGHT / np.tan(np.deg2rad(fov) / 2)
    optics = m._model.vis.map
    near, far = [v * m._model.stat.extent for v in (optics.znear, optics.zfar)]
    depth = near / (1 - (1 - near / far) * z[::-1].astype("float64"))
    return Exposure(
        rgb[::-1].copy(),
        depth,
        sim.data.get_camera_xpos(CAMERA).copy(),
        sim.data.get_camera_xmat(CAMERA).copy(),
        float(f),
    )
