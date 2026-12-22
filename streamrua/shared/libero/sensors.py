"""Independent CPU rendering of the wrist while the primary camera draws.

Only the simulation owner touches mutable state. It first freezes a MuJoCo
visual scene. The renderer thread owns a separate offscreen context and only
sees that frozen visual scene and a one-time copy of the static model.
An optional warm-up uses the detached first view during model inference.
Every subsequent view finishes before the next simulation step.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from threading import get_ident
from time import monotonic_ns as now


def check_reference(reference, rgb, depth):
    for key, image in (("images", rgb), ("depth", depth)):
        other = reference[key]["wrist"]
        if (
            image.shape != other.shape
            or image.dtype != other.dtype
            or image.tobytes() != other.tobytes()
        ):
            raise ValueError(f"Parallel wrist {key} differ from the native camera")


class ParallelCameras:
    """Native 512 px pair. Verify the first worker image before using its output."""

    def __init__(self, sim, *, background=False):
        import mujoco as mj

        if (
            os.getenv("MUJOCO_GL") != "osmesa"
            or sim.calibrated_cameras is not None
            or sim.size != 512
        ):
            raise ValueError("Parallel cameras require native 512 px OSMesa views")
        self.owner = get_ident()
        self.sim = sim
        self.primary = sim.rs.sim._render_context_offscreen
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FIXED
        self.camera.fixedcamid = sim.cam_ids["wrist"]
        self.scene = mj.MjvScene(sim.model, maxgeom=self.primary.scn.maxgeom)
        self.gl = self.context = None
        self.pairs = 0
        self.background = background
        self.initial = self.reference = self.timeline = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wrist")

    def _draw(self, model, size):
        import mujoco as mj
        import numpy as np
        from rua_harness.benches.gpucheck import check_time

        before = now()
        if model is not None:
            self.gl = mj.GLContext(max_width=size, max_height=size)
            self.gl.make_current()
            # Match the native context's resize policy for the square viewport.
            options = model.vis.global_
            options.offwidth = max(options.offwidth, size)
            options.offheight = max(options.offheight, size)
            self.context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        rect = mj.MjrRect(0, 0, size, size)
        mj.mjr_render(rect, self.scene, self.context)
        rgb = np.empty((size, size, 3), dtype=np.uint8)
        depth = np.empty((size, size), dtype=np.float32)
        mj.mjr_readPixels(rgb, depth, rect, self.context)
        check_time((now() - before) * 1e-9, "wrist", first=model is not None)
        return rgb, depth

    def _freeze(self):
        import mujoco as mj

        sim = self.sim
        # mjv_updateScene can use simulation scratch space. Finish it on the
        # owner thread before starting either renderer.
        mj.mjv_updateScene(
            sim.model,
            sim.data,
            self.primary.vopt,
            self.primary.pert,
            self.camera,
            mj.mjtCatBit.mjCAT_ALL,
            self.scene,
        )

    def _convert(self, pixels, raw):
        import numpy as np
        from robosuite.utils.camera_utils import get_real_depth_map
        from rua_harness.benches.gpucheck import check_depth

        rgb = np.ascontiguousarray(pixels[::-1])
        normalized = np.clip(check_depth(raw[::-1], "wrist"), 0.0, 1.0)
        depth = np.ascontiguousarray(
            get_real_depth_map(self.sim.rs.sim, normalized).astype(np.float32)
        )
        return rgb, depth

    def _prime(self, model, size):
        started = now()
        pair = self._draw(model, size)
        return pair, started, now()

    def _start(self, native):
        self.timeline = {"preparing": now()}
        self.reference = {
            key: {"wrist": native[key]["wrist"].copy()} for key in ("images", "depth")
        }
        self._freeze()
        model = copy(self.sim.model)
        self.timeline["submitted"] = now()
        self.initial = self.pool.submit(self._prime, model, self.sim.size)

    def _check_initial(self):
        if self.initial is None:
            return
        self.timeline["awaited"] = now()
        try:
            pair, started, ready = self.initial.result()
            check_reference(self.reference, *self._convert(*pair))
            self.timeline.update(started=started, ready=ready, checked=now())
        finally:
            self.initial = self.reference = None

    def observe(self, cams=None, robot_mask=False):
        if self.owner != get_ident() or self.pool is None or robot_mask:
            raise RuntimeError("Invalid native camera request")
        sim = self.sim
        views = list(cams or sim.cam_ids)
        if views != ["agentview", "wrist"]:
            return sim.observe(cams=views, robot_mask=False)
        previous = sim.timings["observation_s"]
        begin = now()
        first = not self.pairs
        if first and self.background:
            # The policy sees the original native pair immediately. The worker
            # draws a separate copy solely for the initial identity check.
            package = sim.observe(cams=views, robot_mask=False)
            self._start(package)
        else:
            self._check_initial()  # Never mutate the scene in use by a worker.
            self._freeze()
            task = self.pool.submit(
                self._draw, copy(sim.model) if first else None, sim.size
            )
            package = sim.observe(
                cams=views if first else ["agentview"], robot_mask=False
            )
            rgb, depth = self._convert(*task.result())
            if first:
                check_reference(package, rgb, depth)
            else:
                package["images"]["wrist"] = rgb
                package["depth"]["wrist"] = depth
                package["cameras"]["wrist"] = sim.camera("wrist")
        self.pairs += 1
        sim.timings["observation_s"] = previous + (now() - begin) * 1e-9
        return package

    def _release(self):
        try:
            if self.context is not None:
                self.context.free()
                self.context = None
        finally:
            if self.gl is not None:
                self.gl.free()
                self.gl = None

    def close(self):
        if self.pool is not None:
            try:
                try:
                    self._check_initial()
                finally:
                    self.pool.submit(self._release).result()
            finally:
                self.pool.shutdown(wait=True)
                self.pool = None
