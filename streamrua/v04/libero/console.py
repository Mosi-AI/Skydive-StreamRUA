"""Loopback microphone and an asynchronous, read-only agentview for live Python sessions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from time import monotonic_ns as now

import mujoco as mj
import numpy as np
from PIL import Image

from ...bench.live import Live
from .live_timing import LiveTiming, live_output


class Preview:
    """Render only detached scene geometry, on one private GL thread."""

    def __init__(self, world, log):
        self.sim = world.sim
        self.log = log
        self.log.latest = (0, Image.fromarray(world.first["agentview"]))
        self.cam = mj.MjvCamera()
        self.cam.type = mj.mjtCamera.mjCAMERA_FIXED
        self.cam.fixedcamid = self.sim.cam_ids["agentview"]
        self.options = mj.MjvOption()
        self.options.geomgroup[0] = 0
        self.options.sitegroup[:] = 0
        self.scene = mj.MjvScene(self.sim.model, maxgeom=1000)
        self.last = 0
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview")
        self.future = self.pool.submit(self._init, self.sim.model)

    def _init(self, model):
        self.gl = mj.GLContext(512, 512)
        self.gl.make_current()
        self.ctx = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        self.rgb = np.empty((512, 512, 3), dtype=np.uint8)

    def _draw(self, step):
        viewport = mj.MjrRect(0, 0, 512, 512)
        mj.mjr_render(viewport, self.scene, self.ctx)
        mj.mjr_readPixels(self.rgb, None, viewport, self.ctx)
        self.log.latest = (step, Image.fromarray(np.ascontiguousarray(self.rgb[::-1])))

    def offer(self):
        if self.last == self.sim.steps or not self.future.done():
            return
        self.future.result()
        mj.mjv_updateScene(
            self.sim.model,
            self.sim.data,
            self.options,
            None,
            self.cam,
            mj.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        self.last = self.sim.steps
        self.future = self.pool.submit(self._draw, self.last)

    def _free(self):
        if hasattr(self, "ctx"):
            self.ctx.free()
        if hasattr(self, "gl"):
            self.gl.free()

    def close(self):
        try:
            self.future.result()
        finally:
            self.pool.submit(self._free).result()
            self.pool.shutdown()


class Console:
    def __init__(self, session):
        self.session, self.log, self.speech = session, session.log, session.voice
        self.preview = Preview(session.world, self.log)
        self.incoming = Queue(maxsize=32)
        self.stopped = False
        self.idle = now()
        self.published = 0
        self.timing = self.log.display = LiveTiming()
        try:
            self.server = Live(session.opts.port, self)
        except BaseException:
            self.preview.close()
            raise

    def live_state(self, status=None):
        s = self.session
        active = s.world.owner
        job = s.current
        output = live_output(s.version, job, s.jobs)
        name = s.opts.model.upper().replace("-", " ")
        if s.opts.model in ("4b", "9b"):
            name += " SFT"
        return {
            "scene": "libero",
            "task": "Continuous Conversation",
            "backend": f"MuJoCo · Fast-RUA Python · {s.opts.backend}",
            "model": f"Fast-RUA {name}",
            "native": True,
            "native_python": True,
            "voice_language": s.opts.lang,
            "waiting_for_user": job is None,
            "choices": [],
            "version": s.version,
            "step": s.world.step,
            "owner": active["owner"] if active else 0,
            "staged": False,
            "locked": False,
            "message": s.history[-1] if s.history else "",
            "previous_messages": s.history[-3:-1],
            "action": active["line"] if active else "",
            "lines": output.splitlines(),
            "output": output,
            "frame": self.log.latest[0],
            "paused": job is None,
            "voice": True,
            "listening": self.speech.listening,
            "subtitle": self.speech.subtitle,
            "timing": dict(self.timing.values),
            "status": status
            or (
                "ready"
                if not s.version
                else "moving"
                if active
                else "thinking"
                if job
                else "holding"
            ),
        }

    def pump(self):
        s = self.session
        self.preview.offer()
        while not self.incoming.empty():
            text, source, stamp, ver = self.incoming.get_nowait()
            if text == "/stop":
                self.stopped = True
                return
            if ver != s.version:
                s.event("rejected_input", previous=ver)
                continue
            s.accept(text, stamp, source)
        if self.speech.listening:
            self.idle = now()
            if s.submitted == s.version:
                s.submitted += 1
                s.event("speech_start", speech=s.submitted)
        if s.current or self.speech.listening:
            self.idle = now()
        elif now() - self.idle > s.opts.idle * 1e9:
            self.stopped = True
        if now() - self.published >= 40_000_000:
            self.server.update()
            self.published = now()

    def close(self):
        try:
            self.server.finish()
        finally:
            self.server.close()
            self.log.display = None
            self.preview.close()
