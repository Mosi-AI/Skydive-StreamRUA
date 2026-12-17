"""Physical log for opt-in, on-demand RTX exposures in spoken trials."""

from __future__ import annotations

import hashlib
import json
import time

from ...bench.recorder import Writer, save


class PhysicsWriter(Writer):
    """One row per true control tick, no dummy camera frames.

    The simulator calls snapshot() separately on each actual exposure, including
    views obtained after a control row has already been written. A film may only
    be rendered as a separate native replay, with drift checks.
    """

    def capture(self, env, **control):
        self._scene = env
        state = env.state()
        data = {
            "frame": self.count,
            "rgb": None,
            "captured": time.monotonic_ns(),
            "state": state,
            **control,
        }
        print(json.dumps(data, allow_nan=False), file=self.steps)
        self.count += 1
        return state

    def close(self):
        try:
            if self.count:
                # An actual final RTX exposure, no physics or control step.
                self._scene.frame()
        finally:
            super().close()


def snapshot(env, data, rgb, depth, film):
    folder = env.run_dir / "exposures"
    folder.mkdir(exist_ok=True)
    stamp = {
        "step": env.step,
        "physx_step": data["sim_steps"],
        "dispatcher_time": data["dispatcher_time"],
        "host_ns": time.monotonic_ns(),
        "head_sha256": hashlib.sha256(rgb).hexdigest(),
        "depth_sha256": hashlib.sha256(depth).hexdigest(),
        "film_sha256": hashlib.sha256(film).hexdigest(),
        "observation_ns": data["profile_ns"]["observation"],
    }
    name = f"step-{env.step:04d}"
    save(folder / (name + ".json"), stamp)
    # Do not stall the inference path on PNG compression.
    env._saves.append(
        env._encoder.submit(_store, folder, name, env.image(), env.frame())
    )


def _store(folder, name, image, frame):
    for suffix, photo in (("head", image), ("film", frame)):
        with (folder / f"{name}-{suffix}.png").open("xb") as f:
            photo.save(f, format="PNG", compress_level=1)
