"""Opt-in physics recording without continuous spectator rendering."""

from __future__ import annotations

import hashlib
import json
import time

from ...bench.recorder import Writer, save


class DemandWriter(Writer):
    """Keep every control state and model view, plus two real spectator stills.

    No fabricated or repeated camera frames. The model's RGB-D camera and the
    physics logger are independent of the spectator camera. A continuous film
    requires a separate, checked replay of the original model commands.
    """

    def capture(self, env, **control):
        self._scene = env
        state = env.state()
        digest = None
        if self.count == 0:
            image = env.frame()
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            image.save(self.root / "initial.png", compress_level=1)
        row = {
            "frame": self.count,
            "rgb": digest,
            "captured": time.monotonic_ns(),
            "state": state,
            **control,
        }
        print(json.dumps(row, allow_nan=False), file=self.steps)
        self.count += 1
        return state

    def close(self):
        try:
            if self.count:
                image = self._scene.frame()
                save(
                    self.root / "final.json",
                    {
                        "step": self._scene.step,
                        "captured": time.monotonic_ns(),
                        "rgb": hashlib.sha256(image.tobytes()).hexdigest(),
                    },
                )
                image.save(self.root / "final.png", compress_level=1)
        finally:
            super().close()
