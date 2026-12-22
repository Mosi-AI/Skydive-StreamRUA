"""Interactive RoboDojo layouts, isolated disturbance and offline evidence API."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from contextlib import ExitStack, closing
from pathlib import Path
from typing import ClassVar

import numpy as np
from PIL import Image

from ...bench.robodojo.isaac_motion import _TABLE, _tool
from .device import Device
from .native_session import SIZE, Session
from .showcase_view import LiveView

SCENES = {
    "d1": {
        "task": "push_T",
        "layout": 35,
        "sha256": "05f6bc1a30869bdbb6e932cd791ce675a54c40795eaaa849a1a3ca9085315af3",
    },
    "d2": {
        "task": "play_Xylophone",
        "layout": 0,
        "sha256": "eaa087f899946b5d821059085e308dfe4b94739d28d608448f50278785e6f5b0",
    },
}

# Fixed observer poses in world metres. The native head camera is unchanged.
VIEWS = {
    "push_T": {
        "body": ((0.59, 0.57, 1.62), (0.02, -0.235, 0.83)),
        "wide": ((0.105, -0.527, 1.36), (0.212, -0.214, 0.778)),
        "top": ((0.225, -0.225, 1.155), (0.225, -0.225, 0.77)),
        "close": ((-0.085, -0.312, 0.862), (0.227, -0.225, 0.777)),
        "oblique": ((0.385, -0.058, 1.06), (0.244, -0.222, 0.767)),
        "macro": ((0.441, -0.145, 0.932), (0.274, -0.243, 0.774)),
        "rim": ((0.271, -0.025, 0.879), (0.246, -0.225, 0.776)),
    },
    "play_Xylophone": {
        "body": ((0, -0.39, 1.95), (0, -0.24, 0.81)),
        "wide": ((-0.1, -0.43, 1.39), (-0.08, -0.095, 0.79)),
        "top": ((-0.082, -0.082, 1.49), (-0.082, -0.082, 0.79)),
        "close": ((0.227, -0.192, 1.02), (-0.114, -0.104, 0.79)),
        "rim": ((-0.409, -0.024, 0.862), (-0.173, -0.029, 0.826)),
        "macro": ((-0.147, 0.137, 0.883), (-0.178, -0.029, 0.818)),
        "oblique": ((-0.273, 0.081, 1.079), (-0.172, -0.054, 0.824)),
    },
}


class Camera(LiveView):
    @property
    def last(self):
        return self.frame


class Pulse:
    """The first separated push opens a single bounded, one-shot test window."""

    # Calibration on the native tabletop at rest: one 4 ms body-local force.
    # No reference to target pose, task success, current plan or chosen hand.
    config: ClassVar[dict] = {
        "label": "t",
        "force_n": [22.0, 0.0, 0.0],
        "point_m": [-0.03, 0.023, 0.0],
    }

    @staticmethod
    def window(version):
        """Register before reset. Only the first separated push is eligible.

        The decision is made after a control packet, the force is applied on
        the next physics substep. Version 1 allowed up to 150 elapsed substeps
        at decision time. Version 2 allows a full 120-tick actuator command
        plus half a second for clearance, including the impulse itself.
        Version 3 additionally requires two entire 25 Hz control periods
        without contact to distinguish release from substep chatter.
        """
        if version not in (1, 2, 3):
            raise ValueError("Expected pulse window version 1, 2 or 3")
        return {
            "version": version,
            "min_push_m": 0.001,
            "min_clear_substeps": 20 if version == 3 else 5,
            "max_force_offset_substeps": 151 if version == 1 else 120 * 10 + 125,
            "clearance_m": 0.080,
        }

    def __init__(self, links, version=2):
        self.protocol = self.window(version)
        self.wrists = {k: names.index("link6") for k, names in links.items()}
        self.processed = -1
        self.begin = None
        self.previous = None
        self.pushed = self.finished = False
        self.separated = None

    def _safe(self, sample):
        body = sample["rigid"][self.config["label"]]
        x, y, z, _, qx, qy, _ = body["pose"]
        velocity = body["velocity"]
        if (
            abs(x) > 0.55
            or not -0.40 < y < 0.30
            or abs(z - (_TABLE[2] + 0.0075)) > 0.002
            or math.hypot(qx, qy) > 0.02
            or math.hypot(*velocity[:3]) > 0.025
            or math.hypot(*velocity[3:]) > 0.4
        ):
            return False
        center = np.array([x, y, z]) - _TABLE
        for side, arm in sample["arms"].items():
            tcp, pointing, closing_axis = _tool(arm["links"][self.wrists[side]])
            for extent in (arm["q"][6], -arm["q"][7]):
                delta = center - tcp - extent * closing_axis
                projected = np.clip(np.dot(delta, pointing), -0.067, 0.013)
                if np.linalg.norm(delta - projected * pointing) < self.protocol["clearance_m"]:
                    return False
        return True

    def observe(self, samples):
        if self.finished:
            return False
        label = self.config["label"]
        minimum = self.protocol["min_clear_substeps"]
        for sample in samples:
            clock = sample["clock"]
            if clock <= self.processed:
                continue
            self.processed = clock
            pose = sample["rigid"][label]["pose"]
            previous, self.previous = self.previous, pose
            touching = any(
                label in (a, b) and any(name.startswith(("left/", "right/")) for name in (a, b))
                for a, b, *_ in sample["contacts"]
            )
            if touching:
                if self.separated is not None and clock - self.separated >= minimum:
                    self.finished = True
                    return False
                self.separated = None
                if self.begin is None:
                    self.begin = previous or pose
                if math.dist(pose[:2], self.begin[:2]) >= self.protocol["min_push_m"]:
                    self.pushed = True
            elif self.pushed and self.separated is None:
                self.separated = clock
            elif not self.pushed:
                self.begin = None
        if self.separated is None:
            return False
        elapsed = self.processed - self.separated
        if elapsed + 1 > self.protocol["max_force_offset_substeps"]:
            self.finished = True
        elif elapsed >= minimum and self._safe(samples[-1]):
            self.finished = True
            return True
        return False


def bind(case: str, root: Path, seed: int, stack: ExitStack):
    if case not in SCENES or type(seed) is not int or seed not in (0, 1, 2):
        raise ValueError("Expected a RoboDojo scene and native layout set 0, 1 or 2")
    scene = {**SCENES[case], "seed": seed}
    if seed:
        scene.pop("sha256")  # Other native layout sets have different asset hashes.
    option = os.getenv("STREAMRUA_DOJO_PERTURB", "1")
    if option not in ("0", "1"):
        raise ValueError("STREAMRUA_DOJO_PERTURB must be 0 or 1")
    if case == "d1" and option == "1":
        scene["pulse"] = Pulse.config
        scene["pulse_window"] = Pulse.window(int(os.getenv("STREAMRUA_DOJO_PULSE_VERSION", "3")))
    session = stack.enter_context(closing(Session(root, scene)))
    env = stack.enter_context(closing(Device(session, root)))
    env.disturbance = None
    if scene.get("pulse"):
        env.disturbance = Pulse(session.setup["audit"]["links"], scene["pulse_window"]["version"])
    env.info["external_force"] = bool(env.disturbance)
    camera = stack.enter_context(closing(Camera(root)))
    return env, camera, None


def disturb(case, env, log, version, active, physical):
    if env.disturbance and env.disturbance.observe(env.audit_samples()):
        env.schedule_pulse(Pulse.config)
        log.event(
            "perturb",
            step=env.step,
            version=version,
            solver_clock=env.disturbance.processed + 1,
            window_version=env.disturbance.protocol["version"],
            separated_clock=env.disturbance.separated,
            coordinates="body",
            duration_s=0.004,
            **Pulse.config,
        )


def _samples(root, audit):
    """Check ordering and optional controller receipts before using raw samples."""
    clock = audit["clock_origin"]
    stamp = -1
    with ExitStack() as stack:
        states = Path(root) / "states.jsonl"
        log = stack.enter_context(states.open(encoding="utf-8")) if states.is_file() else None
        trace = stack.enter_context(gzip.open(Path(root) / "solver.jsonl.gz", "rb"))
        for step, raw in enumerate(trace):
            samples = json.loads(raw)
            if len(samples) != (10 if step else 1):
                raise ValueError("Missing recorded solver sample")
            if log is not None:
                control = json.loads(log.readline())
                expected = control["state"].get("solver_sha256")
                if control["step"] != step or expected != hashlib.sha256(raw).hexdigest():
                    raise ValueError("Control receipt disagrees with raw solver samples")
            for sample in samples:
                if sample["clock"] != clock or sample["ns"] <= stamp:
                    raise ValueError("Native clocks discontinuous or reordered")
                yield sample
                stamp = sample["ns"]
                clock += 1
        if stamp < 0 or log is not None and log.readline():
            raise ValueError("Native trace missing or incomplete")


def _audit(root):
    return json.loads((Path(root) / "dojo.json").read_text(encoding="utf-8"))


def sample_times(root):
    """Absolute monotonic nanoseconds for reset and all native physics samples."""
    return [s["ns"] for s in _samples(root, _audit(root))]


def _tripod(scene, view, index):
    value = view(index) if callable(view) else view
    if isinstance(value, str):
        value = VIEWS[scene["task"]][value]
    camera = np.asarray(value, dtype=float)
    if camera.shape != (2, 3) or not np.isfinite(camera).all() or math.dist(*camera) < 1e-6:
        raise ValueError("Expected camera position and aim in metres")
    return camera.tolist()


def render_samples(root, indices, view="wide"):
    """Project recorded poses in a separate, non-integrating native worker.

    A view is a registered name, a world-metre (position, aim) pair or a
    callable returning either for the requested solver sample index.
    """
    indices = list(indices)
    if not indices:
        return
    if indices != sorted(set(indices)) or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("Expected sorted unique native sample indices")
    audit = _audit(root)
    scene = audit["scene"]
    tripod = _tripod(scene, view, indices[0])
    with closing(Session(root, scene, tripod, replay=True)) as session:
        if session.setup["audit"]["links"] != audit["links"]:
            raise ValueError("Native replay robot topology changed")
        wanted = iter(indices)
        index = next(wanted)
        for i, sample in enumerate(_samples(root, audit)):
            if i != index:
                continue
            snapshot = {
                "arms": {k: {"q": v["q"], "links": v["links"]} for k, v in sample["arms"].items()},
                "rigid": {k: {"pose": v["pose"]} for k, v in sample["rigid"].items()},
            }
            if i != indices[0]:
                tripod = _tripod(scene, view, i)
            header, (_, _, _, film) = session.call("render", index=i, sample=snapshot, view=tripod)
            if header["step"] != i or tuple(header["film_size"]) != SIZE:
                raise RuntimeError("Wrong offline exposure")
            calibration = np.asarray(header["film"]["extrinsic_matrix"])
            look = np.subtract(tripod[1], tripod[0])
            if not (
                np.allclose(calibration[:3, 3], tripod[0], atol=1e-5)
                and np.allclose(-calibration[:3, 2], look / np.linalg.norm(look), atol=1e-5)
            ):
                raise RuntimeError("Spectator camera missed the requested pose")
            yield i, Image.frombytes("RGB", SIZE, film)
            index = next(wanted, None)
            if index is None:
                return
        raise IndexError(f"No native sample {index}")


def render(root, steps: list[int], view="wide"):
    for index, image in render_samples(root, [step * 10 for step in steps], view):
        yield index // 10, image


def score(case, root):
    from .measure import evaluate

    audit = _audit(root)
    scene = audit["scene"]
    if (scene["task"], scene["layout"]) != (SCENES[case]["task"], SCENES[case]["layout"]):
        raise ValueError("Score requested for a different native layout")
    result = evaluate(case, Path(root), audit, _samples(root, audit))
    if scene.get("pulse"):
        # Older, sealed trials predate explicit window metadata.
        result["metrics"]["perturbation_window"] = scene.get("pulse_window", Pulse.window(1))
    return result
