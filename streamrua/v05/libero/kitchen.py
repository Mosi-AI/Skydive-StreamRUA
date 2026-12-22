"""KITCHEN_SCENE4 layout and offline evaluation of its recorded native joints."""

from __future__ import annotations

import math
from functools import partial

import numpy as np

from .fixture import registered_scene
from .showcase import WristPanda

TASK = "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_and_open_the_top_drawer"
LENSES = (
    ("bench_top", (0.035, 0.0, 2.14), (-0.060, 0.0, 0.98), 40),
    ("bench_front", (0.325, -0.76, 1.21), (-0.056, 0.10, 1.043), 43),
)


class Kitchen(WristPanda):
    def __init__(self, root, *, seed):
        factory = partial(registered_scene, "libero_90", 23, TASK, seed, LENSES)
        super().__init__(root, native=factory, plane_z=0.9)
        model = self.sim.model
        self.info.update(
            task=self.sim.facts["task"],
            init_state=self.sim.facts["init_state"],
            layout="kitchen",
            qpos_addresses={
                model.joint(i).name: int(address) for i, address in enumerate(model.jnt_qposadr)
            },
        )


STABLE_S = 0.5
QUIET_MM = 2.0
LAYERS = ("top", "middle", "bottom")
PROPS = ("akita_black_bowl_1", "wine_bottle_1")


def _checkpoint(drawers, predicate, start, stop, span, *, terminal=False):
    """Find an entire quiet interval at native frequency, inclusive of both endpoints."""
    if stop - start < span:
        return None
    rejected = np.r_[0, np.cumsum(~predicate[start : stop + 1])]
    width = span + 1
    candidates = np.flatnonzero(rejected[width:] == rejected[:-width])
    if terminal:
        candidates = candidates[candidates == stop - start - span]
    for offset in candidates:
        i = start + int(offset)
        band = drawers[i : i + width]
        if np.ptp(band, axis=0).max() <= QUIET_MM / 1000:
            return i + span
    return None


def _distractor(free):
    """Free-joint translation and maximum tilt relative to initial upright, in SI."""
    quat = free[:, 3:]
    if not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("Invalid recorded body quaternion")
    w, x, y, z = quat.T
    vertical = np.column_stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x*x + y*y)))
    cosine = np.clip((vertical @ vertical[0]).min(), -1, 1)
    return {
        "max_tilt_deg": math.degrees(math.acos(cosine)),
        "final_displacement_mm": math.dist(free[0, :3], free[-1, :3]) * 1000,
    }


def drawer_checks(rows, finals, info, samples):
    """Score all physical phases offline. No predicate is an execution or input gate."""
    from .score import _physics

    if samples is None or info["task"] != "libero_90_t23":
        raise ValueError("Missing native LIBERO-90 evidence")
    hz = info["joint_trace_hz"]
    stride = hz // info["hz"]
    q = samples["values"][:, 1 : 1 + info["integration"]["nq"]]
    addresses = info["qpos_addresses"]
    drawers = q[:, [addresses[f"white_cabinet_1_{k}_level"] for k in LAYERS]]
    top, middle, bottom = drawers.T
    middle_mm = float(np.max(np.abs(middle - middle[0]))) * 1000
    props = {}
    for key in PROPS:
        start = addresses[f"{key}_joint0"]
        props[key] = _distractor(q[:, start : start + 7])

    turns = {e["turn_id"]: e["step"] * stride for e in finals}
    sequence = (
        [e["turn_id"] for e in finals] == list(range(1, 6))
        and list(turns.values()) == sorted(set(turns.values()))
        and 0 <= turns[1] < turns[5] < len(q)
    )
    first = closed = restored = None
    span = round(hz * STABLE_S)
    if sequence:
        # A question does not change the requested physical configuration.
        first = _checkpoint(
            drawers, (bottom > 0) & (top < -0.14), turns[2], turns[4], span
        )
        closed = _checkpoint(
            drawers, np.max(abs(drawers), axis=1) <= 0.005, turns[4], turns[5], span
        )
        restored = _checkpoint(
            drawers,
            np.max(abs(drawers - drawers[0]), axis=1) <= 0.010,
            turns[5],
            len(q) - 1,
            span,
            terminal=True,
        )
    checks = {
        "continuous_physics": not _physics(rows, motor=lambda _: 0.0),
        "initial_configuration": bool(bottom[0] < -0.14 and max(abs(top[0]), abs(middle[0])) <= 0.005),
        "five_turns": sequence,
        "native_predicates_stable": first is not None,
        "all_closed_stable": closed is not None,
        "restored_stable": restored is not None,
        "middle_preserved": middle_mm <= 10,
        "upright": all(p["max_tilt_deg"] <= 45 for p in props.values()),
        "distractors_preserved": all(p["final_displacement_mm"] <= 15 for p in props.values()),
    }
    return checks, {
        "layers": list(LAYERS),
        "initial_mm": (1000 * drawers[0]).tolist(),
        "final_mm": (1000 * drawers[-1]).tolist(),
        "max_middle_displacement_mm": middle_mm,
        "distractors": props,
        "stable_seconds": STABLE_S,
        "max_quiet_range_mm": QUIET_MM,
        "checkpoint_samples": {"native": first, "closed": closed, "restored": restored},
        "checkpoint_hz": hz,
    }
