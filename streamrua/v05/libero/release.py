"""LIBERO experiments on the shared runtime. No inference, speech or control loop."""

from __future__ import annotations

import json
from contextlib import ExitStack, closing
from pathlib import Path

from . import showcase
from .observer import Dolly, Shot
from .proprioception import InstrumentedPanda
from .trace import checkpoint_map, integration_samples


def window_type(case):
    from .review import PairedWindow

    return PairedWindow


def bind(case: str, root: Path, seed: int, stack: ExitStack):
    if case == "l1":
        from ..runtime.parallel import ParallelJaw
        from .handoff.runtime import Table

        env = stack.enter_context(closing(Table(root, seed=seed)))
        hand = ParallelJaw()
    elif case == "l2":
        from ..runtime.physical import PhysicalMemory
        from .kitchen import Kitchen

        env = stack.enter_context(closing(Kitchen(root, seed=seed)))
        hand = PhysicalMemory()
    else:
        raise ValueError("Unsupported LIBERO case")
    env.info["integration"] = env.recorder.record_integration(root)
    camera = stack.enter_context(closing(showcase.camera(root)))
    return InstrumentedPanda(env), camera, hand


def disturb(case, env, log, version, active, physical):
    """External intervention only. Do not expose the event to the controller."""
    if case == "l1":
        env.perturb(
            log,
            version,
            active
            and physical.contact == "free"
            and physical.last_release is not None
            and physical.last_release.action[0] < version,
        )


def _handoff(rows, events, finals, info, optics):
    from .handoff.audit import handoff_checks
    from .handoff.runtime import SHIFT_MM

    if len(finals) != 3:
        return {"requested_sequence": False}, {"finals": len(finals)}
    checks, physics, returned, shift, delta = handoff_checks(
        rows, events, finals, info["contact_geoms"], optics["speech_versions"], SHIFT_MM
    )
    # The historical placement tolerance is stricter than the spoken goal.
    # Keep it among the nine checks and also expose physical completion alone.
    return checks, {
        "user_goal": (
            physics["consecutive_grasp_lift_steps"] >= 5
            and physics["released_and_settled_steps"] >= 10
            and physics["last_half_second_max_mm"] < 5
        ),
        "historical_return_20mm": checks["returned_to_table"],
        "physics": physics,
        "returned_step": returned,
        "shift_step": shift,
        "shift_mm": delta,
    }


def score(case, root):
    """Read-only evaluation after control and camera workers have stopped."""
    from .score import _rows, pose_continuity
    from .trace import load_sim

    info = json.loads((root / "meta.json").read_text())["info"]
    rows = _rows(root / "states.jsonl")
    events = _rows(root / "events.jsonl")
    finals = [e for e in events if e["event"] == "final"]
    if not rows:
        return {"success": False, "checks": {"recorded": False}, "metrics": {}}
    samples = integration_samples(root, info, rows) if "integration" in info else None
    optics = showcase._optics(root, events, len(rows))
    if case == "l1":
        checks, metrics = _handoff(rows, events, finals, info, optics)
    elif case == "l2":
        from .kitchen import drawer_checks

        checks, metrics = drawer_checks(rows, finals, info, samples)
    else:
        raise ValueError("Unsupported LIBERO case")
    if samples is not None:
        changes = []
        if case == "l1" and metrics.get("shift_step") is not None:
            from .handoff.runtime import SHIFT_MM

            before = metrics["shift_step"] * (info["joint_trace_hz"] // info["hz"])
            changes.append((before, "milk_1_joint0", (SHIFT_MM / 1000, 0, 0)))
        model, _ = load_sim(root)
        audit = pose_continuity(model, samples, info["joint_trace_hz"], changes)
        metrics["native_continuity"] = audit
        if "continuous_physics" in checks:
            checks["continuous_physics"] &= audit["consistent"]
    metrics["integration_checkpoints"] = len(samples) if samples is not None else None
    metrics["optics"] = optics
    return {"success": all(checks.values()), "checks": checks, "metrics": metrics}


# Camera geometry is in meters relative to the table. These parameters are
# consulted only on the offline copy of the scene, never on the sensor model.
_LENSES = {
    "pantry": {
        "wide": (123, -21, 1.865, (-0.143, -0.065, 0.25)),
        "close": (101, -13, 1.18, (-0.028, 0.005, 0.17)),
        "macro": (125, -11, 0.76, (0.006, -0.09, 0.095)),
        "top": (90, -89.8, 1.55, (-0.04, 0.04, 0.02)),
        "follow": (133, -16, 0.57, None),
    },
    "kitchen": {
        "wide": (126, -21, 1.875, (-0.175, 0.035, 0.278)),
        "close": (124, -13, 0.72, (-0.01, 0.17, 0.11)),
        "macro": (134, -11, 0.595, (0.022, 0.176, 0.108)),
        "top": (90, -89.8, 1.60, (-0.04, 0.09, 0.07)),
        "follow": (128, -18, 0.65, None),
    },
}


def _lens(root, info, view):
    layout = info["layout"]
    shot = Shot(root, info, _LENSES[layout], view)
    return {"lens": shot, "plane_z": info.get("plane_z", 0.0)}


def render(root, steps: list[int], view: str | Dolly = "wide"):
    info = json.loads((root / "meta.json").read_text())["info"]
    yield from showcase.replay_frames(root, steps, **_lens(root, info, view))


def sample_times(root):
    """Actual monotonic timestamps, initial state followed by 2 ms solver samples."""
    info = json.loads((root / "meta.json").read_text())["info"]
    return checkpoint_map(root, info)["host_ns"].tolist()


def render_samples(root, indices: list[int], view: str | Dolly = "wide"):
    """Restore requested solver samples without stepping, prediction or interpolation."""
    if not indices:
        return
    import mujoco as mj
    import numpy as np

    from .observer import Observer
    from .trace import load_sim

    info = json.loads((root / "meta.json").read_text())["info"]
    values = checkpoint_map(root, info)["values"]
    if (
        any(type(i) is not int or not 0 <= i < len(values) for i in indices)
        or indices != sorted(set(indices))
    ):
        raise ValueError("Request strictly increasing native sample indices")
    model, data = load_sim(root)
    spec = int(mj.mjtState.mjSTATE_INTEGRATION)
    if info["integration"]["spec"] != spec or mj.mj_stateSize(model, spec) != values.shape[1]:
        raise ValueError("Incompatible MuJoCo checkpoint schema")
    with closing(Observer(model, **_lens(root, info, view))) as camera:
        for i in indices:
            state = values[i].copy()
            if not np.isfinite(state).all():
                raise ValueError("Invalid native state")
            mj.mj_setState(model, data, state, spec)
            mj.mj_forward(model, data)
            yield i, camera.draw(data)
