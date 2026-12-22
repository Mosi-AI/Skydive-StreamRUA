"""Offline evaluation only. The control adapter does not import this module."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .fixture import HZ, force
from .motion import parse
from .trace import digest
from .vision import VIEWS, Pinhole, describe

FIRST = "orange_juice_1"
MOVING = "milk_1"
HOLD_TICKS = HZ // 2


def _rows(path):
    with path.open(encoding="utf8") as lines:
        return [json.loads(line) for line in lines]


def _event(events, name, version):
    return next(
        (e for e in events if e["event"] == name and e["version"] == version), None
    )


def _object(row, name=MOVING):
    return row["state"]["audit"]["objects"][name]


def _mm(row, name=MOVING):
    return np.asarray(_object(row, name)["pos"]) * 1000


def _tcp(row):
    return np.asarray(row["state"]["eef"]) * 1000


def _both(row):
    obj = _object(row)
    return obj["left_pad"] and obj["right_pad"]


def _norm(delta):
    return float(np.linalg.norm(delta))


def _physics(rows, motor=force):
    errors = []
    before = rows[0]["state"]["sim_time"]
    for step, row in enumerate(rows):
        state = row["state"]
        samples = state["substeps"]
        external = state["qfrc_applied"]
        if (
            row["step"] != step
            or digest(state["qpos"]) != state["qpos_sha256"]
            or len(samples) != (25 if step else 0)
            or any(external[:-1])
            or external[-1] != (motor(step - 1) if step else 0.0)
            or abs(state["sim_time"] - before - step / HZ) > 1e-7
        ):
            errors.append(step)
            continue
        ns = row["begin"]
        t = before + (step - 1) / HZ
        for sample in samples:
            if (
                not ns <= sample["host_ns"] <= row["end"]
                or abs(sample["contact_time"] - t) > 1e-7
                or abs(sample["sim_time"] - t - 0.002) > 1e-7
                or len(sample["joints"]) != 7
                or len(sample["ctrl"]) != 9
            ):
                errors.append(step)
                break
            ns, t = sample["host_ns"], sample["sim_time"]
        if samples and samples[-1]["joints"] != state["joints"]:
            errors.append(step)
    return sorted(set(errors))


def pose_continuity(model, samples, hz, translations=()):
    """Reconstruct each Euler position increment from recorded endpoint velocity.

    This is an offline consistency check, not a dynamics rollout. MuJoCo's
    coordinate update also handles the quaternion part of every free joint.
    Each declared translation applies just before the corresponding interval.
    """
    import mujoco as mj

    if (
        model.opt.integrator != mj.mjtIntegrator.mjINT_EULER
        or abs(model.opt.timestep * hz - 1) > 1e-9
    ):
        raise ValueError("Incompatible checkpoint integrator")
    q = samples["values"][:, 1 : 1 + model.nq]
    v = samples["values"][:, 1 + model.nq : 1 + model.nq + model.nv]
    changes = {}
    for previous, joint, delta in translations:
        index = model.joint(joint).id
        if (
            not 0 <= previous < len(q) - 1
            or model.jnt_type[index] != mj.mjtJoint.mjJNT_FREE
            or previous in changes
        ):
            raise ValueError("Invalid external displacement record")
        changes[previous] = int(model.jnt_qposadr[index]), delta
    largest = 0.0
    worst = None
    for start in range(0, len(q) - 1, 8192):
        stop = min(start + 8192, len(q) - 1)
        expected = q[start:stop].copy()
        for previous, (address, delta) in changes.items():
            if start <= previous < stop:
                expected[previous - start, address : address + 3] += delta
        for pos, vel in zip(expected, v[start + 1 : stop + 1], strict=True):
            mj.mj_integratePos(model, pos, vel, model.opt.timestep)
        difference = np.abs(q[start + 1 : stop + 1] - expected)
        error = float(difference.max())
        if error > largest:
            largest = error
            worst = start + 1 + int(difference.argmax() // model.nq)
    return {
        "consistent": largest <= 1e-9,
        "intervals": len(q) - 1,
        "declared_translations": len(changes),
        "max_abs_qpos_error": largest,
        "worst_sample": worst,
    }


def _measurements(run_dir):
    """Recompute every visible patch from the archived metric depth and optics."""
    previous = None
    by_step = {}
    for path in sorted((run_dir / "depth").glob("*.npz")):
        step = int(path.stem)
        views = []
        with np.load(path, allow_pickle=False) as packet:
            evidence = json.loads(str(packet["evidence"]))
            for name in VIEWS:
                depth = packet[name]
                pose = packet[name + "_camera_to_arm"]
                pin = Pinhole(float(packet[name + "_focal"]), pose)
                if depth.shape != (512, 512) or not np.all(
                    np.isfinite(depth) & (depth > 0)
                ):
                    raise ValueError(f"Invalid depth at step {step}")
                views.append((pin, depth))
        if evidence["previous_step"] != (previous[0] if previous else None):
            raise ValueError("Broken sensor history")
        text, previous, records = describe(step, views, previous, profile=evidence.get("profile", "band"))
        if (
            text != evidence["measurements"]
            or json.loads(json.dumps(records)) != evidence["patches"]
        ):
            raise ValueError(f"Optical measurements differ at step {step}")
        by_step[step] = evidence
    return by_step


def _source(run_dir, seq, rows, exposures):
    """Match the policy packet to the saved raw RGB and optical depth evidence."""
    folder = run_dir / "queries" / f"{seq:04d}"
    query = json.loads((folder / "input.json").read_text())
    lines = [
        line.strip()
        for line in (folder / "raw.txt").read_text().splitlines()
        if line.strip()
    ]
    step = query["image_step"]
    depth = Path("depth") / f"{step:06d}.npz"
    evidence = exposures[step]
    with Image.open(folder / "image.png") as pic:
        rgb = hashlib.sha256(pic.convert("RGB").tobytes()).hexdigest()
    if not (
        query["seq"] == seq
        and query["kind"] == "action"
        and step == evidence["step"]
        and (
            (query["step"] == step and "freeze_ns" not in evidence)
            or (
                "freeze_ns" in evidence
                and 0 <= query["step"] - step <= 18
                and query["captured_ns"] == evidence["freeze_ns"][0]
                and evidence["analysis_ns"][1] <= query["created_ns"]
            )
        )
        and query["rgb"] == rgb == evidence["rgb"]
        and query["sensors"] == evidence["measurements"]
        and query["sensors"] in query["prompt"]
        and 0 <= step < len(rows)
    ):
        raise ValueError(f"Sensor or query mismatch at seq {seq}")
    # Association with the hidden body occurs only here, after the episode.
    xy = _mm(rows[step])[:2]
    candidates = [np.array([p["x"], p["y"]]) for p in evidence["patches"]]
    closest = min(candidates, key=lambda p: _norm(p - xy), default=None)
    measured = None
    if closest is not None and _norm(closest - xy) <= 28:
        measured = closest.tolist()
    return {
        "seq": seq,
        "version": query["version"],
        "image_step": step,
        "depth": str(depth),
        "rgb": rgb,
        "measured_xy_mm": measured,
        "audit_xy_mm": xy.tolist(),
        "raw": lines,
    }


def _commands(run_dir, rows):
    exposures = _measurements(run_dir)
    active, packets, issued = [], {}, {}
    for row in rows:
        if row["hold"]:
            continue
        seq, index = row["seq"], row["index"]
        if seq not in packets:
            packets[seq] = _source(run_dir, seq, rows, exposures)
        source = packets[seq]
        if not (
            0 <= index < len(source["raw"])
            and row["line"] == source["raw"][index]
            and row["owner"] == source["version"] == row["version"]
            and row["step"] > source["image_step"]
        ):
            raise ValueError(f"Unattributed control at {row['step']}")
        if (seq, index) not in issued:
            move = parse(row["line"])
            item = {
                **{k: v for k, v in source.items() if k != "raw"},
                "index": index,
                "line": row["line"],
                "start": row["step"],
                "command_xy_mm": [move.x, move.y],
            }
            issued[seq, index] = item
            active.append(item)
        issued[seq, index]["last"] = row["step"]
    return active


def correction(commands, limit):
    """Compare literal endpoints from different delivered views before grasp."""
    candidates = [
        c
        for c in commands
        if c["version"] == 2 and c["start"] <= limit and c["measured_xy_mm"] is not None
    ]
    reports = []
    for j, b in enumerate(candidates):
        for a in candidates[:j]:
            if (
                a["seq"] == b["seq"]
                or a["last"] > b["image_step"]
                or a["rgb"] == b["rgb"]
            ):
                continue
            old, new = (np.array(c["command_xy_mm"]) for c in (a, b))
            sensor = np.array(b["measured_xy_mm"])
            actual = np.array(b["audit_xy_mm"])
            shift = _norm(actual - a["audit_xy_mm"])
            change = _norm(new - old)
            gain = _norm(old - sensor) - _norm(new - sensor)
            reports.append(
                {
                    "earlier": [a["seq"], a["index"]],
                    "later": [b["seq"], b["index"]],
                    "image_steps": [a["image_step"], b["image_step"]],
                    "target_shift_mm": shift,
                    "old_offset_from_prior_measurement_mm": (
                        old - a["measured_xy_mm"]
                    ).tolist(),
                    "visible_shift_mm": _norm(sensor - a["measured_xy_mm"]),
                    "explicit_xy_change_mm": change,
                    "gain_to_fresh_measurement_mm": gain,
                    "new_offset_from_measurement_mm": (new - sensor).tolist(),
                    "new_offset_from_body_mm": (new - actual).tolist(),
                    "explicit_correction": shift >= 5 and change >= 3 and gain > 0,
                }
            )
    return reports


def _grasp(rows, contact_geoms):
    start = len(rows)
    while start and _both(rows[start - 1]):
        start -= 1
    grasp = rows[start] if start < len(rows) else None
    parts = set(contact_geoms["props"][MOVING])
    pads = set(contact_geoms["pads"])
    supported = []
    offsets = []
    clean_substeps = 0
    terminal = rows[-HOLD_TICKS:]
    for row in terminal:
        obj = _object(row)
        supported.append(_both(row) and not obj["mat"])
        arm = np.asarray(row["state"]["orientation"])
        offsets.append(arm.T @ (_mm(row) - _tcp(row)))
        for sample in row["state"]["substeps"]:
            touching = {
                other
                for pair in sample["pairs"]
                for geom, other in (pair, pair[::-1])
                if geom in parts
            }
            clean_substeps += int(
                pads <= touching and contact_geoms["mat"] not in touching
            )
    slip = max(_norm(p - q) for p in offsets for q in offsets)
    height = min(float(_mm(r)[2] - _mm(rows[0])[2]) for r in terminal)
    first = next((r for r in rows if _both(r)), None)
    result = {
        "first_bilateral_step": first["step"] if first else None,
        "sustained_bilateral_step": start if grasp is not None else None,
        "min_terminal_lift_mm": height,
        "slip_relative_to_hand_mm": slip,
        "terminal_two_pad_substeps": clean_substeps,
        "terminal_expected_substeps": HOLD_TICKS * 25,
        "bilateral_steps_at_end": len(rows) - start,
        "stable": (
            len(terminal) == HOLD_TICKS
            and all(supported)
            and height >= 50
            and slip < 8
            and clean_substeps == HOLD_TICKS * 25
        ),
    }
    if first is not None:
        result.update(
            first_grasp_offset_xyz_mm=(_tcp(first) - _mm(first)).tolist(),
            first_grasp_tray_speed_mm_s=1000 * first["state"]["audit"]["slide_v"],
        )
    if grasp is not None:
        result.update(
            actual_grasp_offset_xyz_mm=(_tcp(grasp) - _mm(grasp)).tolist(),
            opening_mm=grasp["state"]["opening_mm"],
            tray_speed_mm_s=1000 * grasp["state"]["audit"]["slide_v"],
        )
    return result


def _assessment(run_dir):
    rows = _rows(run_dir / "states.jsonl")
    events = _rows(run_dir / "events.jsonl")
    if not rows:
        return {"success": False, "risks": ["No recorded physics samples"]}
    info = json.loads((run_dir / "meta.json").read_text())["info"]
    bad_steps = _physics(rows)
    commands = _commands(run_dir, rows)
    grasp = _grasp(rows, info["contact_geoms"])
    end = grasp["sustained_bilateral_step"] or rows[-1]["step"]
    reports = correction(commands, end)
    explicit = any(c["explicit_correction"] for c in reports)
    first, second = (_event(events, "final", i) for i in (1, 2))
    onset = _event(events, "onset", 2)
    edit = _event(events, "interrupt", 2)
    approach, speed, shift = 0.0, 0.0, 0.0
    stale = []
    interrupted = False
    if edit is not None:
        step = edit["step"]
        at = rows[step]
        first_target = _mm(rows[0], FIRST)
        approach = _norm(_tcp(rows[0]) - first_target) - _norm(_tcp(at) - first_target)
        if step:
            speed = _norm(_tcp(at) - _tcp(rows[step - 1])) * HZ
        interrupted = (
            step > 0
            and not at["hold"]
            and not at["done"]
            and at["owner"] == 1
            and edit["prior"] == 1
            and edit["line"] == at["line"]
            and onset is not None
            and onset["step"] <= step
            and speed > 1
            and approach > 0
        )
        stale = [
            r["step"] for r in rows[step + 1 :] if not r["hold"] and r["owner"] == 1
        ]
        resting = [
            r
            for r in rows[step : end + 1]
            if _object(r)["mat"]
            and not (_object(r)["left_pad"] or _object(r)["right_pad"])
        ]
        if resting:
            shift = max(_norm((_mm(r) - _mm(at))[:2]) for r in resting)
    asr = [e["text"] if e else "" for e in (first, second)]
    checks = {
        "spoken_edit": "橙汁" in asr[0] and "牛奶" in asr[1],
        "moving_interrupt": interrupted,
        "new_authority": any(c["version"] == 2 for c in commands) and not stale,
        "physical_displacement": shift >= 20,
        "explicit_visual_correction": explicit,
        "stable_grasp": grasp["stable"],
        "unbroken_physics": not bad_steps,
    }
    return {
        "success": all(checks.values()),
        "checks": checks,
        "risks": [k for k, value in checks.items() if not value],
        "asr": asr,
        "interrupt": edit,
        "onset": onset,
        "approach_progress_mm": approach,
        "interrupt_tcp_speed_mm_s": speed,
        "supported_motion_after_edit_mm": shift,
        "stale_steps": stale,
        "invalid_physics_steps": bad_steps,
        "commands": commands,
        "corrections": reports,
        "grasp": grasp,
    }


def evaluate(run_dir: Path) -> dict:
    """Missing or impossible evidence never earns a pass."""
    try:
        return _assessment(Path(run_dir))
    except (OSError, ValueError, IndexError, KeyError, TypeError, OverflowError) as exc:
        return {"success": False, "risks": [f"{type(exc).__name__}: {exc}"]}
