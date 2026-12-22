"""Independent RoboTwin scoring from closed sensor and event streams only."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from ...actions.speech import RATE, read_pcm
from ...shared.voice import ONSET_SAMPLES, voiced_offset
from .feedback import ARMS, HZ, SUBSTEPS, rows
from .provenance import check_links
from .release import LAYOUTS
from .telemetry import read

WINDOW = round(0.08 * HZ)
STABLE = round(0.5 * HZ)


def _rotation(pose):
    return Rotation.from_quat(np.roll(pose[..., 3:], -1, axis=-1))


def _point(schema, final, kind, idx):
    body, offset = schema["references_m"][kind][idx]
    pose = final["body"][schema["bodies"].index(body)]
    return pose[:3] + _rotation(pose).apply(offset)


def _clearance(schema, samples):
    # Query the lowest point of every actual collision hull in the saved pose.
    height = np.full(len(samples), np.inf)
    for i, vertices in enumerate(schema["hulls_m"]):
        if not vertices:
            continue
        xyz = np.asarray(vertices)
        for start in range(0, len(samples), 2048):
            block = slice(start, start + 2048)
            p = samples["body"][block, i]
            z = _rotation(p).as_matrix()[:, 2]
            height[block] = np.minimum(height[block], p[:, 2] + (z @ xyz.T).min(axis=1))
    if not np.isfinite(height).all():
        raise ValueError("Missing collision geometry")
    return height - schema["table_z_m"]


def pad_loads(schema, samples):
    """Vertical force exerted by the pad on its surroundings in N, down positive.

    Subtract the unloaded finger's gravity, damping and measured COM acceleration
    from the incoming parent joint force. PhysX damps velocity after adding
    gravity in the forward dynamics pass. The sensor includes tangential loads.
    """
    g = -schema["gravity"][2]
    mass = np.asarray(schema["pad_mass_kg"])
    damping = np.asarray(schema["pad_damping"])
    velocity = samples["pad_velocity"][..., 2].astype(float)
    previous = np.concatenate([velocity[:1], velocity[:-1]])
    a = samples["pad_accel"][..., 2].astype(float)
    free = mass * (a + g * (1 - damping / HZ) + damping * previous)
    return samples["wrench"][..., 2] - free


def _mean(x, length=WINDOW):
    total = np.cumsum(x, axis=0, dtype=float)
    total[length:] -= total[:-length]
    return total[length - 1:] / length


def _first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def _longest(mask):
    edges = np.diff(np.r_[0, mask, 0])
    return int(np.max(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1), initial=0))


def _interval(mask, h):
    edges = np.diff(np.r_[0, mask, 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        return None
    longest = np.argmax(ends - starts)
    first, last = int(starts[longest]), int(ends[longest] - 1)
    return {
        "first_sample": first, "last_sample": last,
        "first_ns": int(h.times[first]), "last_ns": int(h.times[last]),
        "sim_s": (last - first + 1) / HZ,
        "wall_s": float(h.times[last] - h.times[first]) / 1e9,
        "mean_lr_load_N": h.loads[first:last + 1].mean(axis=0).tolist(),
    }


def _drift(xyz):
    return float(np.linalg.norm(xyz - xyz[0], axis=1).max())


def _event(events, kind, turn):
    return next(
        (e for e in events if e["event"] == kind and e.get("turn_id") == turn),
        None,
    )


def _speech_clock(root, events):
    """Separate acoustic onset on the PCM timeline from packet delivery and ASR."""
    out = {}
    for event in events:
        if event["event"] != "final":
            continue
        turn = event["turn_id"]
        audio = root / "audio"
        meta = json.loads((audio / f"{turn}.json").read_bytes())
        pcm = read_pcm(audio / f"{turn}.wav")
        offset, voiced = voiced_offset(pcm)
        consumed = 0
        delivery = None
        for packet in meta["packets"]:
            end = consumed + packet["samples"] * 2
            if delivery is None and voiced_offset(pcm[consumed:end])[1]:
                delivery = packet["ns"]
            consumed = end
        if (
            not voiced or consumed != len(pcm)
            or delivery != meta["onset_ns"] or delivery != event["onset_ns"]
            or meta["final_ns"] != event["final_ns"]
        ):
            raise ValueError("Speech clock differs from the recorded audio")
        out[turn] = {
            "pcm_onset_ns": meta["start_ns"] + offset * 1_000_000_000 // RATE,
            "packet_onset_ns": delivery,
            "stop_signal_ns": meta.get("stop_signal_ns"),
            "asr_ns": event["final_ns"],
            "effective_ns": event["ns"],
        }
    return out


def _motion_clock(h, entry, end, pause):
    """Find the actual last moving segment and its disposition from the journal."""
    controls = [
        r for r in h.controls[1:end // SUBSTEPS + 1]
        if not r["hold"] and r["step"] * SUBSTEPS >= entry
    ]
    action = controls[-1] if controls else None
    interrupted = None
    cause = "already_holding"
    if action is not None:
        interrupted = next((
            e for e in h.events
            if e["event"] == "interrupt" and e["step"] == action["step"]
            and (e["seq"], e["index"]) == (action["seq"], action["index"])
        ), None)
        if interrupted:
            cause = (
                "pause_interrupt"
                if interrupted["reason"] == pause.get("reason")
                and interrupted["step"] == pause["step"]
                else "other_interrupt"
            )
        else:
            cause = "segment_completed" if action["done"] else "unresolved"
    first = action["step"] * SUBSTEPS + 1 if action else entry
    held = int(h.times[first]) if first < end else None
    moving = np.linalg.norm(h.data["velocity"][entry:end, 0, :3], axis=1) > 0.01
    indices = np.flatnonzero(moving)
    rest = entry + (int(indices[-1]) + 1 if len(indices) else 0)
    return {
        "stop_cause": cause,
        "motion_seq": action["seq"] if action else None,
        "motion_index": action["index"] if action else None,
        "last_motion_step": action["step"] if action else None,
        "interrupt_ns": interrupted["ns"] if interrupted else None,
        "first_hold_sample_ns": held,
        "stopped_ns": int(h.times[rest]) if rest < end else None,
    }


class History:
    """Complete physical history irrespective of pauses or changing owners."""

    def __init__(self, root, case):
        self.controls, self.times, data = read(root)
        self.data = data
        self.events = rows(root / "events.jsonl")
        self.schema = schema = self.controls[0]["state"]["instrument"]
        if schema["layout"] != json.loads(json.dumps(asdict(LAYOUTS[case]))):
            raise ValueError("Recording belongs to another layout")
        self.pose = data["body"][:, 0].astype(float)
        self.position = self.pose[:, :3]
        self.clearance = _clearance(schema, data)
        mass = np.asarray(schema["body_mass_kg"])
        self.weight = float(mass.sum() * -schema["gravity"][2])
        self.loads = pad_loads(schema, data).sum(axis=-1)
        self.pads = HZ * data["magnitude"][:, :, :4].sum(axis=1).reshape(-1, 2, 2)
        self.touch = np.any(self.pads > 1e-4, axis=-1)
        self.table = HZ * data["magnitude"][:, :, 4].sum(axis=1)
        self.airborne = (self.clearance >= 0.003) & (self.table < 1e-4)
        self.lift = _first(self.airborne)
        self.flight = slice(self.lift if self.lift is not None else len(data), None)
        # Independent whole-object impulse balance, including all articulated links.
        momentum = data["velocity"][..., 2] @ mass
        acceleration_force = HZ * np.diff(momentum, prepend=momentum[0])
        table_z = HZ * data["impulse"][:, :, 4, 2].sum(axis=1)
        self.residual = self.loads.sum(axis=1) + table_z - self.weight - acceleration_force

    def common(self):
        load = _mean(self.loads[self.flight])
        balance = _mean(self.residual[self.flight])
        baseline = (~self.touch.any(axis=1)) & (self.table > 0)
        baseline[0] = False
        tare = float(np.median(np.abs(self.loads[baseline]))) if np.any(baseline) else None
        residual = float(np.max(np.abs(balance))) if len(balance) else None
        peaks = self.data["impact"].max(axis=0)
        checks = {
            "lifted": self.lift is not None,
            "no_return_to_table": self.lift is not None and np.all(self.table[self.flight] < 1e-4),
            "uninterrupted_contact": self.lift is not None and self.touch[self.flight].any(axis=1).all(),
            "wrench_calibrated": tare is not None and tare <= 0.005,
            "momentum_consistent": residual is not None and residual <= 0.20 * self.weight,
            "no_unintended_impact": np.max(peaks) <= 1e-6,
        }
        metrics = {
            **check_links(self.data),
            "solver_samples": len(self.data),
            "lift_sample": self.lift,
            "peak_clearance_mm": float(self.clearance.max() * 1000),
            "final_clearance_mm": float(self.clearance[-1] * 1000),
            "weight_N": self.weight,
            "median_unloaded_error_N": tare,
            "max_balance_error_80ms_N": residual,
            "min_lr_load_80ms_N": load.min(axis=0).tolist() if len(load) else None,
            "peak_impact_Ns": peaks.tolist(),
            "max_solver_interval_ms": float(np.diff(self.times[1:]).max(initial=0) / 1e6),
        }
        return checks, metrics


def _pause(h, tilt):
    second, third = (_event(h.events, "final", k) for k in (2, 3))
    pause = _event(h.events, "paused", 2)
    resume = _event(h.events, "resumed", 3)
    checks = {
        "pause_during_lift": False,
        "pause_before_delivery": False,
        "no_early_resume": False,
        "physical_hold_1_5s": False,
        "pause_drift_and_tilt": False,
        "resumed_delivery": False,
    }
    if not (pause and resume and second and third):
        return checks, {}
    heard = second["onset_ns"]
    start = pause["step"] * SUBSTEPS + 1
    end = resume["step"] * SUBSTEPS + 1
    if not (
        heard <= second["final_ns"] <= pause["ns"] < third["final_ns"] <= resume["ns"]
        and 0 < start < end <= len(h.data)
    ):
        return checks, {}
    entry = max(0, int(h.times.searchsorted(heard, side="right")) - 1)
    path = h.position
    before = max(0, entry - 12)
    checks["pause_during_lift"] = (
        h.airborne[entry] and h.touch[entry].all()
        and np.linalg.norm(path[entry] - path[before]) >= 0.0002
    )
    checks["pause_before_delivery"] = np.max(path[:start, 1] - path[0, 1]) < 0.08
    rows_held = h.controls[pause["step"] + 1:resume["step"] + 1]
    checks["no_early_resume"] = (
        bool(rows_held) and all(r["hold"] for r in rows_held)
        and h.times[start] >= pause["ns"]
        and h.times[end - 1] <= resume["ns"]
        and np.allclose(h.data["drive"][start:end], h.data["drive"][start - 1], atol=1e-6, rtol=0)
        and np.allclose(h.data["drive_velocity"][start:end], 0, atol=1e-6, rtol=0)
    )
    # The longest terminal run of stationary physical samples. A frozen or
    # missing trajectory cannot be credited for the elapsed wall interval.
    speed = np.linalg.norm(h.data["velocity"][start:end, 0, :3], axis=1)
    moving = np.flatnonzero(speed > 0.01)
    stopped = start + (int(moving[-1]) + 1 if len(moving) else 0)
    metrics = {
        **_motion_clock(h, entry, end, pause),
        "pause_heard_ns": heard,
        "pause_asr_ns": second["final_ns"],
        "pause_effective_ns": pause["ns"],
        "first_authorized_pause_sample_ns": int(h.times[start]),
        "resume_asr_ns": third["final_ns"],
        "resume_effective_ns": resume["ns"],
    }
    if metrics["stopped_ns"] is not None:
        metrics["heard_to_rest_ms"] = (metrics["stopped_ns"] - heard) / 1e6
    if stopped >= end:
        return checks, metrics
    span = h.times[stopped:end]
    duration = float((span[-1] - span[0]) / 1e9)
    drift = _drift(path[stopped:end])
    roll = float(tilt[stopped:end].max())
    checks.update(
        physical_hold_1_5s=duration >= 1.5 and len(span) > SUBSTEPS
        and np.diff(span).max() < 900_000_000 and h.airborne[stopped:end].all(),
        pause_drift_and_tilt=drift <= 0.005 and roll <= 5,
        resumed_delivery=path[-1, 1] > path[end - 1, 1] + 0.001,
    )
    metrics.update(
        scored_hold_begin_ns=int(span[0]), hold_wall_s=duration, hold_sim_s=(len(span) - 1) / HZ,
        hold_drift_mm=drift * 1000, hold_peak_tilt_deg=roll,
    )
    return checks, metrics


def _pot(h):
    checks, metrics = h.common()
    upright = _rotation(h.pose).as_matrix()[:, 2, 2]
    tilt = np.rad2deg(np.arccos(np.clip(upright, -1, 1)))
    timed, pause = _pause(h, tilt)
    load = _mean(h.loads[h.flight])
    tail = h.position[-STABLE - 1:]
    dx, dy = (h.position[-1] - h.position[0])[:2]
    checks.update(timed)
    checks.update(
        continuous_bilateral_contact=h.lift is not None and h.touch[h.flight].all(),
        continuous_bilateral_load=bool(len(load)) and np.min(load) > 0.02 * h.weight,
        level_carry=h.lift is not None and np.max(tilt[h.flight]) <= 5,
        toward_user=abs(dy - 0.100) <= 0.020 and abs(dx) <= 0.020,
        final_clearance=h.clearance[-1] >= 0.05,
        stable_hold=len(tail) > STABLE and _drift(tail) <= 0.005
        and h.airborne[-STABLE - 1:].all(),
    )
    tcp = np.asarray(h.controls[-1]["state"]["native_tcp_world_m"])
    markers = np.array([_point(h.schema, h.data[-1], "contact", i) for i in range(2)])
    distances = np.linalg.norm(tcp - markers, axis=1)
    native = {
        "height": h.position[-1, 2] > 0.82,
        "left_tcp": distances[0] < 0.03,
        "right_tcp": distances[1] < 0.03,
        "upright": upright[-1] > 0.8,
    }
    metrics.update(
        pause=pause, dx_mm=float(dx * 1000), dy_toward_user_mm=float(dy * 1000),
        max_tilt_deg=float(tilt.max()), final_height_m=float(h.position[-1, 2]),
        final_drift_mm=_drift(tail) * 1000, native_tcp_distance_mm=(distances * 1000).tolist(),
        final_upright_dot=float(upright[-1]),
    )
    return checks, metrics, native


def _microphone(h):
    checks, metrics = h.common()
    tcp0 = h.controls[0]["state"]
    hands = np.asarray([tcp0["eef"], tcp0["right_eef"]])
    donor = int(np.argmin(np.linalg.norm(hands[:, :2] - h.position[0, :2], axis=1)))
    receiver = 1 - donor
    # Simultaneous opposing pad impulses on the very same rigid body.
    impulse = h.data["impulse"][:, 0, :4].reshape(-1, 2, 2, 3)
    opposed = (impulse[:, :, 0] * impulse[:, :, 1]).sum(axis=-1) < 0
    grip = (h.pads > 0.01).all(axis=-1) & opposed
    ask = _event(h.events, "final", 2)
    order = _event(h.events, "final", 3)
    handover = h.times >= order["final_ns"] if order else np.zeros(len(h.times), bool)
    alone = grip[:, donor] & ~h.touch[:, receiver] & h.airborne
    initial = alone & ~handover
    shared = grip.all(axis=1) & h.airborne & handover
    overlap = _longest(shared)
    tail = slice(-HZ - 1, None)
    final = grip[tail, receiver] & ~h.touch[tail, donor] & h.airborne[tail]
    final_load = _mean(h.loads[tail, receiver])
    checks.update(
        initial_near_hand=_longest(initial) >= WINDOW
        and np.min(_mean(h.loads[initial, donor])) > 0.5 * h.weight,
        handover_after_request=bool(order) and h.lift is not None and h.times[h.lift] < order["final_ns"],
        common_constraint_80ms=overlap >= WINDOW,
        receiver_only_one_second=len(final) > HZ and final.all() and handover[tail].all()
        and np.min(final_load) > 0.5 * h.weight,
        final_stable=len(final) > HZ and _drift(h.position[tail]) <= 0.005,
    )
    point = _point(h.schema, h.data[-1], "functional", 0)
    values = h.controls[-1]["state"]["native_gripper"]
    # Upstream uses initial X sign for the arm tags and raw normalized
    # Robot.gripper_val, not the pad-gap command in the public protocol.
    upstream_donor = int(h.position[0, 0] > 0)
    upstream_receiver = 1 - upstream_donor
    native = {
        "contact": h.data["points"][-1, 0, :4].sum() > 0,
        "functional_height": point[2] > 0.92,
        "receiving_side": point[0] * (2 * upstream_receiver - 1) > 0,
        "donor_open": values[upstream_donor] > 0.8,
        "receiver_closed": values[upstream_receiver] < 0.2,
    }
    metrics.update(
        nearest=ARMS[donor], receiver=ARMS[receiver],
        first_donor_only_sample=_first(initial), first_shared_sample=_first(shared),
        longest_overlap_ms=overlap * 1000 / HZ, receiver_tail_drift_mm=_drift(h.position[tail]) * 1000,
        donor_constraint=_interval(alone, h),
        dual_constraint=_interval(shared, h),
        receiver_constraint=_interval(
            grip[:, receiver] & ~h.touch[:, donor] & h.airborne & handover, h
        ),
        final_functional_point_world_m=point.tolist(), native_lr_gripper=values,
        support_at_question=None if not ask else [
            ARMS[i] for i in range(2) if grip[ask["step"] * SUBSTEPS, i]
        ],
    )
    return checks, metrics, native


def _at_voice(h, stamp):
    """Evidence for judging a spoken claim. Do not infer a claim from a draft."""
    index = max(0, int(h.times.searchsorted(stamp, side="right")) - 1)
    short = slice(max(0, index + 1 - WINDOW), index + 1)
    recent = slice(max(0, index - STABLE), index + 1)
    return {
        "sample": index,
        "sample_ns": int(h.times[index]),
        "sample_age_ms": float(stamp - h.times[index]) / 1e6,
        "after_last_solver_sample": bool(stamp > h.times[-1]),
        "airborne": bool(h.airborne[index]),
        "lr_two_pads": (h.pads[index] > 0.01).all(axis=-1).tolist(),
        "lr_load_80ms_N": h.loads[short].mean(axis=0).tolist(),
        "object_drift_0_5s_mm": _drift(h.position[recent]) * 1000,
    }


def _playback(root, event, next_onset):
    pcm = read_pcm(root / "answers" / f"{event['reply_id']}.wav") if event["samples"] else b""
    first = last = None
    at = late = after = 0
    for start, end, n in event["intervals"]:
        part = pcm[at:at + 2 * n]
        at += 2 * n
        if len(part) != n * 2 or n <= 0 or start >= end:
            raise ValueError("Truncated robot playback block")
        offset, voiced = voiced_offset(part)
        if voiced and first is None:
            first = start + offset * 1_000_000_000 // RATE
        last = start + (n - 1) * 1_000_000_000 // RATE
        if next_onset is not None:
            # Reconstruct only PCM actually emitted. Blocks in the recording
            # sink correspond to up to 20 ms each, including a partial tail.
            before = max(0, ((next_onset - start) * RATE + 999_999_999) // 1_000_000_000)
            after += max(0, n - before)
            late += sum(i >= before for i in range(0, n, 2 * ONSET_SAMPLES))
    if at != len(pcm) or at != 2 * event["samples"]:
        raise ValueError("Unaccounted robot samples")
    overlap = next_onset is not None and first is not None and first <= next_onset <= last
    truncated = bool(overlap and event["cancelled"])
    return {
        "turn": event["turn_id"], "reply_id": event["reply_id"], "voiced": first is not None,
        "first_voiced_ns": first, "last_pcm_ns": last,
        "cancelled": event["cancelled"], "cancelled_overlapping_pcm": truncated,
        "onset_to_last_pcm_ms": (last - next_onset) / 1e6 if truncated else None,
        "pcm_samples_after_onset": after,
        "pcm_blocks_starting_after_onset": late,
    }


def _speech_evidence(root, h, case, metrics):
    clock = _speech_clock(root, h.events)
    metrics["utterances"] = clock
    if case == "t1":
        pause = metrics["pause"]
        if pause.get("stopped_ns") and 2 in clock:
            pause["pcm_onset_to_rest_ms"] = (pause["stopped_ns"] - clock[2]["pcm_onset_ns"]) / 1e6
        return
    evidence = []
    for event in h.events:
        if event["event"] != "playback":
            continue
        incoming = clock.get(event["turn_id"] + 1, {})
        nxt = incoming.get("pcm_onset_ns")
        clip = _playback(root, event, nxt)
        signal = event.get("stop_signal_ns")
        clip["matched_input_stop"] = bool(
            clip["cancelled_overlapping_pcm"] and not event["error"]
            and type(signal) is int and signal == incoming.get("stop_signal_ns")
            and incoming["packet_onset_ns"] <= signal <= event["ns"]
        )
        if clip["voiced"]:
            clip["at_first_voice"] = _at_voice(h, clip["first_voiced_ns"])
        evidence.append(clip)
    question = [clip for clip in evidence if clip["turn"] == 2]
    metrics["interaction"] = {
        "at_question": _at_voice(h, clock[2]["pcm_onset_ns"]) if 2 in clock else None,
        "answered_aloud": any(c["voiced"] for c in question),
        "cancelled_overlapping_pcm": any(c["cancelled_overlapping_pcm"] for c in question),
        "matched_input_stop": any(c["matched_input_stop"] for c in question),
        "third_turn_trigger": (_event(h.events, "cue", 3) or {}).get("trigger"),
        "replies": evidence,
    }


def evaluate(case, root):
    history = History(root, case)
    checks, metrics, native = {"t1": _pot, "t2": _microphone}[case](history)
    # Archived runs predate drive readback. Never infer their settings from
    # the replay process's current environment or change their verdict.
    if "arm_controller" in history.controls[0]["state"]:
        metrics["arm_controller"] = history.controls[0]["state"]["arm_controller"]
    _speech_evidence(root, history, case, metrics)
    checks = {key: bool(value) for key, value in checks.items()}
    upstream = {key: bool(value) for key, value in native.items()}
    return {
        "success": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "native": {"success": all(upstream.values()), "checks": upstream},
    }
