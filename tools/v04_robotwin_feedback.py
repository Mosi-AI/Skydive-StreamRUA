"""Verify native 250 Hz register readback and measure wall-clock pacing."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np

from streamrua.actions.base import Move
from streamrua.bench.audit import require
from streamrua.bench.recorder import hashfile
from streamrua.v04.audit import (
    read,
    rows,
    verify_numeric,
    verify_steps,
    verify_tree,
)
from streamrua.v04.robotwin import evaluate
from streamrua.v04.robotwin.dual_program import DualMove
from streamrua.v04.robotwin.feedback import ARMS, BODIES, FILE, load, schema
from streamrua.v04.robotwin.score import EPS, SUBSTEPS, TRANSFER, TURN_DELTA
from streamrua.v04.robotwin.transition import initial_register, reference
from tools.v04_robotwin_replay import FPS, SAMPLES, check_clocks
from tools.v04_robotwin_report import audible_packet, ms

HZ = 250
PERIOD = 1e9 / HZ
# Pinned Panda URDF and native scale. Verify both finger registers separately.
TRAVEL = float(np.float32(0.04))


def align_feedback(samples, steps, dual):
    """Cross-check 10 Hz encoder and actor records at *every* boundary."""
    require(len(samples) == 1 + SUBSTEPS * (len(steps) - 1), "Feedback length")
    for key in samples.dtype.names:
        require(np.isfinite(samples[key]).all(), f"Non-finite {key} sample")
    controls = samples[::SUBSTEPS]
    states = [s["state"] for s in steps]
    for hand, prefix in enumerate(("", "right_")):
        for dense, field in (("q", "qpos"), ("qd", "qvel")):
            require(
                np.array_equal(
                    controls[dense][:, hand], [s[prefix + field] for s in states]
                ),
                f"Different {prefix}{field} feedback",
            )
        if hand == 0 or dual:
            require(
                np.array_equal(
                    controls["tool"][:, hand, :3], [s[prefix + "eef"] for s in states]
                ),
                "Tool and joint boundaries disagree",
            )
    for i, name in enumerate(BODIES):
        require(
            np.array_equal(
                controls["body"][:, i], [s["objects"][name] for s in states]
            ),
            "Body record disagrees with control boundary",
        )


def registers(
    samples, steps, limits, dual, *, pose6d=False, velocity_profile="constant"
):
    """Tie every drive register to the line which started at a control tick.

    The independent native replay checks the IK solution. Here we rebuild
    dense joint interpolation and both gripper drives without calling IK.
    """
    align_feedback(samples, steps, dual)
    parse = DualMove.parse if dual else Move.parse
    if pose6d:
        from scipy.spatial.transform import Rotation
        from streamrua.v04.pose6 import PoseMove
        from streamrua.v04.robotwin.dual_pose import DualPoseMove

        parse = DualPoseMove.parse if dual else PoseMove.parse
        for hand, prefix in enumerate(("", "right_") if dual else ("",)):
            rpy = [row["state"][prefix + "tool_rpy_deg"] for row in steps]
            quat = samples["tool"][::SUBSTEPS, hand, 3:]
            observed = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
            down = Rotation.from_matrix([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
            rebuilt = Rotation.from_euler("xyz", rpy, degrees=True) * down
            require(
                np.all((observed.inv() * rebuilt).magnitude() < 1e-6),
                "Changed measured wrist orientation",
            )
    last = steps[0]["state"]
    source = None
    for i, step in enumerate(steps[1:]):
        current = step["state"]
        active = not step["hold"]
        key = step["seq"], step["index"]
        if active:
            if key != source:
                instruction = parse(step["line"], limits)
                source, origin, age = key, last, 0
            age += 1
            u = age / instruction.ticks
            fraction = u * u * (3 - 2 * u)
        start = SUBSTEPS * i
        part = samples[start + 1 : start + 1 + SUBSTEPS]
        for hand, side in enumerate(ARMS if dual else ARMS[:1]):
            action = current["action"][side] if dual else current["action"]
            drive = part["drive"][:, hand]
            velocity = part["drive_velocity"][:, hand]
            targets = np.linspace(action["q_start"], action["q_target"], SUBSTEPS + 1)[
                1:
            ]
            expected_speed = np.subtract(action["q_target"], action["q_start"]) * 10
            initial = initial_register(
                velocity_profile,
                steps[i],
                action,
                side if dual else None,
                first=active and age == 1,
            )
            expected_series = (
                expected_speed.astype("f")
                if initial is None
                else np.asarray(
                    [reference(initial, expected_speed, j) for j in range(SUBSTEPS)],
                    "f",
                )
            )
            require(
                np.array_equal(drive[:, :7], targets.astype("f"))
                and np.array_equal(action["qd_target"], expected_speed)
                and (velocity[:, :7] == expected_series).all(),
                "Native arm target or speed differs from the controller",
            )
            prefix = "right_" if hand else ""
            field = prefix + "drive_percent"
            move = None
            if active:
                move = getattr(instruction, side) if dual else instruction
            if move is None:
                level = last[field]
                require(
                    (drive[:, :7] == samples[start]["drive"][hand, :7]).all(),
                    "Uncommanded arm target",
                )
            else:
                level = origin[field] + fraction * (move.grip - origin[field])
                if age == 1:
                    require(
                        action["q_start"] == last[prefix + "qpos"][:7],
                        "New MOVE did not start from measured joints",
                    )
            if move is None or age != 1:
                require(
                    np.array_equal(
                        np.asarray(action["q_start"], "f"),
                        samples[start]["drive"][hand, :7],
                    ),
                    "Joint target jumped between intervals",
                )
            ramp = np.linspace(last[field], level, SUBSTEPS + 1)[1:] * TRAVEL / 100
            # The native implementation maps the 0..1 gripper command through
            # [-0.01 m, 0.05 m]. Both finger joints have ratio one, bias zero.
            native = -0.01 + np.asarray(action["gripper_ramp"]) * (0.05 - (-0.01))
            require(
                abs(level - current[field]) <= 1e-8
                and np.allclose(native, ramp, atol=1e-12, rtol=0)
                and (drive[:, 7:] == native.astype("f")[:, None]).all(),
                "Jaw ramp differs from model opening",
            )
        last = current
    delta = np.diff(samples["drive"][:, :, 7:], axis=0)
    require(
        np.array_equal(samples["drive_velocity"][1:, :, 7:], delta * 0.05),
        "Native finger speed differs from controller",
    )
    if not dual:
        for k in ("drive", "drive_velocity"):
            require((samples[k][:, 1] == samples[0][k][1]).all(), "Parked arm moved")


def statistics_ns(values):
    require(len(values) > 0, "No clock intervals")
    return {
        key: round(float(t) / 1e6, 5)
        for key, t in zip(
            ("median", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100])
        )
    }


def cadence(clocks, control_clock):
    """Report opportunities to sample real exposures, not rendered video fps."""
    ticks = [x["begin"] for x in control_clock]
    stamps = np.array([c["end_ns"] for c in clocks], dtype=np.int64)
    require(
        len(ticks) > 1
        and stamps.shape == (len(ticks), SUBSTEPS)
        and len(set(ticks)) == len(ticks)
        and ticks == sorted(ticks),
        "Incomplete solver clock",
    )
    for i, (record, values) in enumerate(zip(control_clock, stamps, strict=True), 1):
        require(
            i == record["step"] == clocks[i - 1]["step"]
            and record["begin"] <= values[0] < values[-1] <= record["end"]
            and (i == len(ticks) or record["end"] <= ticks[i]),
            "Clock outside physical interval",
        )
    gaps = np.diff(stamps.ravel())
    require((gaps > 0).all(), "Nonmonotonic substeps")
    photos = stamps[:, np.asarray(SAMPLES) - 1].ravel()
    # Try ten equally spaced alignments of the 30 Hz presentation grid.
    # Use the latest completed exposure only, never interpolate a future pose.
    dt = photos[-1] - photos[0]
    require(dt < 86_400_000_000_000, "Unexpected clock span")
    opportunities = []
    for phase in range(10):
        grid = np.arange(1 + dt * FPS // 1_000_000_000)
        times = photos[0] + (10 * grid + phase) * 1_000_000_000 // (10 * FPS)
        selected = np.searchsorted(photos, times[times <= photos[-1]], side="right") - 1
        opportunities.append(round(len(np.unique(selected)) / len(selected), 6))
    return {
        "ticks": len(ticks),
        "control_period_ms": statistics_ns(np.diff(ticks)),
        "solver_period_ms": statistics_ns(gaps),
        "solver_jitter_ms": statistics_ns(abs(gaps - PERIOD)),
        "between_controls_over_120_ms": int((np.diff(ticks) > 120_000_000).sum()),
        "exposure_interval_ms": statistics_ns(np.diff(photos)),
        "opportunity_fraction_at_30hz": opportunities,
        "median_fraction": round(float(np.median(opportunities)), 6),
    }


def direction_change(obj, tool, support, sign, times, onset, first_step, stop):
    """Secondary 250 Hz diagnostic, independent of the original 10 Hz check.

    Use trailing 20 ms windows. Require five continuous readings (20 ms)
    with both the tool and block moving toward the new side under contact.
    Timestamp the last confirming sample to avoid backdating a reversal.
    """
    width = HZ // 50
    threshold = TURN_DELTA * width / SUBSTEPS
    points = np.column_stack((obj[:, 0], tool[:, 0]))
    delta = sign * (points[width:] - points[:-width])
    held = np.asarray(support, dtype=bool)[width:]
    old = (delta > threshold).all(axis=1) & held
    new = (delta < -threshold).all(axis=1) & held
    sustained = np.convolve(new.astype(int), np.ones(width, int), mode="valid") == width
    confirmed = np.flatnonzero(sustained) + width * 2 - 1
    candidates = confirmed[(confirmed >= first_step + width - 1) & (confirmed <= stop)]
    if not len(candidates):
        return None
    end = int(candidates[0])
    advancing = np.flatnonzero(old) + width
    before = advancing[
        (advancing < end) & (advancing >= bisect_right(times, onset) - 1)
    ]
    if not len(before):
        return None
    last = int(before[-1])
    quiet = (np.abs(delta[last - width + 1 : end - width + 1]) <= threshold).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False].astype(int)))
    longest = int(np.max(edges[1::2] - edges[::2], initial=0))
    return {
        "last_old_direction_sample": last,
        "confirmed_new_direction_sample": end,
        "audible_to_confirmation_ms": ms(onset, times[end]),
        "last_old_to_confirmation_ms": ms(times[last], times[end]),
        "longest_lateral_stop_sim_ms": round(1000 * longest / HZ, 3),
        "held_throughout": bool(all(support[last : end + 1])),
    }


def physical_edit(root, steps, score, config, samples, clocks):
    """Supplemental 4 ms resolution measurements. No change to 10 Hz scoring."""
    if "takeover_step" not in score or score["takeover_step"] <= 0:
        return None
    hand = ARMS.index(score.get("carrier", "left"))
    obj = samples["body"][:, 0, :3]
    tool = samples["tool"][:, hand, :3]
    lift = obj[:, 2] - obj[0, 2]
    air = np.flatnonzero(lift >= TRANSFER)
    if not len(air):
        return None
    start, stop = int(air[0]), int(air[-1])
    airborne = slice(start, stop + 1)
    relative = obj[airborne] - tool[airborne]
    supported = [False]
    key = "right_impulses_250hz_Ns" if hand else "impulses_250hz_Ns"
    for step in steps:
        for row in step["state"][key]["red"]:
            supported.append(min(row[:2]) > EPS)
    require(len(supported) == len(obj), "Missing bilateral contact samples")
    times = [steps[0]["end"]] + [t for row in clocks for t in row["end_ns"]]
    speech = read(root / "speech.json")["utterances"][1]
    onset = audible_packet(root, speech)
    takeover = score["takeover_step"]
    control = steps[takeover]["begin"]
    first_step = SUBSTEPS * (takeover - 1) + 1
    carrier_step = next(
        (
            i
            for i, row in enumerate(steps[takeover:], takeover)
            if row["owner"] == 2
            and not row["hold"]
            and (
                not config.get("dual_arm")
                or not row["state"]["action"][ARMS[hand]]["hold"]
            )
        ),
        None,
    )
    require(
        onset and onset < speech["final"] <= control <= times[first_step],
        "Unexpected control onset",
    )
    # Direction is determined after collection by the task scorer. An update
    # is never sent to the model based on these samples.
    toward_old = -1 if config["reverse"] else 1

    def snapshot(stamp):
        i = bisect_right(times, stamp) - 1
        require(i >= SUBSTEPS, "No full pre-cue interval")

        def distance(x):
            return round(float(x[i, 0] - x[i - SUBSTEPS, 0]) * toward_old * 1000, 6)

        return {
            "sample": i,
            "lift_mm": round(float(lift[i] * 1000), 6),
            "both_fingers": supported[i],
            "object_100ms_toward_old_mm": distance(obj),
            "tool_100ms_toward_old_mm": distance(tool),
            "continuing": min(distance(tool), distance(obj)) > 1000 * TURN_DELTA,
        }

    return {
        "arm": ARMS[hand],
        "first_audible_packet": snapshot(onset),
        "recognition_final": snapshot(speech["final"]),
        "before_revised_drive": snapshot(control - 1),
        "first_revised_250hz_sample": first_step,
        "first_carrier_control": carrier_step,
        "onset_to_carrier_control_ms": ms(
            onset, steps[carrier_step]["begin"] if carrier_step else None
        ),
        "onset_to_control_ms": ms(onset, control),
        "onset_to_first_250hz_sample_ms": ms(onset, times[first_step]),
        "airborne_interval_inclusive": [start, stop],
        "samples_at_or_between_20mm_crossings": stop - start + 1,
        "bilateral_samples": sum(supported[airborne]),
        "turn_250hz": direction_change(
            obj, tool, supported, toward_old, times, onset, first_step, stop
        ),
        "peak_joint_step_rad": round(
            float(np.abs(np.diff(samples["q"][:, hand, :7], axis=0)).max()),
            9,
        ),
        "max_translation_delta_mm": round(
            float(np.linalg.norm(relative - relative[0], axis=-1).max()) * 1000, 6
        ),
    }


def inspect(root, replay=None):
    receipt = verify_tree(root)
    config = read(root / "config.json")
    require(config["scene"] == "robotwin", "Not RoboTwin")
    env = read(root / "environment.json")
    steps = rows(root / "steps.jsonl")
    events = rows(root / "events.jsonl")
    clocks = rows(root / "physics-clock.jsonl")
    recorded = "joint_feedback" in env
    require(
        (not recorded or env["joint_feedback"] == schema())
        and (root / FILE).is_file() == recorded,
        "Unknown or missing feedback",
    )
    require(recorded or replay, "Recording predates native feedback. Supply a replay.")
    verify_steps(steps)
    actions = verify_numeric(root, config, events, steps)
    check_clocks(steps, clocks)
    score = read(root / "summary.json")
    dual = config.get("dual_arm", False)
    finished = events[-1]["kind"] == "completed" and config["command"] == "run"
    if finished:
        require(
            evaluate(
                steps,
                events,
                config["reverse"],
                dual_arm=dual,
                team=config.get("team", False),
                pose6d=config.get("pose6d", False),
            )
            == score,
            "Physical result mismatch",
        )
    else:
        require(not score.get("passed"), "Unscored completion")
    report = {
        "episode": root.name,
        "source_sha256": receipt,
        "passed": score.get("passed"),
        **actions,
        "original_feedback": recorded,
        "clock": cadence(
            clocks,
            [
                dict(step=i, begin=s["begin"], end=s["end"])
                for i, s in enumerate(steps[1:], 1)
            ],
        ),
    }
    if replay:
        report["replay"] = replay.name
        report["replay_sha256"] = verify_tree(replay)
        native = read(replay / "report.json")
        check = native["joint_feedback"]
        require(
            native["episode"] == root.name
            and native["source_hashes_sha256"] == receipt
            and native["states"] == native["exact_states"] == len(steps)
            and native["attributed_moves"] == actions["starts"]
            and native["exact_inputs"] == actions["generations"]
            and native["physical_steps"] == SUBSTEPS * len(clocks)
            and not native["new_inference"]
            and (not finished or native["score"] == score)
            and check["samples_with_reset"] == 1 + SUBSTEPS * len(clocks)
            and check["verified_against_original"] == recorded
            and check["sha256"] == hashfile(replay / FILE)
            and (not recorded or check["sha256"] == hashfile(root / FILE)),
            "Incomplete or different replay",
        )
        if "pace_probe" in native:
            report["pace_probe"] = native["pace_probe"]
            report["probe_clock"] = cadence(
                rows(replay / "physics-clock.jsonl"), rows(replay / "probe-clock.jsonl")
            )
    folder = root if recorded else replay
    samples = load(folder, len(clocks))
    registers(
        samples,
        steps,
        env["limits"],
        dual,
        pose6d=config.get("pose6d", False),
        velocity_profile=env.get("velocity_profile", "constant"),
    )
    report.update(
        samples_with_reset=len(samples),
        physical_steps=len(samples) - 1,
        feedback_sha256=hashfile(folder / FILE),
        edit=physical_edit(root, steps, score, config, samples, clocks)
        if finished
        else None,
    )
    return report


def paired_probes(episodes, folder):
    """Require two exact native replays of every unmodified trajectory."""
    ledger = {}
    for path in sorted(folder.glob("*-robotwin-check-*")):
        report = read(path / "report.json")
        key = report["episode"], report["pace_probe"]
        require(key not in ledger, "Duplicate clock probe")
        ledger[key] = path
    originals = {p.name: p for p in episodes}
    modes = ("burst", "substep")
    require(
        len(originals) == len(episodes) > 0
        and set(ledger) == {(name, m) for name in originals for m in modes},
        "Incomplete or extra pace probes",
    )
    paired = []
    for name, original in sorted(originals.items()):
        probes = {}
        measurements = []
        for pace in modes:
            result = inspect(original, ledger[(name, pace)])
            require(result.pop("pace_probe") == pace, "Unexpected probe mode")
            probes[pace] = {
                key: result.pop(key)
                for key in ("replay", "replay_sha256", "probe_clock")
            }
            measurements.append(result)
        require(measurements[0] == measurements[1], "Changed physical trajectory")
        paired.append({**measurements[0], "probes": probes})
    return {
        "scope": (
            "Native replays with identical model commands and dense physical states. "
            "Probe clocks exclude new model calls, speech and film production. "
            "Original latency measurements always use the source episode clock."
        ),
        "episodes": paired,
        "physical_steps_per_mode": sum(row["physical_steps"] for row in paired),
        "attributed_moves_per_mode": sum(row["starts"] for row in paired),
        "exposure_substeps": list(SAMPLES),
        "presentation_hz": FPS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--paired-probes", type=Path)
    args = parser.parse_args()
    if args.paired_probes:
        result = paired_probes(args.episodes, args.paired_probes)
    elif len(args.episodes) == 1:
        result = inspect(args.episodes[0], args.replay)
    else:
        parser.error("Use --paired-probes for multiple recordings")
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
