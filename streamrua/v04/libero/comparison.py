"""Pair independent resident runs by protocol and episode order. Never discard a failed trial."""

from __future__ import annotations

import json
import math
import tarfile
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from statistics import median

from ...bench.recorder import hashes, hashfile
from . import audit, evidence, kernels, report
from .services import save

PROTOCOL = (
    "model",
    "seed",
    "lang",
    "reverse",
    "series",
    "upstream",
    "profile",
    "layout",
    "limit",
    "turns",
    "timeout",
    "budget",
    "trigger_mm",
    "memory",
    "review",
    "focus",
    "interpret",
    "stream",
    "prefetch",
    "cancel_on_voice",
    "alternative_score",
)
# Missing switches on older recordings preserve the historical behavior.
OPTION_DEFAULTS = {
    "check_release": False,
    "inspect_result": False,
    "observations_only": False,
    "anticipate_sam": False,
    "trace_values": False,
    "require_speed": False,
    "require_pose": False,
    "explicit_motion": False,
    "motion_signatures": False,
    "pose_signatures": False,
    "return_errors": False,
    "return_on_rejection": False,
    "verify_separation": False,
    "review_tokens": None,
    "review_camera_only": False,
    "review_motion": False,
    "pause_on_voice": False,
    "parallel_cameras": False,
    "background_wrist": False,
    "raster_threads": 4,
}
CONTROL = {
    "streamrua/v04/voice.py",
    "streamrua/v04/telemetry.py",
    "tools/v04_libero.sh",
    "streamrua/actions/speech.py",
    *(
        "streamrua/v04/libero/" + file + ".py"
        for file in (
            "__main__",
            "session",
            "world",
            "records",
            "sam_cpu",
            "services",
            "dialogue",
            "recall",
            "anticipation",
            "sam_frame",
            "arguments",
            "validation",
            "pose",
            "gripper_view",
            "sensors",
            "market",
            "transport",
        )
    ),
}
METRICS = (
    "speech_ms",
    "ttft_ms",
    "final_to_token_ms",
    "final_to_motion_output_ms",
    "final_to_motion_call_ms",
    "final_to_control_ms",
    "speech_to_control_ms",
    "first_packet_to_control_ms",
    "onset_to_control_ms",
    "final_to_direction_ms",
    "speech_to_direction_ms",
    "speech_to_cancel_ms",
    "onset_to_cancel_ms",
    "cancel_to_seen_ms",
    "cancel_to_ack_ms",
    "cancel_to_driver_ms",
)


def sources(file):
    """Compare the source bytes without extraction or importing recorded code."""
    contents = {}
    with tarfile.open(file, "r:gz") as data:
        for record in data:
            evidence.require(
                record.isfile() and record.size <= 8 << 20, "Unexpected snapshot member"
            )
            with data.extractfile(record) as f:
                contents[record.name] = sha256(f.read()).hexdigest()
    return contents


def board_ids(checkpoint):
    """Ordered physical devices. Old one-board recordings only specify gpu."""
    primary = checkpoint["gpu"]["uuid"]
    standard = [primary]
    group = checkpoint.get("gpu_group", standard)
    evidence.require(isinstance(group, list) and group, "Expected a GPU group")
    devices = [item.get("uuid") if isinstance(item, dict) else item for item in group]
    evidence.require(
        all(isinstance(card, str) and card for card in devices)
        and devices[0] == primary
        and len(set(devices)) == len(devices),
        "Invalid ordered GPU group",
    )
    if "tensor_parallel" in checkpoint:
        evidence.require(
            int(checkpoint["tensor_parallel"]) == len(devices),
            "GPU group does not match tensor parallelism",
        )
    return devices


def startup_times(times):
    """Keep each service duration independent when its initialization overlaps."""
    begin = times["begin_ns"]
    model, sam = times["policy_ready_ns"], times["sam3_ready_ns"]
    model_start = times.get("policy_begin_ns", begin)
    sam_start = times.get("sam3_begin_ns", model)
    ready = times.get("ready_ns", sam)
    evidence.require(
        begin <= model_start <= model <= ready
        and begin <= sam_start <= sam <= ready
        and ready == max(model, sam)
        and (times.get("parallel") or model <= sam_start),
        "Inconsistent startup clocks",
    )
    return {
        **times,
        "policy_ms": audit.ms(model_start, model),
        "sam3_ms": audit.ms(sam_start, sam),
        "total_ms": audit.ms(begin, ready),
        "overlap_ms": round(
            max(0, min(model, sam) - max(model_start, sam_start)) * 1e-6, 3
        ),
    }


def initial_sensors(folder):
    """Compare the first RGB-D packets and calibration, independent of wall time."""
    events = folder / "events.jsonl"
    if not events.is_file():
        return None
    with events.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "sensors" and event["step"] == 0:
                views = {key: event[key] for key in ("rgb", "depth", "calibration")}
                return sha256(json.dumps(views, sort_keys=True).encode()).hexdigest()
    return None


def series(root, physics):
    evidence.check_hashes(root)
    members = audit.read(root / "summary.json").get("episodes")
    evidence.require(
        members
        and all(
            Path(name).name == name and "conversation-" in name for name in members
        ),
        "Expected an ordered completed series",
    )
    checkpoint, sam = (
        audit.read(root / "checkpoint.json"),
        audit.read(root / "sam3.json"),
    )
    startup = None
    if (root / "startup.json").exists():
        startup = startup_times(audit.read(root / "startup.json"))
    entries = []
    shared = root / "source.tar.gz"
    snapshots = (
        [sources(shared)]
        if shared.is_file()
        else [sources(root / name / "source.tar.gz") for name in members]
    )
    for item in members:
        folder = root / item
        result = report.trial(folder, root, physics)
        config = report.configuration(folder)
        kernels.verify_precision(config, checkpoint)
        key = {k: config.get(k) for k in PROTOCOL}
        key["layout"] = config.get("layout", "stock")
        key["historical_speed_hint"] = config.get("historical_speed_hint", True)
        key.update({k: config.get(k, value) for k, value in OPTION_DEFAULTS.items()})
        if config.get("sam_frame_cache"):
            key["sam_frame_cache"] = True
        key["model_sha256"] = checkpoint["shards"]
        key["model_dtype"] = checkpoint["dtype"].removeprefix("torch.")
        key["model_gpu"] = checkpoint["device"]
        key["sam3_sha256"] = sam["sha256"]
        key["sam3_device"] = (
            "same" if config["sam3_device"] == "same" else sam["device"]
        )
        if (folder / "speech.json").exists():
            spoken = audit.read(folder / "speech.json")
            key["audio"] = [(u["pcm_sha256"], u["text"]) for u in spoken["utterances"]]
            key["asr"] = spoken["recognizer"]["files"]
        if (folder / "steps.jsonl").exists():
            with (folder / "steps.jsonl").open(encoding="utf-8") as f:
                initial = json.loads(next(f))
            key["initial_state"] = sha256(
                json.dumps(
                    {k: initial[k] for k in ("qpos", "qvel", "ctrl", "joints", "eef")},
                    sort_keys=True,
                ).encode()
            ).hexdigest()
        initial_prompt = folder / "q001/prompt.txt"
        key["initial_sensors"] = initial_sensors(folder)
        key["first_prompt"] = (
            hashfile(initial_prompt) if initial_prompt.exists() else None
        )
        entries.append({"protocol": key, "result": result})
    first = entries[0]["result"].get("current", {}).get("timings", [])
    return {
        "series": root.name,
        "hashes_sha256": hashfile(root / "hashes.json"),
        "backend": checkpoint["backend"],
        "board": checkpoint["gpu"]["uuid"],
        "boards": board_ids(checkpoint),
        "attention": checkpoint.get("attention"),
        "quantization": checkpoint.get("quantization"),
        "quantization_mode": checkpoint.get("quantization_mode"),
        "input_embedding_device": checkpoint.get("input_embedding_device"),
        "stable_vision": checkpoint.get("stable_vision", False),
        "session_lookup": checkpoint.get("session_lookup", 0),
        "session_prefix": checkpoint.get("session_prefix", False),
        "sam3_board": sam.get("gpu"),
        "startup": startup,
        "warmup": checkpoint.get("warmup"),
        "first_request": first[0] if first else None,
        "episodes": entries,
        "cohort": report.summarize([e["result"] for e in entries]),
        "sources": snapshots[0],
        "shared_snapshot": shared.is_file(),
        "varying_sources": sorted(
            k for k in set().union(*snapshots) if len({s.get(k) for s in snapshots}) > 1
        ),
    }


def measurement(value):
    return type(value) in (int, float) and math.isfinite(value)


def paired_metric(pairs, field):
    """An edit is included only when its two measurements exist. Missing pairs stay visible."""
    timed = [
        (a[field], b[field])
        for a, b in pairs
        if measurement(a.get(field)) and measurement(b.get(field))
    ]
    left = median(a for a, _ in timed) if timed else None
    right = median(b for _, b in timed) if timed else None
    return {
        "samples": len(timed),
        "missing": len(pairs) - len(timed),
        "reference_median": round(left, 3) if timed else None,
        "candidate_median": round(right, 3) if timed else None,
        "reference_p90": report.p90(a for a, _ in timed),
        "candidate_p90": report.p90(b for _, b in timed),
        "candidate_faster": sum(b < a for a, b in timed),
        "reduction_pct": round(100 * (left - right) / left, 3) if left else None,
    }


def onset_checks(reference, candidate, matched, lost, edits):
    """Only award a speech-onset speedup for complete, replayed paired trials."""
    episodes = [*reference["episodes"], *candidate["episodes"]]
    controls = [control_digest(run) for run in (reference, candidate)]
    times = [
        [row[side].get("onset_to_control_ms") for row in edits] for side in (0, 1)
    ]
    complete = bool(edits) and all(
        measurement(t) and t > 0 for clock in times for t in clock
    )
    # Compare the medians before rounding for publication. A 29.9996% gain
    # displayed as 30.000% cannot clear the threshold.
    faster = False
    if complete:
        old, new = (median(Decimal(str(t)) for t in clock) for clock in times)
        faster = new * 10 <= old * 7
    return {
        "matched_protocol": matched,
        "same_control_source": bool(controls[0] and controls[0] == controls[1]),
        "recorded_inputs": all(
            all(
                ep["protocol"].get(k)
                for k in ("initial_state", "initial_sensors", "first_prompt", "asr")
            )
            and len(ep["protocol"].get("audio", [])) == 3
            for ep in episodes
        ),
        "verified_replay": all(
            ep["result"].get("physics", {}).get("states_verified")
            == ep["result"].get("current", {}).get("steps", 0) + 1
            and ep["result"].get("physics", {}).get("sensor_pairs_verified", 0) > 0
            for ep in episodes
        ),
        "no_stale_control": all(
            ep["result"].get("current", {}).get(k) == 0
            for ep in episodes
            for k in ("prior_owner_steps_after_asr", "stale_new_calls")
        ),
        "successful_reference": any(
            ep["result"].get("passed") for ep in reference["episodes"]
        ),
        "no_lost_success": not lost,
        "complete_onset_clocks": complete,
        "median_reduction_at_least_30_pct": faster,
    }


def match(reference, candidate):
    a, b = reference["episodes"], candidate["episodes"]
    changed = sorted(
        key
        for key in reference["sources"].keys() | candidate["sources"].keys()
        if reference["sources"].get(key) != candidate["sources"].get(key)
    )
    discrepancies = []
    different_fields = set()
    if len(a) != len(b):
        discrepancies.append("series length")
    edits, rows, lost, gained = [], [], [], []
    for i, (baseline, current) in enumerate(zip(a, b), 1):
        x = OPTION_DEFAULTS | baseline["protocol"]
        y = OPTION_DEFAULTS | current["protocol"]
        mismatched = sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k))
        if mismatched:
            different_fields.update(mismatched)
            discrepancies.append(f"episode {i} differs in {', '.join(mismatched)}")
        r, c = baseline["result"], current["result"]
        if any(
            "verification_error" in trial or not trial.get("scored") for trial in (r, c)
        ):
            discrepancies.append(f"episode {i} could not be verified")
        if r.get("passed") and not c.get("passed"):
            lost.append(i)
        if c.get("passed") and not r.get("passed"):
            gained.append(i)
        left, right = [
            {t["version"]: t for t in trial.get("current", {}).get("timings", [])}
            for trial in (r, c)
        ]
        for turn in (2, 3):
            before, after = left.get(turn, {}), right.get(turn, {})
            edits.append((before, after))
            rows.append(
                {
                    "episode": i,
                    "version": turn,
                    "reference": before,
                    "candidate": after,
                    "reference_passed": bool(r.get("passed")),
                    "candidate_passed": bool(c.get("passed")),
                }
            )
    metrics = {field: paired_metric(edits, field) for field in METRICS}
    matched = not discrepancies
    unstable = set(reference.get("varying_sources", [])) | set(
        candidate.get("varying_sources", [])
    )
    same_source = not CONTROL.intersection(unstable | set(changed))
    same_boards = (
        reference.get("boards", [reference["board"]])
        == candidate.get("boards", [candidate["board"]])
        and reference["sam3_board"] == candidate["sam3_board"]
    )
    latency = metrics["final_to_control_ms"]
    precision_changed = any(
        reference.get(k) != candidate.get(k)
        for k in ("quantization", "quantization_mode")
    )
    valid = (
        matched
        and same_source
        and not precision_changed
        and any(t["reference_passed"] for t in rows)
        and not latency["missing"]
        and latency["reduction_pct"] is not None
    )
    checks = onset_checks(reference, candidate, matched, lost, edits)
    quantized_target = (
        precision_changed
        and not reference.get("quantization")
        and candidate.get("quantization") == "fp8"
        and candidate.get("quantization_mode") == "online"
        and reference.get("backend") == candidate.get("backend") == "vllm"
        and same_boards
        and all(checks.values())
    )
    if precision_changed:
        checks["same_precision"] = False
    return {
        "matched": matched,
        "protocol_errors": discrepancies,
        "different_protocol_fields": sorted(different_fields),
        "same_control_source": same_source,
        "changed_files": changed,
        "same_boards": same_boards,
        "precision_changed": precision_changed,
        "meets_quantized_onset_target": quantized_target,
        "metrics": metrics,
        "lost_successes": lost,
        "gained_successes": gained,
        # Keep the legacy ASR-final result and its denominator for archived reports.
        "meets_target_clock": "final_to_control_ms",
        "meets_target": bool(valid and not lost and latency["reduction_pct"] >= 30),
        "meets_onset_target_clock": "onset_to_control_ms",
        "meets_onset_target": all(checks.values()),
        "onset_checks": checks,
        "edits": rows,
    }


def compare(reference, candidate, target, physics=False):
    roots = [Path(x).resolve() for x in (reference, candidate)]
    evidence.require(roots[0] != roots[1], "Pass two independent series")
    records = [series(path, physics) for path in roots]
    return publish(records, target)


CONTROL_CLOCKS = (
    "speech_to_control_ms",
    "first_packet_to_control_ms",
    "onset_to_control_ms",
    "final_to_control_ms",
)
PRIMARY_CLOCKS = (*CONTROL_CLOCKS, "final_to_direction_ms")


def control_pairs(rows):
    """Expose every edit and the joint sample shared across all four control clocks."""
    pairs, complete = [], []
    for row in rows:
        item = {
            key: row[key]
            for key in ("episode", "version", "reference_passed", "candidate_passed")
        }
        for side in ("reference", "candidate"):
            item[side] = {key: row[side].get(key) for key in CONTROL_CLOCKS}
        item["complete"] = all(
            measurement(value)
            for side in ("reference", "candidate")
            for value in item[side].values()
        )
        if item["complete"]:
            complete.append((item["reference"], item["candidate"]))
        pairs.append(item)
    return {
        "samples": len(complete),
        "missing": len(rows) - len(complete),
        "metrics": {key: paired_metric(complete, key) for key in CONTROL_CLOCKS},
        "edits": pairs,
    }


def control_digest(series):
    """Hash control source contents independently of tar headers and backend code."""
    if CONTROL.intersection(series.get("varying_sources", [])):
        return None
    files = {key: value for key, value in series["sources"].items() if key in CONTROL}
    if not files:
        return None
    data = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def paired_summary(reference, candidate, comparison):
    """Numeric audit for publication. No prompts, private paths, driver IDs or raw audio."""
    grouped = {"seed": {}, "lang": {}, "reverse": {}}
    for index, episode in enumerate(reference["episodes"], 1):
        profile = episode["protocol"]
        for name, values in grouped.items():
            key = profile.get(name)
            if name == "reverse":
                key = "reverse" if key else "forward"
            values.setdefault(str(key), []).append(index)

    def group(indices):
        pairs = [row for row in comparison["edits"] if row["episode"] in indices]
        timings = [(row["reference"], row["candidate"]) for row in pairs]
        return {
            "trials": len(indices),
            "reference_passed": sum(
                row["reference_passed"] for row in pairs if row["version"] == 2
            ),
            "candidate_passed": sum(
                row["candidate_passed"] for row in pairs if row["version"] == 2
            ),
            "metrics": {
                field: paired_metric(timings, field) for field in PRIMARY_CLOCKS
            },
        }

    def describe(series):
        setup = series["episodes"][0]["protocol"]
        results = [ep["result"] for ep in series["episodes"]]
        scores = [r["current"] for r in results if "current" in r]
        return {
            "series": series["series"],
            "series_sha256": series["hashes_sha256"],
            "control_sha256": control_digest(series),
            "backend": series["backend"],
            "quantization": series.get("quantization"),
            "quantization_mode": series.get("quantization_mode"),
            "memory": setup.get("memory"),
            "historical_speed_hint": setup.get("historical_speed_hint"),
            **{k: setup.get(k, value) for k, value in OPTION_DEFAULTS.items()},
            "model_gpus": len(series.get("boards", [series["board"]])),
            "host_embeddings": series.get("input_embedding_device") == "cpu",
            "stable_vision": series.get("stable_vision", False),
            "session_lookup": series.get("session_lookup", 0),
            "session_prefix": series.get("session_prefix", False),
            **{
                k: series["cohort"][k]
                for k in ("trials", "passed", "physical_pass", "verified")
            },
            "verified_states": sum(
                r.get("physics", {}).get("states_verified", 0) for r in results
            ),
            "verified_sensor_pairs": sum(
                r.get("physics", {}).get("sensor_pairs_verified", 0) for r in results
            ),
            **{
                k: sum(score[k] for score in scores)
                for k in (
                    "cancelled_inference",
                    "interrupted_moves",
                    "prior_owner_steps_after_asr",
                    "stale_new_calls",
                    "aim_pass",
                    "steering_pass",
                )
            },
            "episodes": [Path(r["episode"]).name for r in results],
        }

    return {
        "scope": "Custom LIBERO Continuous Conversation. Observations are the two corrections per episode.",
        "unit": "Host milliseconds. P90 linearly interpolates at 0.9 × (n − 1), using zero-based indices.",
        "reference": describe(reference),
        "candidate": describe(candidate),
        **{
            k: comparison[k]
            for k in (
                "matched",
                "different_protocol_fields",
                "same_control_source",
                "same_boards",
                "precision_changed",
                "meets_quantized_onset_target",
                "lost_successes",
                "gained_successes",
                "meets_target_clock",
                "meets_target",
                "meets_onset_target_clock",
                "meets_onset_target",
                "onset_checks",
                "metrics",
            )
        },
        "paired_controls": control_pairs(comparison["edits"]),
        "by": {
            name: {key: group(indices) for key, indices in values.items()}
            for name, values in grouped.items()
        },
    }


def publish(records, target):
    paired = match(*records)
    target = evidence.prepare_output(target)
    save(target / "reference.json", records[0])
    save(target / "candidate.json", records[1])
    save(target / "comparison.json", paired)
    save(target / "paired-summary.json", paired_summary(*records, paired))
    hashes(target)
    return {
        "matched": paired["matched"],
        "same_control_source": paired["same_control_source"],
        "precision_changed": paired["precision_changed"],
        "meets_quantized_onset_target": paired["meets_quantized_onset_target"],
        "meets_target_clock": paired["meets_target_clock"],
        "meets_target": paired["meets_target"],
        "meets_onset_target_clock": paired["meets_onset_target_clock"],
        "meets_onset_target": paired["meets_onset_target"],
        "onset_checks": paired["onset_checks"],
        "protocol_errors": paired["protocol_errors"],
        "final_to_control_ms": paired["metrics"]["final_to_control_ms"],
        "onset_to_control_ms": paired["metrics"]["onset_to_control_ms"],
    }
