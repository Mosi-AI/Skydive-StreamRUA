"""Re-score completed trials under one protocol, retaining all original verdicts."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

from ...bench.recorder import hashes, hashfile
from . import audit, evidence
from .services import save


def configuration(root):
    """Early recordings retained decimal options in argv but omitted them in metadata."""
    config = audit.read(root / "config.json")
    for field in ("alternative_score", "trigger_mm"):
        option = "--" + field.replace("_", "-")
        value = None
        argv = config.get("argv", [])
        for n, arg in enumerate(argv):
            if arg == option and n + 1 < len(argv):
                value = float(argv[n + 1])
            if arg.startswith(option + "="):
                value = float(arg[len(option) + 1 :])
        if value is not None and config.setdefault(field, value) != value:
            raise ValueError(f"CLI and configuration disagree on {option}")
    return config


def trial(root, base, physics):
    config = configuration(root)
    result = {
        "episode": str(root.relative_to(base)),
        **{
            k: config.get(k)
            for k in (
                "command",
                "model",
                "backend",
                "device",
                "sam3_device",
                "lang",
                "reverse",
                "seed",
                "series",
                "stream",
                "prefetch",
                "interpret",
                "memory",
                "review",
                "focus",
                "alternative_score",
                "trigger_mm",
            )
        },
        "layout": config.get("layout", "stock"),
        "check_release": config.get("check_release", False),
        "host_embeddings": config.get("host_embeddings", False),
        "stable_vision": config.get("stable_vision", False),
        "fused_linear": config.get("fused_linear", False),
        **({"fp8": True} if config.get("fp8") else {}),
        **({"sam_frame_cache": True} if config.get("sam_frame_cache") else {}),
        "session_lookup": config.get("session_lookup", 0),
        "session_prefix": config.get("session_prefix", False),
        "inspect_result": config.get("inspect_result", False),
        "observations_only": config.get("observations_only", False),
        "anticipate_sam": config.get("anticipate_sam", False),
        "trace_values": config.get("trace_values", False),
        "require_speed": config.get("require_speed", False),
        "require_pose": config.get("require_pose", False),
        "explicit_motion": config.get("explicit_motion", False),
        "motion_signatures": config.get("motion_signatures", False),
        "pose_signatures": config.get("pose_signatures", False),
        "return_errors": config.get("return_errors", False),
        "return_on_rejection": config.get("return_on_rejection", False),
        "verify_separation": config.get("verify_separation", False),
        "review_tokens": config.get("review_tokens"),
        "review_camera_only": config.get("review_camera_only", False),
        "review_motion": config.get("review_motion", False),
        "pause_on_voice": config.get("pause_on_voice", False),
        "parallel_cameras": config.get("parallel_cameras", False),
        "background_wrist": config.get("background_wrist", False),
        "raster_threads": config.get("raster_threads", 4),
        "manifest_sha256": hashfile(root / "hashes.json"),
        "source_sha256": hashfile(root / "source.tar.gz"),
    }
    try:
        result["verification"] = evidence.verify(root)
        if physics:
            result["physics"] = evidence.replay(root)
    except (ValueError, OSError, RuntimeError, IndexError, KeyError, TypeError) as exc:
        result["verification_error"] = str(exc)
    original = audit.read(root / "summary.json")
    result.update(
        original_passed=original.get("passed"),
        original_version=original.get("score_version", 1),
        run_error=original.get("error"),
    )
    if config["command"] == "live":
        result.update(scored=False)
    else:
        try:
            current = audit.analyze(root)
        except (
            ValueError,
            OSError,
            RuntimeError,
            IndexError,
            KeyError,
            TypeError,
        ) as exc:
            result.update(scored=False, score_error=str(exc), passed=False)
        else:
            result.update(
                scored=True,
                current=current,
                passed=bool(
                    current["passed"]
                    and "verification_error" not in result
                    and not result["run_error"]
                ),
            )
    return result


def p90(values):
    """Linearly interpolate the zero-based ordered sample at 0.9 * (n - 1)."""
    ordered = sorted(values)
    if not ordered:
        return None
    lo, rem = divmod(9 * (len(ordered) - 1), 10)
    hi = min(lo + 1, len(ordered) - 1)
    return round(((10 - rem) * ordered[lo] + rem * ordered[hi]) / 10, 3)


def summarize(trials):
    trials = [r for r in trials if r["command"] == "run"]
    scores = [r["current"] for r in trials if "current" in r]
    turns = [t for s in scores for t in s["timings"] if t["version"] in (2, 3)]
    keys = (
        "speech_ms",
        "ttft_ms",
        "final_to_control_ms",
        "speech_to_control_ms",
        "first_packet_to_control_ms",
        "onset_to_control_ms",
        "final_to_direction_ms",
        "speech_to_direction_ms",
        "onset_to_cancel_ms",
        "speech_to_cancel_ms",
        "cancel_to_seen_ms",
        "cancel_to_ack_ms",
        "cancel_to_driver_ms",
        "final_to_token_ms",
        "final_to_motion_output_ms",
        "final_to_motion_call_ms",
    )
    timings = {}
    for name in keys:
        series = [entry[name] for entry in turns if entry.get(name) is not None]
        timings[name] = {
            "samples": len(series),
            "median": round(median(series), 3) if series else None,
            "p90": p90(series),
        }
    return {
        "trials": len(trials),
        "passed": sum(bool(r.get("passed")) for r in trials),
        "physical_pass": sum(s["physical_pass"] for s in scores),
        "verified": sum("verification_error" not in r for r in trials),
        "turns": timings,
    }


def report(base, target, physics=False):
    base, target = Path(base).resolve(), Path(target).resolve()
    initial = sorted(base.glob("**/config.json"))
    folders = [
        file.parent
        for file in initial
        if "conversation-" in file.parent.name
        and (file.parent / "hashes.json").is_file()
        and (file.parent / "summary.json").is_file()
    ]
    if not folders:
        raise ValueError("No completed LIBERO runs under this directory")
    if any(root in target.parents or target == root for root in folders):
        raise ValueError("Evidence directories are read-only")
    evidence.prepare_output(target)
    groups, rows = {}, []
    for root in folders:
        row = trial(root, base, physics)
        rows.append(row)
        key = str(root.parent.relative_to(base)) if row["series"] else row["episode"]
        groups.setdefault(key, []).append(row)
        print(row["episode"], row.get("passed"), flush=True)
    summary = {
        key: summarize(entries)
        for key, entries in groups.items()
        if any(r["command"] == "run" for r in entries)
    }
    save(target / "cohorts.json", summary)
    with (target / "trials.jsonl").open("x", encoding="utf8") as output:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=output)
    hashes(target)
    return {
        "episodes": len(rows),
        "cohorts": len(summary),
        "verification_errors": sum("verification_error" in r for r in rows),
    }
