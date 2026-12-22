"""Assemble a portable index of attempts without re-running the policy or a device."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime

from streamrua.bench.recorder import hashfile, save
from streamrua.v05.audit import demand, load, rows
from streamrua.v05.release.cases import CASES
from streamrua.v05.release.score import (
    admission,
    core_digest,
    evaluation_digest,
    evaluation_sources,
    passed,
)


def _configuration(root, ticket):
    # Do not copy local account details, paths or environment variables.
    info = load(root / "meta.json")["info"] if (root / "meta.json").is_file() else {}
    settings = ticket["settings"]
    fields = {
        "mode",
        "commit_policy",
        "monitor",
        "jev",
        "semantic",
        "model",
        "planner_effort",
        "reply_model",
        "voice_locale",
        "intent_model",
        "supervisor",
        "reply_gate",
        "result_authority",
        "protocol",
        "inputs",
        "service_tier",
        "duration",
        "limits",
        "audio",
        "pcm_sha256",
        "tts",
    }
    hardware = {
        "task",
        "backend",
        "hz",
        "physics_hz",
        "joint_trace_hz",
        "offline_film",
        "robot",
        "layout_sha256",
        "upstream_revision",
        "mujoco",
        "arm_controller",
        "depth_profile",
        "native_step_limit",
        "external_force",
        "sensor_protocol_revision",
        "tactile",
        "adapter_revision",
        "scene_sha256",
        "idle_exposure_threshold_ns",
        "sensor_protocol",
        "move_syntax",
    }
    result = {
        "platform": ticket["scene"],
        "attempt": ticket["attempt"],
        "started": datetime.fromtimestamp(
            ticket["started_utc_ns"] / 1e9, tz=UTC
        ).isoformat(),
        "recording": f"{settings['study_case']}/{root.name}",
        "sources": ticket["sources"],
        "core": core_digest(ticket["sources"]),
        "settings": {k: v for k, v in settings.items() if k in fields},
        "device": {k: v for k, v in info.items() if k in hardware},
    }
    if (root / "dojo.json").is_file():
        scene = load(root / "dojo.json")["scene"]
        result["disturbance"] = {
            k: scene[k] for k in ("pulse", "pulse_window") if k in scene
        }
    if (root / "provider.json").is_file():
        result["planner"] = [
            {
                k: v
                for k, v in row.items()
                if k in ("model", "effort", "server_model", "context")
            }
            for row in load(root / "provider.json")
        ]
    return result


def _usage(events):
    calls = Counter()
    tokens = Counter()
    for event in events:
        kind = event["event"]
        if kind in ("dispatch", "arbitration_request", "reply_request", "review"):
            calls[kind] += 1
        if kind == "semantic_request":
            calls["semantic_" + event["provider"]] += 1
        if kind == "worker" and event["kind"] == "finish":
            for key, value in (event.get("usage") or {}).items():
                if type(value) is int:
                    tokens[key] += value
    return {"events": dict(calls), "reported_planner_tokens": dict(tokens)}


def inventory(records, reports, output):
    """Index every sealed attempt, including runs that stopped before planning."""
    output.mkdir(parents=True, exist_ok=False)
    attempts = []
    sources = evaluation_sources()
    evaluator = evaluation_digest(sources)
    for case in CASES:
        for root in sorted((records / case).glob("attempt-*")):
            ticket, count = admission(case, root)
            name = f"{case}-{ticket['attempt']:03d}"
            path = reports / (name + ".json")
            report = load(path)
            receipt = hashfile(root / "receipts.json")
            demand(
                report["case"] == case
                and report["attempt"] == ticket["attempt"]
                and report["receipt"] == receipt
                and report["files"] == count
                and report["core_sha256"] == core_digest(ticket["sources"]),
                "Score belongs to a different attempt",
            )
            config = _configuration(root, ticket)
            demand(
                report["success"] is passed(report)
                and bool(report["failure"]) == (root / "failed.json").is_file(),
                "Reported verdict contradicts the sealed outcome or individual checks",
            )
            demand(
                report.get("evaluator_sha256") == evaluator,
                "Re-score each recording with this checkout before combining results",
            )
            cfg = output / f"{name}.json"
            save(cfg, config)
            # Preserve original receipt bytes for offline verification.
            with (output / f"{name}.receipts.json").open("xb") as dst:
                dst.write((root / "receipts.json").read_bytes())
            events = (
                rows(root / "events.jsonl") if (root / "events.jsonl").is_file() else []
            )
            attempts.append(
                {
                    "id": name,
                    "case": case,
                    "platform": ticket["scene"],
                    "index": ticket["attempt"],
                    "started": config["started"],
                    "core": config["core"],
                    "receipt": receipt,
                    "files": count,
                    "config": hashfile(cfg),
                    "report": hashfile(path),
                    "success": report["success"],
                    "physical": report.get("task", {}).get("checks", {}),
                    "mechanism": report.get("mechanism", {}),
                    "failure": (report.get("failure") or {}).get("error"),
                    "model_usage": _usage(events),
                }
            )
    demand(attempts, "No scored trials to index")
    attempts.sort(key=lambda item: item["started"])
    save(output / "evaluator.json", {"sha256": evaluator, "sources": sources})
    summary = {
        "attempts": attempts,
        "evaluator_sha256": evaluator,
        "count": len(attempts),
        "scope": "All registered attempts in this release study at export. Development and validation runs include different conditions.",
        "accounting": "Counts are recorded events. Transport failures and missing usage are not imputed. No price estimate.",
    }
    save(output / "attempts.json", summary)
    print("Verified and indexed", len(attempts), "attempts", flush=True)
