"""Rebuild paired latency tables from every started episode. No succeeded-only filtering."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamrua.audit import CASES, evaluate, gaps, records, stats
from streamrua.evidence import encode, save
from streamrua.experiment import MODES, schedule


def prefix_key(directory, summary):
    """Match physics, actions, control speed, actual model images and prompt at v2."""
    rows = records(directory / "steps.jsonl")
    c = summary["changes"][1]
    events = records(directory / "events.jsonl")
    start = next(
        e
        for e in events
        if e["event"] == "worker_return"
        and e["kind"] == "command"
        and e["version"] == 2
    )
    prefix = [
        (r["state_sha256"], r["action"], r["rgb_sha256"]) for r in rows[: c["step"] + 1]
    ]
    with zipfile.ZipFile(directory / "inference.zip") as z:
        decision = json.loads(z.read(f"{start['seq']:05}/output.json"))
    payload = [prefix, decision["rgb_sha256"], decision["prompt"]]
    if "program" in decision:
        payload.append(decision["program"]["prompt"])
    return hashlib.sha256(encode(payload).encode()).hexdigest()


def details(d, protocol):
    summary = evaluate(d)
    meta = json.loads((d / "metadata.json").read_text())
    models = json.loads((d / "replicas.json").read_text())
    rows = records(d / "steps.jsonl")
    changes = summary["changes"]
    case = summary["case"]
    last = changes[-1]
    target_version = 2 if case == "D10" else 3
    if len(changes) < target_version or not last["committed"]:
        raise ValueError("Missing final action")
    idx = 2 if summary["mode"] == "stream-4" else 0
    ids = [c["uuid"] for c in models["cards"]]
    reference = protocol["reference"]["uuid"]
    if ids[idx] != reference or (
        idx == 2 and ids != [x["uuid"] for x in protocol["cards"]]
    ):
        raise ValueError("Different reference GPU")
    if (
        hashlib.sha256(encode(meta["source"]).encode()).hexdigest()
        != protocol["sha256"]
    ):
        raise ValueError("Source digest mismatch")
    if meta["speed"] != "auto" or meta["hz"] != 20 or meta["seed"] != 0:
        raise ValueError("Different scenario")
    policy = meta.get("policy", "tools")
    if policy != protocol.get("policy", "tools"):
        raise ValueError("Different control policy")
    key = prefix_key(d, summary)
    # Measure the whole burst in D08, including the revision that is discarded.
    window = gaps(
        rows[changes[1]["step"] : (last["turn_step"] or last["commit_step"]) + 6]
    )
    with zipfile.ZipFile(d / "inference.zip") as archive:
        allocations = [
            json.loads(archive.read(n))["peak_mib"]
            for n in archive.namelist()
            if n.endswith("/output.json")
        ]
        final = json.loads(archive.read(f"{last['seq']:05}/output.json"))
    program_stats = {}
    if policy == "arm":
        code = final["program"]
        first = code["lines"][0]
        if (
            code["error"]
            or first["call"]["op"] != "goto"
            or not (
                last["forward_end_ns"]
                <= code["start_ns"]
                <= code["t_ns"][0]
                <= first["decoded_ns"]
                <= last["returned_ns"]
                <= last["commit_ns"]
            )
        ):
            raise ValueError("Invalid generated action or clock order")
        program_stats = dict(
            arm_backend=code["backend"],
            arm_first_token_ms=(code["t_ns"][0] - code["start_ns"]) / 1e6,
            arm_first_call_ms=(first["decoded_ns"] - code["start_ns"]) / 1e6,
            arm_full_ms=(code["end_ns"] - code["start_ns"]) / 1e6,
            arm_toks=len(code["ids"]),
            arm_calls=len(code["lines"]),
            arm_overlap_ms=max(0, code["end_ns"] - last["commit_ns"]) / 1e6,
        )
    identity = [
        (
            w["model"],
            w["torch"],
            w["transformers"],
            w["dtype"],
            w["weights_sha256"],
            w.get("delta_graph", False),
            w.get("prefix", "off"),
            w.get("actor_prefix", "off"),
            w.get("vision_graph", False),
            w.get("vision_batch", False),
        )
        for w in models["workers"]
    ]
    if len(set(identity)) != 1:
        raise ValueError("Mixed models or inference backends")
    key = hashlib.sha256(
        encode(
            [
                key,
                identity[0],
                policy,
                program_stats.get("arm_backend"),
                meta["camera"],
                meta["width"],
                meta["height"],
                meta["offsamples"],
            ]
        ).encode()
    ).hexdigest()
    wall_gaps = gaps(rows[13:])
    commands = [
        e
        for e in records(d / "events.jsonl")
        if e["event"] == "worker_return" and e["kind"] == "command"
    ]
    v2 = next(x for x in commands if x["version"] == 2)
    overlap_ms = (
        max(
            0,
            (
                min(v2["forward_end_ns"], last["forward_end_ns"])
                - max(v2["forward_start_ns"], last["forward_start_ns"])
            )
            / 1e6,
        )
        if case == "D08"
        else None
    )
    result = dict(
        policy=policy,
        **program_stats,
        success=summary["case_pass"],
        native=summary["final_libero_success"],
        untriggered=summary["untriggered"],
        errors=",".join(summary["failures"]),
        stalls=len(summary["stalls"]),
        version_errors=len(summary["version_errors"]),
        prefix=key,
        v2_step=changes[1]["step"],
        v2_state=changes[1]["state_sha256"],
        v2_rgb=changes[1]["input_sha256"],
        last_request_step=last["step"],
        last_state=last["state_sha256"],
        last_rgb=last["input_sha256"],
        commit_step=last["commit_step"],
        turn_step=last["turn_step"],
        steps=summary["steps"],
        active_s=summary["motion_wall_s"],
        control_hz=summary["control_hz"],
        camera_hz=summary["cameras_hz"],
        review_hz=summary["review_hz"],
        model_hz=summary["model_hz"],
        reviews=sum(summary["distinct_review_frames"].values()),
        model_calls=summary["inferences"],
        cold=summary["cold"],
        boot_ms=summary["boot_ms"],
        cold_ready_ms=(models["ready_ns"] - models["start_ns"]) / 1e6
        if summary["cold"]
        else None,
        digest_ms=models.get("weight_check_ms") if summary["cold"] else None,
        backend="delta-graph" if identity[0][5] else "eager",
        torch=identity[0][1],
        transformers=identity[0][2],
        weight_sha256=identity[0][4],
        load_ms=models["workers"][idx]["load_ms"] if summary["cold"] else None,
        first_forward_ms=summary["cold_forward_ms"][idx] if summary["cold"] else None,
        warmup_ms=summary["warm_forward_ms"][idx] if summary["cold"] else None,
        peak_mib=max(allocations + [summary["peak_mib"]]),
        turn_ms=last["turn_ms"],
        queue_ms=last["queue_ms"],
        forward_ms=last["forward_ms"],
        snapshot_ms=last["frame_ms"],
        returned_ms=last["returned_ms"],
        ready_to_commit_ms=last["ready_to_commit_ms"],
        receipt_ms=(last["received_action_ns"] - last["received_ns"]) / 1e6,
        assigned_ms=(last["assigned_ns"] - last["received_ns"]) / 1e6,
        queued_ms=(last["queued_ns"] - last["received_ns"]) / 1e6,
        old_progress_m=last["old_progress_before_receipt_m"],
        forward_start_ms=(last["forward_start_ns"] - last["received_ns"]) / 1e6,
        forward_end_ms=(last["forward_end_ns"] - last["received_ns"]) / 1e6,
        validated_ms=(last["validation_ns"] - last["received_ns"]) / 1e6,
        handover_ms=last["handover_ms"],
        extra_old_m=last["extra_old_m"],
        steps_in_forward=len(last["steps_in_forward"]),
        v2_v3_overlap_ms=overlap_ms,
        window_gap_max_ms=max(window),
        full_gap_max_ms=max(wall_gaps),
        window_max_jerk=last["window"]["max_jerk"],
        window_max_acceleration=last["window"]["max_acceleration"],
        window_max_speed=last["window"]["max_speed"],
        window_max_angle=last["window"]["max_turn_deg"],
    )
    return result, window, wall_gaps


def report(root, out):
    proto = json.loads((root / "protocol.json").read_text())
    ledger = records(root / "trials.jsonl")
    output = []
    intervals = {}
    starts = [s for s in ledger if "start" in s]
    slots = [(s["trial"], s["mode"], s["case"]) for s in starts]
    complete = slots == list(schedule(20)) and len(starts) == len(
        {s.get("finish") for s in ledger if "finish" in s}
    )
    for s in starts:
        name = s["start"]
        row = dict(run=name, trial=s["trial"], case=s["case"], mode=s["mode"])
        try:
            data, window, full = details(root / name, proto)
            row.update(data)
            intervals[name] = (window, full)
        except Exception as exc:
            row.update(
                success=False,
                untriggered=True,
                errors=type(exc).__name__,
                prefix=None,
                turn_ms=None,
            )
            print("Incomplete", name, type(exc).__name__, file=sys.stderr)
        output.append(row)
    for row in output:
        group = [
            s for s in output if s["case"] == row["case"] and s["trial"] == row["trial"]
        ]
        row["matched"] = bool(
            len(group) == 4
            and row["prefix"]
            and all(s["prefix"] == row["prefix"] for s in group)
        )
        row["last_matched"] = row["matched"] and all(
            s.get("last_state") == row.get("last_state")
            and s.get("last_rgb") == row.get("last_rgb")
            for s in group
        )
    tables = {}
    for case in ("D10", "D08"):
        tables[case] = {}
        for mode in MODES:
            trials = [s for s in output if s["case"] == case and s["mode"] == mode]

            def values(k, trials=trials):
                return [r[k] for r in trials if r.get(k) is not None]

            def intervals_of(i, trials=trials):
                return [
                    v
                    for r in trials
                    if r["run"] in intervals
                    for v in intervals[r["run"]][i]
                ]

            table = dict(
                n=len(trials),
                success=sum(values("success")),
                native=sum(values("native")),
                untriggered=sum(values("untriggered")),
                paired=sum(values("matched")),
                last_matched=sum(values("last_matched")),
                stalls=sum(values("stalls")),
                version_errors=sum(values("version_errors")),
                turn_ms=stats(
                    r["turn_ms"] if r["turn_ms"] is not None else float("inf")
                    for r in trials
                )
                if case == "D10"
                else None,
                control_gap_ms=stats(intervals_of(0)),
                full_gap_ms=stats(intervals_of(1)),
            )
            for key in (
                "queue_ms",
                "forward_ms",
                "arm_first_token_ms",
                "arm_first_call_ms",
                "arm_full_ms",
                "arm_toks",
                "arm_calls",
                "arm_overlap_ms",
                "snapshot_ms",
                "returned_ms",
                "ready_to_commit_ms",
                "handover_ms",
                "extra_old_m",
                "v2_v3_overlap_ms",
                "review_hz",
                "model_hz",
                "control_hz",
                "camera_hz",
                "reviews",
                "steps",
                "active_s",
                "boot_ms",
                "cold_ready_ms",
                "digest_ms",
                "receipt_ms",
                "assigned_ms",
                "queued_ms",
                "old_progress_m",
                "forward_start_ms",
                "forward_end_ms",
                "validated_ms",
                "load_ms",
                "first_forward_ms",
                "warmup_ms",
                "peak_mib",
                "window_max_speed",
                "window_max_jerk",
                "window_max_acceleration",
                "window_max_angle",
            ):
                table[key] = stats(values(key))
            tables[case][mode] = table
    t = tables["D10"]["stream-4"]
    target = CASES["D10"]["expect"]

    def meets(n, limit):
        return isinstance(n, (int, float)) and n <= limit

    checks = dict(
        all_started=complete,
        paired=all(tables[c][m]["paired"] == 20 for c in tables for m in MODES),
        success=t["success"] >= target["stream4_min_successes"],
        version=t["version_errors"] == 0,
        stalls=t["stalls"] == 0,
        all_observed=t["ready_to_commit_ms"]["n"] == 20,
        turn=meets(t["turn_ms"]["p95"], target["stream4_turn_p95_ms"]),
        commit=meets(
            t["ready_to_commit_ms"]["p95"], target["stream4_ready_to_commit_p95_ms"]
        ),
        gap_p95=meets(t["control_gap_ms"]["p95"], target["stream4_control_gap_p95_ms"]),
        gap_max=meets(t["control_gap_ms"]["max"], target["stream4_control_gap_max_ms"]),
    )
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "results.json",
        dict(
            source_sha256=proto["sha256"],
            policy=proto.get("policy", "tools"),
            hardware=[c["name"] for c in proto["cards"]],
            driver=proto["cards"][0]["driver"],
            git_revision=proto.get("git_revision"),
            experiment=root.name,
            measurements=tables,
            comparison_checks=checks,
        ),
    )
    with (out / "trials.csv").open("x", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for x in output for k in x)))
        writer.writeheader()
        writer.writerows(output)
    for case in tables:
        for mode, x in tables[case].items():
            print(
                case,
                mode,
                x["success"],
                "/",
                x["n"],
                "paired",
                x["paired"],
                "turn",
                x["turn_ms"],
                "handover",
                x["ready_to_commit_ms"],
                "gap",
                x["control_gap_ms"],
            )
    print(checks)
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report(args.comparison, args.output)
