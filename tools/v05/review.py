"""Cross-check portable media and event records. No simulation or provider access."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from streamrua.bench.recorder import hashfile
from streamrua.v05 import TURNS
from streamrua.v05.audit import demand, load
from streamrua.v05.ledger import BASE


def elapsed(early, late):
    """Public timestamps are rounded to microseconds. Preserve signed intervals."""
    return round(1000 * (late - early), 3)


def check_sources(data):
    scene = data["scene"]
    requests = data["requests"]
    parts = data["samples"]
    heard = data["speech"]
    demand(
        data["schema"] == 1 and len(heard) == TURNS[scene],
        "Unknown schema or speech count",
    )
    demand(
        data["physics"]["success"] and not data["obsolete_ticks"], "Invalid completion"
    )
    for idx, q in enumerate(requests, 1):
        demand(idx == q["id"] and q["sent"] <= q["end"], "Missing request")
        if q.get("interrupt_written") is not None:
            demand(
                q["cancelled"]
                and q.get("cancel_signal") is not None
                and q["sent"]
                <= q["cancel_signal"]
                <= q["interrupt_written"]
                <= q["end"],
                "Inconsistent cancellation signal",
            )
        prior = q["previous"]
        if prior is not None:
            demand(0 < prior < idx, "Orphaned predecessor")
            origin = requests[prior - 1]
            demand(
                origin["lane"] == q["lane"]
                and not origin["cancelled"]
                and origin["end"] <= q["sent"],
                "Invalid session reuse",
            )
            demand(q["wire"] or origin["rgb"] == q["rgb"], "Mismatched cached view")
        else:
            demand(q["wire"], "Missing camera on a fresh context")
        prev = q["sent"]
        for t, delta in q["parts"]:
            demand(delta and prev <= t <= q["end"], "Noncausal delta")
            prev = t
        demand(
            "".join(s for _, s in q["parts"]) == q["raw"], "Incomplete raw model stream"
        )
        if q["kind"] == "action":
            v = heard[q["v"] - 1]
            demand(
                v["final"] <= q["sent"] and v["asr"] in q["prompt"],
                "Missing confirmed speech",
            )
        for v in heard:
            if v["final"] > q["sent"] and len(v["asr"]) >= 3:
                demand(v["asr"] not in q["prompt"], "Future speech in prompt")
    owner = [0] * len(parts)
    prev = 0
    for a in data["actions"]:
        q = requests[a["q"] - 1]
        raw = [x.strip() for x in q["raw"].splitlines() if x.strip()]
        demand(
            q["kind"] == "action" and q["v"] == a["v"] and raw[a["i"]] == a["line"],
            "Line not authored by model",
        )
        demand(prev <= a["start"] <= a["first"] <= a["end"], "Overlapping drives")
        demand(
            q["sent"] <= a["ready"] <= q["end"] and a["ready"] <= a["start"],
            "Premature drive",
        )
        if a["v"] < len(heard):
            demand(a["first"] <= heard[a["v"]]["onset"], "Stale drive")
        demand(0 < a["step"] <= a["last"] < len(parts), "Invalid control span")
        for k in range(a["step"], a["last"] + 1):
            demand(owner[k] == 0, "Overlapping control ticks")
            owner[k] = a["q"]
        prev = a["end"]
    for step, row in enumerate(parts):
        demand(row[1] == step and row[2] == owner[step], "Wrong recorded owner")
        demand(
            step == 0 or row[0] >= parts[step - 1][0], "Control clock went backwards"
        )
    for v, m in enumerate(data["timing"], 1):
        a = next(x for x in data["actions"] if x["v"] == v)
        demand(
            a["q"] == m["seq"] and a["step"] == m["step"] and a["line"] == m["line"],
            "Wrong first drive",
        )
        start = heard[v - 1]
        for name, before, after in (
            ("onset_to_final_ms", start["onset"], start["final"]),
            ("final_to_line_ms", start["final"], a["ready"]),
            ("final_to_physics_ms", start["final"], a["first"]),
        ):
            demand(
                abs(elapsed(before, after) - m[name]) < 0.002, "Inconsistent " + name
            )
    demand(len(heard) == len(data["timing"]), "Missing clock interval")


def summarize(data):
    check_sources(data)
    requests = data["requests"]
    actions = data["actions"]
    first = {}
    for a in actions:
        first.setdefault(a["q"], a)
    window = []
    for qn, a in first.items():
        finished = requests[qn - 1]["end"]
        window.append(
            {
                "q": qn,
                "line_before_reply_end_ms": elapsed(a["ready"], finished),
                "solver_before_reply_end_ms": elapsed(a["first"], finished),
            }
        )
    replies = [q for q in requests if q["kind"] == "action"]
    receipts = [
        q["usage"] for q in replies if q["usage"] and "cachedInputTokens" in q["usage"]
    ]
    reused = sum(x["cachedInputTokens"] for x in receipts)
    total = sum(x["inputTokens"] for x in receipts)
    demand(0 <= reused <= total, "Bad token receipt")
    shared = data["overlap_ns"]
    generating = data["generation_ns"]
    driving = data["driving_ns"]
    demand(
        0 <= shared <= min(driving, generating) and min(driving, generating) > 0,
        "Invalid overlap",
    )
    return {
        "scene": data["scene"],
        "attempt": data["attempt"],
        "source": data["source"],
        "engine": data["engine"],
        "provider_model": data["model"],
        "real_seconds": data["duration"],
        "control_ticks": len(data["samples"]) - 1,
        "motion_commands": len(actions),
        "interrupted_commands": sum(not a["done"] for a in actions),
        "obsolete_ticks": data["obsolete_ticks"],
        "rejections": sum(e["type"] == "rejected" for e in data["events"]),
        "speech_final_to_solver_ms": [t["final_to_physics_ms"] for t in data["timing"]],
        "speech_onset_to_interrupt_ms": [
            t["onset_to_interrupt_ms"] for t in data["timing"]
        ],
        "foreground_calls": len(replies),
        "prefills": len(requests) - len(replies),
        "cancelled_prefills": sum(
            q["cancelled"] and q["kind"] == "prefill" for q in requests
        ),
        "interrupt_write_ms": [
            {"q": q["id"], "ms": elapsed(q["cancel_signal"], q["interrupt_written"])}
            for q in requests
            if q.get("interrupt_written") is not None
        ],
        "usage_receipts": len(receipts),
        "cached_input_tokens": reused,
        "input_tokens": total,
        "cache_percent": round(reused / total * 100, 3) if total else None,
        "drive_wall_ms": round(driving / 1e6, 3),
        "inference_wall_ms": round(generating / 1e6, 3),
        "overlap_wall_ms": round(shared / 1e6, 3),
        "share_of_drive_percent": round(shared / driving * 100, 3),
        "share_of_inference_percent": round(shared / generating * 100, 3),
        "solver_before_reply_count": sum(
            x["solver_before_reply_end_ms"] > 0 for x in window
        ),
        "median_line_before_end_ms": statistics.median(
            x["line_before_reply_end_ms"] for x in window
        ),
        "first_drive_per_reply": window,
    }


def check_encoding(record, data):
    measurements = record["queries"]
    demand(
        record["source"] == data["source"]
        and record["scene"] == data["scene"]
        and record["count"] == record["identical_rgb"] == len(measurements)
        and [(r["seq"], r["rgb"]) for r in measurements]
        == [(q["id"], q["rgb"]) for q in data["requests"]],
        "Wrong camera records in encoding comparison",
    )
    for stage in ("pillow", "sub"):
        clock = [m[stage] for m in measurements]
        demand(
            all(min(c["ns"], c["cpu_ns"], c["bytes"]) > 0 for c in clock)
            and record[stage]["median_ms"]
            == statistics.median(c["ns"] for c in clock) / 1e6
            and record[stage]["median_cpu_ms"]
            == statistics.median(c["cpu_ns"] for c in clock) / 1e6
            and record[stage]["bytes"] == sum(c["bytes"] for c in clock),
            "Inconsistent encoding comparison",
        )
    return {name: record[name] for name in ("backend", "count", "pillow", "sub")}


def verify_one(root, scene):
    data = load(root / f"trace/{scene}.json")
    report = summarize(data)
    original = root / f"evidence/{scene}-{data['attempt']}-audit.json"
    paired = root / f"evidence/{scene}-{data['attempt']}-png.json"
    if paired.exists():
        report["offline_encoding"] = check_encoding(load(paired), data)
    demand(hashfile(original) == data["report"], "Wrong audit digest")
    result = load(original)
    demand(
        result["success"]
        and result["scene"] == scene
        and result["physics"] == data["physics"]
        and result["turns"] == data["timing"]
        and result["replayed_asr"]
        and result["commands"] == len(data["actions"])
        and result["obsolete_ticks"] == data["obsolete_ticks"],
        "Audit does not match the displayed record",
    )
    trace = load(root / f"trace/{scene}-path.json")
    film = load(root / f"film/{scene}.json")
    demand(data["scene"] == trace["scene"] == film["scene"] == scene, "Scene mismatch")
    demand(data["source"] == trace["source"] == film["source"], "Mismatched source")
    demand(hashfile(root / f"film/{scene}.mp4") == film["sha256"], "Media mismatch")
    demand(
        hashfile(root / f"trace/{scene}.webp") == data["sheet"]["sha256"],
        "Sheet mismatch",
    )
    demand(
        film["frames"] == film["decoded_frames"] and film["fps"] == 30,
        "Incomplete film",
    )
    demand(
        0 <= film["duration"] - data["duration"] <= 2 / film["fps"], "Truncated footage"
    )
    demand(len(film["utterances"]) == len(data["speech"]), "Missing audio")
    for v in data["speech"]:
        demand(
            hashfile(root / f"voice/{scene}/{v['v']}.wav") == v["sha256"],
            "Wrong speech",
        )
        receipt = film["utterances"][v["v"] - 1]
        demand(
            receipt["correlation"] > 0.985 and receipt["v"] == v["v"],
            "Audio disagreement",
        )
        demand(
            abs(receipt["start_sample"] - round(v["start"] * film["audio_hz"])) <= 1,
            "Speech clock",
        )
    return report


def review(root):
    from .verify_gallery import verify

    catalog = load(root / "catalog.json")
    reports = [verify_one(root, s) for s in catalog["available"]]
    if catalog["film"]:
        cut = load(root / "film/trailer.json")
        demand(cut["sha256"] == hashfile(root / "film/trailer.mp4"), "Trailer digest")
        demand(
            30 <= cut["duration"] <= 45 and cut["frames"] == cut["decoded_frames"],
            "Trailer duration",
        )
        demand(
            {r["scene"]: r["source"] for r in reports} == cut["sources"],
            "Trailer provenance",
        )
    return {
        "scope": "Single custom recordings. Signed windows compare two clocks in the same response. No serial baseline is inferred.",
        "gallery": verify(root) if (root / "demos/library.json").is_file() else [],
        "records": reports,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--docs", type=Path, default=BASE / "docs/v05")
    output = review(cli.parse_args().docs)
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
