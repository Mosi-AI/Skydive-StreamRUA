"""Compare one optional numeric prompt change against two fixed controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from streamrua.bench.audit import read, require, rows
from streamrua.bench.recorder import hashfile
from streamrua.v04.robotwin import NUMERAL_HINT
from streamrua.v04.stimulus import Speaker
from streamrua.v04.voice import AUDIO
from tools.v04_robotwin_box import evidence
from tools.v04_robotwin_report import audible_packet, command, episode, median, ms

REFERENCE = Path(__file__).resolve().parents[1] / "docs/v04/robotwin-delivery.json"
PRIMARY = "audible_to_control_ms"
TIMES = (
    PRIMARY,
    "final_to_control_ms",
    "takeover_ms",
    "dispatch_ms",
    "dispatch_to_worker_ms",
    "worker_to_delta_ms",
    "first_delta_ms",
    "first_move_ms",
    "audible_to_recognition_ms",
)
MATCH = (
    "seed",
    "lang",
    "reverse",
    "model",
    "cancel_at",
    "gentle",
    "brief",
    "initial_state_sha256",
    "initial_rgb_sha256",
    "initial_sensor_sha256",
    "recognizer_sha256",
    "utterances",
    "adapter_revision",
    "rgbd",
    "capture",
)


def design():
    """S first/last twice each. Both orders of every pair occur twice."""
    return assignments(
        (seed, order, seed in (1, 2))
        for seed, order in enumerate(("SAB", "ABS", "BAS", "SBA"))
    )


def assignments(blocks):
    for seed, order, reverse in blocks:
        for name in order:
            serial = name == "S"
            yield (
                name,
                {
                    "seed": seed,
                    "lang": ("zh", "en")[seed % 2],
                    "reverse": reverse,
                    "mode": "serial" if serial else "stream",
                    "context": "session" if serial else "steer",
                    "cancel_at": "final",
                    "anchor_enabled": not serial,
                    "reuse_frame_enabled": not serial,
                    "gentle": True,
                    "brief": False,
                },
            )


def plan():
    return commands_for(design())


def commands_for(assigned):
    result = []
    for i, (key, spec) in enumerate(assigned, 1):
        args = command(spec).split()[4:]
        reverse = args.pop() if args[-1] == "--reverse" else None
        if key != "S":
            args.extend(("--anchor-age", "12"))
        if spec.get("box"):
            args.append("--box")
        if reverse:
            args.append(reverse)
        result.append(
            {
                "number": i,
                "condition": key,
                "numerals": "compact" if key == "B" else "standard",
                "args": args,
            }
        )
    return result


def command_shape(folder, trial):
    """Inspect the exact generated first line at each edit, never rewrite it."""
    events = rows(folder / "events.jsonl")
    starts = [e for e in events if e["kind"] == "start"]
    edit = next(
        (e for e in events if e["kind"] == "line" and e["version"] == 2 and e["move"]),
        None,
    )
    result = {"decimal_moves": sum("." in s["line"] for s in starts)}
    if trial.get("turn_step") is not None:
        steps = rows(folder / "steps.jsonl")
        voice = read(folder / "speech.json")["utterances"][1]
        first_audible = audible_packet(folder, voice)
        turn = steps[trial["turn_step"]]["end"]
        result["audible_to_turn_ms"] = ms(first_audible, turn)
        result["control_to_turn_ms"] = ms(steps[trial["takeover_step"]]["begin"], turn)
        require(
            result["control_to_turn_ms"] >= 0,
            "Direction change predates the revised drive",
        )
    if edit is None:
        require(not trial["passed"], "Missing revision command")
        return result
    raw = (folder / f"q{edit['seq']:03d}/output.txt").read_text()
    line = edit["line"]
    require(
        any(line == s.strip(" \t\r") for s in raw.splitlines()),
        "Missing raw edit line",
    )
    v2 = trial["v2"]
    start = next((e for e in starts if e["version"] == 2), None)
    result.update(
        started_first_line=bool(
            start
            and start["line"] == line
            and start["seq"] == edit["seq"]
            and start["index"] == edit["index"]
        ),
        first_line=line,
        first_line_bytes=len(line.encode("ascii")),
        decimal_fields=sum("." in word for word in line.split()[1:]),
        first_delta_to_line_ms=round(v2["first_move_ms"] - v2["first_delta_ms"], 3),
        first_line_to_control_ms=(
            round(v2["takeover_ms"] - v2["first_move_ms"], 3)
            if v2["takeover_ms"] is not None
            else None
        ),
    )
    return result


def group(trials):
    values = [t.get("v2", {}) for t in trials]
    return {
        "n": len(trials),
        "passed": sum(t["passed"] for t in trials),
        "timed": sum(v.get(PRIMARY) is not None for v in values),
        "historical": sum(bool(v.get("anchor_used")) for v in values),
        "omitted_upload": sum(
            bool(v.get("image_reused_without_upload")) for v in values
        ),
        "direct": sum(bool(v.get("interrupted")) for v in values),
        "stale_starts": sum(t["stale_starts"] for t in trials),
        "medians": {k: median(v.get(k) for v in values) for k in TIMES},
    }


def differences(groups, source, candidate):
    """Expose group medians and all paired values, including slower or failed runs."""
    a = sorted(groups[source], key=lambda x: x["seed"])
    b = sorted(groups[candidate], key=lambda x: x["seed"])
    require(
        [t["seed"] for t in a] == [t["seed"] for t in b] == list(range(4)),
        "Need one episode per assigned seed",
    )
    return matched(source, candidate, a, b)


def matched(source, candidate, a, b):
    require(len(a) == len(b) > 0, "Incomplete paired controls")
    pairs = []
    for old, new in zip(a, b, strict=True):
        require(all(old[k] == new[k] for k in MATCH), "Different inputs or layout")
        t0, t1 = [t.get("v2", {}).get(PRIMARY) for t in (old, new)]
        pairs.append(
            {
                "seed": old["seed"],
                "old": old["episode"],
                "new": new["episode"],
                "old_passed": old["passed"],
                "new_passed": new["passed"],
                "same_asr": old["transcripts"] == new["transcripts"],
                "old_ms": t0,
                "new_ms": t1,
                "reduction_pct": round(100 * (1 - t1 / t0), 5) if t0 and t1 else None,
            }
        )
    complete = all(p["reduction_pct"] is not None for p in pairs)
    reduction = None
    if complete:
        t0 = statistics.median(p["old_ms"] for p in pairs)
        t1 = statistics.median(p["new_ms"] for p in pairs)
        reduction = 100 * (1 - t1 / t0)
    return {
        "old_group": source,
        "new_group": candidate,
        "pairs": pairs,
        "faster_pairs": sum((p["reduction_pct"] or 0) > 0 for p in pairs),
        "median_pair_reduction_pct": median(p["reduction_pct"] for p in pairs),
        "median_ratio_reduction_pct": round(reduction, 5) if complete else None,
        "all_passed_same_asr_and_30pct_group": (
            complete
            and reduction >= 30
            and all(
                p["old_passed"] and p["new_passed"] and p["same_asr"] for p in pairs
            )
        ),
    }


def compare(root, trials, *, no_historical=False):
    return tables(
        trials,
        measure_trials(root, trials, list(design())),
        no_historical=no_historical,
    )


def measure_trials(root, trials, assigned):
    require(
        len({t["episode"] for t in trials}) == len(trials) == len(assigned)
        and len({t["source_sha256"] for t in trials}) == 1,
        "Missing or repeated run, or source changed",
    )
    measurements, configurations, prompts = [], {}, {}
    for trial, (key, spec) in zip(trials, assigned, strict=True):
        folder = root / trial["episode"]
        model = read(folder / "model.json")
        require(
            all(trial[k] == value for k, value in spec.items())
            and trial.get("anchor_age") == (None if key == "S" else 12)
            and trial.get("box", False) == spec.get("box", False)
            and not any(trial.get(x) for x in ("dual_arm", "team"))
            and model["model"]
            == model["server_model"]
            == trial["model"]
            == "gpt-6.3-astra"
            and model["effort"] == "low"
            and model["provider"] == "codex"
            and model["context"] == trial["context"]
            and trial["capture"] == "demand"
            and trial["rgbd"] == "native"
            and trial["sensor_protocol_revision"] == (5 if key == "B" else 3),
            "Unplanned numeric condition",
        )
        cfg = read(folder / "config.json")
        prompt = read(folder / "q001/input.json")["prompt"]
        seed = trial["seed"]
        for k in ("mode", "context", "anchor", "reuse_frame", "anchor_age"):
            cfg.pop(k, None)
        prefix = " " + NUMERAL_HINT
        require(
            prompt.count(prefix) == int(key == "B")
            and prompts.setdefault(seed, prompt.replace(prefix, ""))
            == prompt.replace(prefix, "")
            and configurations.setdefault(seed, cfg) == cfg,
            "Unexpected difference in first prompt or control config",
        )
        measurements.append(
            {
                "condition": key,
                **command_shape(folder, trial),
                **evidence(folder, trial),
            }
        )
    return measurements


def tables(trials, measurements, *, reference=REFERENCE, no_historical=False):
    """Rebuild aggregate timing tables using only published measurements."""
    commands = plan()
    groups = {"S": [], "A": [], "B": []}
    for t, m, (key, spec) in zip(trials, measurements, design(), strict=True):
        require(
            t["episode"] == m["episode"]
            and m["condition"] == key
            and all(t[k] == v for k, v in spec.items())
            and t["sensor_protocol_revision"] == (5 if key == "B" else 3)
            and t.get("anchor_age") == (None if key == "S" else 12),
            "Unexpected published assignment",
        )
        groups[key].append(t)
    contrasts = [("A", "B"), ("S", "A"), ("S", "B")]
    scope = (
        "Only B vs A isolates the numeric hint. S uses serialized execution "
        "and fresh images. "
    )
    if no_historical:
        # Without a historical control, match each pair to the actual local
        # speech fixtures too. A common but wrong clip cannot pass by equality.
        require(
            all(
                len({t[key] for t in groups["S"]}) == 4
                for key in (
                    "initial_state_sha256",
                    "initial_rgb_sha256",
                    "initial_sensor_sha256",
                )
            )
            and all(
                len({t["recognizer_sha256"] for t in trials if t["lang"] == lang}) == 1
                for lang in ("en", "zh")
            ),
            "Repeated local layout or changed recognizer",
        )
        for t in trials:
            clips = Speaker("robotwin", reverse=t["reverse"], gentle=True).sounds
            require(
                t["utterances"]
                == [hashfile(AUDIO / t["lang"] / (name + ".wav")) for name in clips],
                "Different full-speech recording",
            )
        scope += "Local replication only. The historical delivery runs are excluded. "
    else:
        groups["prior_S"] = [
            r
            for r in read(reference)["episodes"]
            if r["mode"] == "serial" and r["context"] == "session"
        ]
        contrasts.extend([("prior_S", "A"), ("prior_S", "B")])
        scope += "Prior S comes from a separate frozen study. "
    summary = {k: group(v) for k, v in groups.items()}
    for key in ("S", "A", "B"):
        members = [r for r in measurements if r["condition"] == key]
        summary[key].update(
            moving_with_support_at_onset=sum(
                bool(
                    r.get("windows", {})
                    .get("first_audible", {})
                    .get("moving_with_support")
                )
                for r in members
            ),
            model_requested_observe=sum(
                bool(r["camera"].get("observe")) for r in members
            ),
            refresh_before_control=sum(
                any(
                    x["refresh_before_first_control"]
                    for x in r["camera"].get("observe", [])
                )
                for r in members
            ),
        )
        for field in (
            "audible_to_turn_ms",
            "control_to_turn_ms",
            "first_line_bytes",
            "decimal_fields",
            "first_delta_to_line_ms",
            "first_line_to_control_ms",
        ):
            summary[key]["medians"][field] = median(r.get(field) for r in members)
    return {
        "scope": scope + "Group medians use all observations.",
        "prior_sha256": None if no_historical else hashfile(reference),
        "plan": commands,
        "groups": summary,
        "contrasts": [differences(groups, a, b) for a, b in contrasts],
        "measurements": measurements,
    }


def check_schedule(report, runtime, group_name, schedule):
    """Tie the published data to the schedule written before collection."""
    digest = hashlib.sha256(json.dumps(schedule, indent=2).encode()).hexdigest()
    files = runtime["study_files"][group_name]
    declaration = runtime["declaration"]
    require(
        hashlib.sha256(json.dumps(declaration, indent=2).encode()).hexdigest()
        == files["predeclared.json"]
        and declaration["source_tar_sha256"] == files["source.tar.gz"]
        and declaration["plan_sha256"] == digest
        and declaration["model"] == "gpt-6.3-astra"
        and declaration["effort"] == "low",
        "Changed frozen study declaration",
    )
    before = 0
    for record, sample, spec in zip(
        runtime["trials"], report["episodes"], schedule, strict=True
    ):
        require(
            record["number"] == spec["number"]
            and record["condition"] == spec["condition"]
            and record["passed"] == sample["passed"]
            and record["complete"]
            and record["episode"] == sample["episode"]
            and sample["source_sha256"] == files["manifest.json"]
            and before <= record["begin"] < record["end"],
            "Changed trial order or source",
        )
        before = record["end"]
    require(
        len({t["episode"] for t in report["episodes"]}) == len(schedule)
        and digest == files["plan.json"],
        "Missing, repeated or replaced assignment",
    )


def check_published(report, runtime, reference=REFERENCE):
    check_schedule(report, runtime, "numerals", plan())
    study = report["numeral_study"]
    require(
        study == tables(report["episodes"], study["measurements"], reference=reference),
        "Changed timing table, initial conditions or trial schedule",
    )


def add_replication_option(parser):
    parser.add_argument(
        "--no-historical",
        action="store_true",
        help="Local replication only. Omit the separate historical delivery group. "
        "Keep all concurrent S/A/B comparisons and the full-speech follow-up.",
    )


def run(description, key, schedule, compare_method, *, reference=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--plan", action="store_true")
    if key in ("numeral_study", "holdout_study"):
        add_replication_option(parser)
    if reference is not None:
        parser.add_argument(
            "--reference",
            type=Path,
            default=reference,
            help="Use a new reference study captured from the same frozen checkout",
        )
    parser.add_argument("episodes", nargs="*", type=Path)
    args = parser.parse_args()
    local = getattr(args, "no_historical", False)
    if local and args.plan:
        parser.error("--no-historical is an analysis option. The plan is unchanged.")
    if local and reference is not None and args.reference.resolve() == reference:
        parser.error("--no-historical requires --reference with a local primary report")
    if args.plan:
        for p in schedule:
            print(
                "STREAMRUA_ROBOTWIN_CAPTURE=demand STREAMRUA_ROBOTWIN_RGBD=native "
                "STREAMRUA_RASTER_THREADS=3 STREAMRUA_ROBOTWIN_NUMERALS="
                + p["numerals"],
                "./run.sh v04 run robotwin",
                *p["args"],
            )
        return
    parents = {p.resolve().parent for p in args.episodes}
    if len(parents) != 1:
        parser.error("Supply all episode folders in acquisition order")
    trials = [episode(p) for p in args.episodes]
    options = {"reference": args.reference} if reference is not None else {}
    if local:
        options["no_historical"] = True
    print(
        json.dumps(
            {key: compare_method(parents.pop(), trials, **options), "episodes": trials},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    run(__doc__, "numeral_study", plan(), compare)
