"""Compare full and compact spoken changes of destination after each run ends."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from pathlib import Path

from streamrua.bench.audit import read, require, rows
from streamrua.v04.robotwin.score import EPS, LIFT, SUBSTEPS, TURN_DELTA
from tools.v04_robotwin_age import args as age_args
from tools.v04_robotwin_age import design as age_design
from tools.v04_robotwin_age import view_history
from tools.v04_robotwin_report import audible_packet, episode, median, ms
from tools.v04_robotwin_verify import speech_order


def design():
    """Cross all layouts and directions. Counterbalance order within language."""
    for spec in age_design():
        yield {**spec, "anchor_age": 6, "box": spec["anchor_age"] == 12}


def args(spec):
    return age_args(spec) + (["--box"] if spec["box"] else [])


def support(states, step, direction):
    """Read the last complete measured state. No interpolation across speech."""
    require(0 < step < len(states), "No measured speech boundary")
    prev, now = states[step - 1 : step + 1]
    first, a, b = (s["objects"]["red"] for s in (states[0], prev, now))
    lift = b[2] - first[2]
    load = direction * (b[0] - a[0])
    tool = direction * (now["eef"][0] - prev["eef"][0])
    contacts = [min(x[:2]) for x in now["impulses_250hz_Ns"]["red"]]
    require(len(contacts) == SUBSTEPS, "Incomplete contact sample")
    return {
        "step": step,
        "lift_mm": round(1000 * lift, 6),
        "toward_initial_mm": round(1000 * direction * (b[0] - first[0]), 6),
        "load_advance_mm": round(1000 * load, 6),
        "tcp_advance_mm": round(1000 * tool, 6),
        "supported_substeps": sum(x > EPS for x in contacts),
        "min_pad_impulse_Ns": min(contacts),
        "moving_with_support": (
            lift >= LIFT and min(contacts) > EPS and min(load, tool) > TURN_DELTA
        ),
    }


def evidence(folder, trial):
    """Bind the actual ASR, camera and physical grip to each spoken correction."""
    audio = read(folder / "speech.json")["utterances"]
    result = {
        "episode": folder.name,
        "direction_words_match": speech_order(
            trial["transcripts"], trial["lang"], trial["reverse"]
        ),
        "camera": view_history(folder),
    }
    if len(audio) < 2 or "v2" not in trial:
        require(not trial["passed"], "Delivery without a spoken correction")
        return result
    clip = audio[1]
    destination = "left" if trial["reverse"] else "right"
    require(
        clip["clip"] == ("box-" if trial.get("box") else "") + destination
        and clip["text"] == trial["transcripts"][1],
        "Unexpected audio fixture or substituted transcript",
    )
    events = rows(folder / "events.jsonl")
    edit = next(e for e in events if e["kind"] == "request" and e["version"] == 2)
    times = {
        "clip_start": clip["start"],
        "first_packet": clip["chunks"][0]["at"],
        "first_audible": audible_packet(folder, clip),
        "asr_final": clip["final"],
        "accepted": edit["received"],
    }
    require(list(times.values()) == sorted(times.values()), "Wrong audio clock order")
    steps = rows(folder / "steps.jsonl")
    states = [s["state"] for s in steps]
    ends = [s["end"] for s in steps]
    windows = {
        key: support(states, bisect_right(ends, at) - 1, -1 if trial["reverse"] else 1)
        for key, at in times.items()
    }
    start = windows["clip_start"]["step"]
    stop = windows["accepted"]["step"]
    require(stop == edit["step"], "Arrival and acceptance steps differ")
    impulses = [
        min(c[:2])
        for sample in states[start : stop + 1]
        for c in sample["impulses_250hz_Ns"]["red"]
    ]
    require(len(impulses) == (1 + stop - start) * SUBSTEPS, "Missing substep")
    result.update(
        windows=windows,
        edit_substeps=len(impulses),
        supported_edit_substeps=sum(x > EPS for x in impulses),
        audible_to_last_packet_ms=ms(times["first_audible"], clip["chunks"][-1]["at"]),
        partial_matches_final=any(p["text"] == clip["text"] for p in clip["parts"]),
        partial_count=len(clip["parts"]),
        last_partial=clip["parts"][-1]["text"] if clip["parts"] else None,
    )
    return result


def compare(root, trials):
    plan = list(design())
    require(
        len(trials) == len(plan) == len({t["episode"] for t in trials})
        and len({t["source_sha256"] for t in trials}) == 1,
        "Missing or repeated speech condition or changed source",
    )
    records, configs = [], []
    for trial, spec in zip(trials, plan, strict=True):
        folder = root / trial["episode"]
        cfg = read(folder / "config.json")
        require(
            all(trial.get(k, False) == v for k, v in spec.items())
            and trial["model"] == "gpt-6.3-astra"
            and trial["capture"] == "demand"
            and trial["rgbd"] == "native"
            and not trial.get("dual_arm")
            and cfg.pop("box", False) is spec["box"],
            "Unexpected condition",
        )
        configs.append(cfg)
        records.append(evidence(folder, trial))

    metrics = (
        "audible_to_recognition_ms",
        "last_packet_to_recognition_ms",
        "first_delta_ms",
        "first_move_ms",
        "takeover_ms",
        "final_to_control_ms",
        "audible_to_control_ms",
    )
    accepted = [
        trial["passed"] and rec["direction_words_match"]
        for trial, rec in zip(trials, records, strict=True)
    ]
    pairs = []
    for i in range(0, len(trials), 2):
        full, compact = sorted(trials[i : i + 2], key=lambda t: t.get("box", False))
        require(
            configs[i] == configs[i + 1]
            and all(
                full[k] == compact[k]
                for k in (
                    "initial_state_sha256",
                    "initial_rgb_sha256",
                    "initial_sensor_sha256",
                    "sensor_protocol_sha256",
                    "recognizer_sha256",
                )
            )
            and full["utterances"][0] == compact["utterances"][0]
            and (
                min(len(t["utterances"]) for t in (full, compact)) < 2
                or full["utterances"][1] != compact["utterances"][1]
            ),
            "Unmatched speech pair",
        )
        same_prompt = (
            read(root / full["episode"] / "q001/input.json")["prompt"]
            == read(root / compact["episode"] / "q001/input.json")["prompt"]
        )
        both = all(accepted[i : i + 2])
        change = {}
        if both and same_prompt:
            change = {
                key: round(100 * (1 - compact["v2"][key] / full["v2"][key]), 5)
                for key in metrics
            }
        pairs.append(
            {
                "full": full["episode"],
                "compact": compact["episode"],
                "both_passed_with_direction": both,
                "same_initial_prompt": same_prompt,
                "reduction_pct": change,
            }
        )

    groups = {}
    for box in (False, True):
        indices = [
            i for i, trial in enumerate(trials) if trial.get("box", False) == box
        ]
        edits = [trials[i].get("v2", {}) for i in indices]
        groups["compact" if box else "full"] = {
            "n": len(indices),
            "physical_passes": sum(trials[i]["passed"] for i in indices),
            "passes_with_direction": sum(accepted[i] for i in indices),
            "direct_interruptions": sum(bool(e.get("interrupted")) for e in edits),
            "historical_inputs": sum(bool(e.get("anchor_used")) for e in edits),
            "moving_at_all_five_checks": sum(
                "windows" in records[i]
                and all(
                    w["moving_with_support"] for w in records[i]["windows"].values()
                )
                for i in indices
            ),
            "medians": {key: median(e.get(key) for e in edits) for key in metrics},
        }
    reductions = [p["reduction_pct"] for p in pairs if p["reduction_pct"]]
    return {
        "groups": groups,
        "matched_pairs": pairs,
        "median_reduction_pct": {
            k: median(change[k] for change in reductions) for k in metrics
        },
        "evidence": records,
        "scope": "Only the second audio fixture changes. Group medians include each "
        "available measurement. Percentage changes compare compact to full corrections "
        "in pairs with identical starting prompts, correct ASR direction and two "
        "physical passes. All failures remain in the groups. The five grip checks "
        "are diagnostics at the latest completed control boundary.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("episodes", type=Path, nargs="*")
    options = parser.parse_args()
    if options.plan:
        for spec in design():
            print(
                "STREAMRUA_ROBOTWIN_CAPTURE=demand ./run.sh v04 run robotwin",
                *args(spec),
            )
        return
    parents = {folder.resolve().parent for folder in options.episodes}
    require(len(parents) == 1, "Supply all folders from one speech study")
    trials = [episode(folder) for folder in options.episodes]
    print(
        json.dumps(
            {"box_study": compare(parents.pop(), trials), "episodes": trials},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
