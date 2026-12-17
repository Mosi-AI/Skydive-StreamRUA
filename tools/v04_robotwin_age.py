"""Compare two explicit limits on reuse of a historical camera observation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from streamrua.bench.audit import read, require, rows
from tools.v04_robotwin_report import command, edit_camera, episode, median, ms


def design():
    """Balance language, direction, layout and the order of the two limits."""
    for i, (seed, reverse) in enumerate(
        (
            (0, False),
            (1, False),
            (2, True),
            (3, True),
            (1, True),
            (0, True),
            (3, False),
            (2, False),
        )
    ):
        for seconds in (6, 12) if i % 2 == 0 else (12, 6):
            yield {
                "seed": seed,
                "lang": ("zh", "en")[seed % 2],
                "reverse": reverse,
                "mode": "stream",
                "context": "steer",
                "cancel_at": "final",
                "anchor_enabled": True,
                "reuse_frame_enabled": True,
                "gentle": True,
                "brief": False,
                "anchor_age": seconds,
            }


def args(spec):
    return [*command(spec).split()[4:], "--anchor-age", str(spec["anchor_age"])]


def view_history(folder):
    """Locate model-requested refreshes and associate them with current readings."""
    camera = edit_camera(folder)
    if not camera["edit_dispatched"]:
        return camera
    events = rows(folder / "events.jsonl")
    edit = [e for e in events if e.get("version") == 2]
    accepted = next(e["received"] for e in edit if e["kind"] == "request")
    views = [e for e in edit if e["kind"] == "dispatch"]
    first = views[0]
    active = next((e for e in edit if e["kind"] == "start"), None)
    packet = read(folder / f"q{first['seq']:03d}/input.json")
    fresh = next((e for e in views if e["started"] <= e["captured"]), None)
    observed = []
    for e in edit:
        if e["kind"] != "line" or e["line"] != "OBSERVE":
            continue
        source = (folder / f"q{e['seq']:03d}/output.txt").read_text(encoding="utf8")
        require("OBSERVE" in source.splitlines(), "Missing raw model OBSERVE")
        update = next((v for v in views if v["seq"] == e["seq"] + 1), None)
        observed.append(
            {
                "seq": e["seq"],
                "requested_step": e["step"],
                "refresh_step": update["step"] if update else None,
                "refresh_before_first_control": bool(
                    update and (not active or update["seq"] <= active["seq"])
                ),
            }
        )
    age_ns = packet.get("anchor_elapsed_ns")
    if camera["historical"]:
        require(
            age_ns == first["started"] - first["captured"]
            and "Only the following joint and gripper readings are live."
            in packet["prompt"]
            and "RGB-D head camera" not in packet["observation"]
            and "Measured opening" in packet["observation"]
            and "Arm joints deg" in packet["observation"],
            "Historical view is missing explicit attribution or current encoders",
        )
    limit = read(folder / "config.json").get("anchor_age")
    require(
        packet.get("anchor_age") == limit
        and (limit is not None or not camera["historical"]),
        "Missing or inconsistent explicit camera expiry",
    )
    camera.update(
        anchor_age=limit,
        historical_age_ns=age_ns,
        encoder_step=packet["step"],
        first_fresh_step=fresh["step"] if fresh else None,
        first_fresh_after_acceptance_ms=ms(accepted, fresh["captured"])
        if fresh
        else None,
        control_step=active["step"] + 1 if active else None,
        observe=observed,
    )
    return camera


def summarize(root, trials):
    plan = list(design())
    require(
        len(trials) == len(plan) == len({r["episode"] for r in trials}),
        "Missing or repeated age condition",
    )
    require(len({r["source_sha256"] for r in trials}) == 1, "Different frozen code")
    cameras = []
    configs = []
    for trial, spec in zip(trials, plan, strict=True):
        require(
            all(trial[k] == v for k, v in spec.items())
            and trial["model"] == "gpt-6.3-astra"
            and trial["rgbd"] == "native"
            and trial["capture"] == "demand"
            and not trial.get("dual_arm"),
            "Changed history comparison",
        )
        folder = root / trial["episode"]
        cameras.append(view_history(folder))
        config = read(folder / "config.json")
        require(config.pop("anchor_age") == trial["anchor_age"], "Wrong time limit")
        configs.append(config)
    pairs = []
    fields = (
        "takeover_ms",
        "final_to_control_ms",
        "audible_to_control_ms",
        "first_move_ms",
        "first_delta_ms",
    )
    for index in range(0, len(trials), 2):
        short, long = sorted(trials[index : index + 2], key=lambda x: x["anchor_age"])
        require(
            configs[index] == configs[index + 1]
            and all(
                short[k] == long[k]
                for k in (
                    "initial_state_sha256",
                    "initial_rgb_sha256",
                    "initial_sensor_sha256",
                    "sensor_protocol_sha256",
                    "recognizer_sha256",
                    "utterances",
                    "transcripts",
                )
            )
            and read(root / short["episode"] / "q001/input.json")["prompt"]
            == read(root / long["episode"] / "q001/input.json")["prompt"],
            "Different control, initial scene, ASR, audio or starting prompt",
        )
        success = short["passed"] and long["passed"]
        reduction = {}
        if success:
            for key in fields:
                reduction[key] = round(
                    100 * (1 - long["v2"][key] / short["v2"][key]), 5
                )
        pairs.append(
            {
                "seed": short["seed"],
                "reverse": short["reverse"],
                "six": short["episode"],
                "twelve": long["episode"],
                "both_passed": success,
                "reduction_pct": reduction,
            }
        )
    groups = {}
    for limit in (6, 12):
        indices = [i for i, r in enumerate(trials) if r["anchor_age"] == limit]
        instructions = [trials[i].get("v2", {}) for i in indices]
        groups[str(limit)] = {
            "n": len(indices),
            "passed": sum(trials[i]["passed"] for i in indices),
            "direct_interruptions": sum(
                bool(r.get("interrupted")) for r in instructions
            ),
            "historical": sum(bool(r.get("anchor_used")) for r in instructions),
            "omitted_upload": sum(
                bool(r.get("image_reused_without_upload")) for r in instructions
            ),
            "requested_observation": sum(
                bool(cameras[i].get("observe")) for i in indices
            ),
            "refresh_before_control": sum(
                any(
                    x["refresh_before_first_control"]
                    for x in cameras[i].get("observe", [])
                )
                for i in indices
            ),
            "stale_starts": sum(trials[i]["stale_starts"] for i in indices),
            "medians": {k: median(r.get(k) for r in instructions) for k in fields},
            "accepted_to_turn_ms": median(trials[i].get("turn_ms") for i in indices),
        }
    successful = [p["reduction_pct"] for p in pairs if p["both_passed"]]
    return {
        "groups": groups,
        "matched_pairs": pairs,
        "both_passed": len(successful),
        "median_reduction_pct": {k: median(r[k] for r in successful) for k in fields},
        "edit_cameras": cameras,
        "scope": "One assigned difference in full-sentence streaming trials. "
        "Group medians use every observed timing. Matched reductions compare "
        "12 seconds versus 6 seconds in pairs with two successful deliveries.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("episodes", type=Path, nargs="*")
    opts = parser.parse_args()
    if opts.plan:
        for spec in design():
            print(
                "STREAMRUA_ROBOTWIN_CAPTURE=demand ./run.sh v04 run robotwin",
                *args(spec),
            )
        return
    parents = {folder.resolve().parent for folder in opts.episodes}
    require(len(parents) == 1, "Supply the planned trials from a single directory")
    trials = [episode(path) for path in opts.episodes]
    print(
        json.dumps(
            {"age_study": summarize(parents.pop(), trials), "episodes": trials},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
