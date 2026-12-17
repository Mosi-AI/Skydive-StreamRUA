"""Rebuild the opt-in dual-arm capability checks in predeclared order."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from streamrua.bench.audit import require, rows
from streamrua.v04.robotwin.score import EPS, SETTLE_DRIFT, SUBSTEPS, TRANSFER
from tools.v04_robotwin_report import episode


def design():
    """Two matched layout reversals and two controls without a future follow-up."""
    for seed, reverse, team in (
        (0, False, True),
        (1, True, True),
        (2, True, True),
        (3, False, True),
        (0, True, True),
        (1, False, True),
        (0, False, False),
        (1, True, False),
    ):
        yield {
            "seed": seed,
            "lang": ("zh", "en")[seed % 2],
            "reverse": reverse,
            "team": team,
            "dual_arm": True,
            "gentle": True,
            "brief": False,
            "mode": "stream",
            "context": "steer",
            "anchor_enabled": True,
            "reuse_frame_enabled": True,
            "cancel_at": "final",
        }


def args(spec):
    return [
        "--dual-arm",
        *(["--team"] if spec["team"] else []),
        "--seed",
        str(spec["seed"]),
        "--lang",
        spec["lang"],
        "--mode",
        spec["mode"],
        "--context",
        spec["context"],
        "--cancel-at",
        spec["cancel_at"],
        "--anchor",
        "--reuse-frame",
        "--gentle",
        *(["--reverse"] if spec["reverse"] else []),
    ]


def carrying_windows(states, obj):
    """Describe even a failed multistage transfer without changing its verdict."""
    fields = {
        "left": "impulses_250hz_Ns",
        "right": "right_impulses_250hz_Ns",
    }
    heights = [state["objects"][obj][2] for state in states]
    groups = itertools.groupby(
        range(len(states)), key=lambda i: heights[i] - heights[0] >= TRANSFER
    )
    windows = []
    gaps = []
    for lifted, samples in groups:
        if not lifted:
            continue
        ticks = list(samples)
        first, last = ticks[0], ticks[-1]
        if windows:
            gap = range(windows[-1]["last"] + 1, first)
            clear = [
                i
                for i in gap
                if abs(heights[i] - heights[0]) <= SETTLE_DRIFT
                and all(
                    max(row[:2]) <= EPS
                    for field in fields.values()
                    for row in states[i][field][obj]
                )
            ]
            longest = max(
                (
                    [index for _, index in group]
                    for _, group in itertools.groupby(
                        enumerate(clear), key=lambda item: item[1] - item[0]
                    )
                ),
                key=len,
                default=[],
            )
            gaps.append(
                {
                    "first": gap.start,
                    "last": gap.stop - 1,
                    "longest_ungripped_at_initial_height": (
                        [longest[0], longest[-1]] if longest else None
                    ),
                    "midpoint_center_mm": (
                        [
                            round(value * 1000, 3)
                            for value in states[longest[len(longest) // 2]]["objects"][
                                obj
                            ][:3]
                        ]
                        if longest
                        else None
                    ),
                }
            )
        windows.append(
            {
                "first": first,
                "last": last,
                "peak_lift_mm": round(
                    1000 * (max(heights[first : last + 1]) - heights[0]), 3
                ),
                "substeps": len(ticks) * SUBSTEPS,
                "bilateral_substeps": {
                    side: sum(
                        min(row[:2]) > EPS
                        for i in ticks
                        for row in states[i][field][obj]
                    )
                    for side, field in fields.items()
                },
            }
        )
    return {"raised": windows, "gaps": gaps}


def load_evidence(folder):
    states = [sample["state"] for sample in rows(folder / "steps.jsonl")]
    return {
        "episode": folder.name,
        "red": carrying_windows(states, "red"),
        "green": carrying_windows(states, "jade"),
    }


def summarize(results):
    plan = list(design())
    require(len(results) == len(plan), "Incomplete dual-arm group")
    require(
        len({t["episode"] for t in results}) == len(plan), "Duplicate dual-arm trial"
    )
    require(len({t["source_sha256"] for t in results}) == 1, "Changed source")
    for trial, spec in zip(results, plan, strict=True):
        require(
            all(trial[k] == v for k, v in spec.items())
            and trial["model"] == "gpt-6.3-astra"
            and trial["capture"] == "demand"
            and trial["rgbd"] == "native",
            "Changed dual-arm condition",
        )
        if trial["passed"]:
            require(
                trial["completed"] and all(trial["checks"].values()), "Incomplete pass"
            )
            if trial["team"]:
                second = trial["second_transfer"]
                require(
                    second["passed"]
                    and trial["carrier"] != second["carrier"]
                    and all(second["checks"].values()),
                    "Missing cooperation",
                )
    pairs = []
    for i in range(2):
        base, mirror, shorter = (results[i + j] for j in (0, 4, 6))
        for key in (
            "initial_state_sha256",
            "initial_sensor_sha256",
            "initial_rgb_sha256",
            "sensor_protocol_sha256",
            "recognizer_sha256",
        ):
            require(base[key] == mirror[key] == shorter[key], f"Changed {key}")
        require(
            base["first_prompt_sha256"] == shorter["first_prompt_sha256"]
            and base["utterances"][:1] == shorter["utterances"][:1],
            "Future follow-up changed initial model input",
        )
        pairs.append(
            {
                "seed": base["seed"],
                "base": base["episode"],
                "mirror": mirror["episode"],
                "two_utterances": shorter["episode"],
                "unchanged_camera_and_state": True,
                "unchanged_first_prompt_without_follow_up": True,
                "both_directions_passed": base["passed"] and mirror["passed"],
            }
        )
    groups = {}
    for team, key in ((True, "team"), (False, "dual_arm")):
        group = [row for row in results if row["team"] == team]
        groups[key] = {
            "n": len(group),
            "passed": sum(r["passed"] for r in group),
            "native_completions": sum(bool(r.get("completed")) for r in group),
            "interrupted": sum(bool(r.get("v2", {}).get("interrupted")) for r in group),
            "rejected": sum(r["rejected"] for r in group),
            "stale_starts": sum(r["stale_starts"] for r in group),
            "arm_selection": {
                arm: sum(r["arm_selection"][arm] for r in group)
                for arm in ("L", "R", "LR")
            },
        }
    return {
        "groups": groups,
        "matched_controls": pairs,
        "scope": "Descriptive simulation checks. A team pass requires sustained bilateral contact on the first arm and on the other arm for the second transfer.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="*")
    parser.add_argument("--plan", action="store_true")
    opts = parser.parse_args()
    if opts.plan:
        for trial in design():
            print(
                "STREAMRUA_ROBOTWIN_CAPTURE=demand ./run.sh v04 run robotwin",
                *args(trial),
            )
        return
    runs = [episode(folder) for folder in opts.episodes]
    print(
        json.dumps(
            {
                "dual": summarize(runs),
                "episodes": runs,
                "loads": [load_evidence(folder) for folder in opts.episodes],
            },
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
