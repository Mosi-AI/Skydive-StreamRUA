"""Cross-check published RoboTwin measurements against intact local recordings."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from streamrua.bench.audit import require
from streamrua.bench.recorder import hashfile
from streamrua.v04.audit import inspect, read
from streamrua.v04.metrics import measure
from tools.v04_robotwin_report import (
    direction_check,
    edit_camera,
    episode,
    interrupted_start,
    study,
)


def speech_order(texts, lang, reverse):
    """Check direction words only after the run. Never used in a prompt."""
    if lang not in ("zh", "en") or len(texts) != 2:
        return False
    if lang == "zh":
        words = [re.findall("[左右]", t) for t in texts]
        required = [["左"], ["右"]]
    else:
        words = [re.findall(r"\b(?:left|right)\b", t.lower()) for t in texts]
        required = [["left"], ["right"]]
    return words == (required[::-1] if reverse else required)


def spoken_intent(run):
    """Check the edit and the extra spoken cooperative goal, if present."""
    texts = run["transcripts"]
    if run.get("team"):
        if len(texts) != 3:
            return False
        final = texts[2].casefold()
        if run["lang"] == "zh":
            if not all(term in final for term in ("手", "绿", "另", "盒")):
                return False
        elif not {"arms", "green", "other", "box"} <= set(re.findall("[a-z]+", final)):
            return False
        texts = texts[:2]
    return speech_order(texts, run["lang"], run["reverse"])


def input_checks(folder, transcripts):
    """Look for verbatim later speech or scene labels in archived inputs."""
    count = 0
    for path in sorted(folder.glob("q[0-9]*/input.json")):
        doc = read(path)
        version = doc["version"]
        prompt = doc["prompt"].casefold()
        require(
            1 <= version <= len(transcripts)
            and transcripts[version - 1].casefold() in prompt
            and not any(text.casefold() in prompt for text in transcripts[version:]),
            "Missing current or leaked future speech",
        )
        require(
            not re.search(
                r"\b(red|jade|violet|objects|bins|bin_left|bin_right|inter_arm_250hz_Ns|"
                r"(?:right_)?(?:finger_impulse_Ns|impulses_250hz_Ns))\b",
                doc["observation"],
                flags=re.IGNORECASE,
            ),
            "Actor or contact labels in sensor text",
        )
        count += 1
    return count


def latency_fields(run, metrics):
    """Compare separately implemented stage measurements on the same clock."""
    require(
        metrics["id"] == run["episode"]
        and metrics["steps"] == run["ticks"]
        and metrics["starts"] == run["moves"]
        and metrics["stale_new_starts"] == run["stale_starts"]
        and metrics["discarded_moves"] == run["discarded"],
        "Action counts differ",
    )
    fields = {
        "asr_ms": "clip_to_recognition_ms",
        "accept_ms": "recognition_to_acceptance_ms",
        "dispatch_ms": "dispatch_ms",
        "elapsed_to_motion_ms": "first_move_ms",
        "final_to_control_ms": "final_to_control_ms",
        "request_to_control_ms": "takeover_ms",
        "speech_to_control_ms": "clip_to_control_ms",
    }
    checks = 0
    for t in metrics["turns"]:
        record = run[f"v{t['version']}"]
        for main, local in fields.items():
            require(t[main] == record[local], f"Timing differs for {main}")
            checks += int(t[main] is not None)
        # Early trials have packet logs but no stored voice-onset field.
        if t["onset_packet_ms"] is not None:
            require(
                t["onset_to_asr_ms"] == record["audible_to_recognition_ms"]
                and t["onset_to_control_ms"] == record["audible_to_control_ms"],
                "Acoustic timing differs",
            )
            checks += 2
        if t["version"] == 2 and run.get("turn_ms") is not None:
            require(
                math.isclose(
                    t["request_to_direction_ms"], run["turn_ms"], abs_tol=0.00051
                ),
                "Turn timing differs",
            )
            checks += 1
    return checks


def paired_corrections(root, main, extra):
    """Only the correction audio changes in each English wording pair."""
    trials = [
        row
        for row in main + extra
        if row["lang"] == "en" and row["reuse_frame_enabled"]
    ]
    pairs = []
    for seed, reverse in ((1, False), (1, True), (3, False)):
        group = [r for r in trials if r["seed"] == seed and r["reverse"] == reverse]
        require(len(group) == 2, "Missing English wording pair")
        full, short = sorted(group, key=lambda r: r["brief"])
        full_config, short_config = [
            read(root / r["episode"] / "config.json") for r in (full, short)
        ]
        require(
            not full_config["brief"]
            and {**full_config, "brief": True} == short_config
            and all(
                full[k] == short[k]
                for k in (
                    "initial_sensor_sha256",
                    "initial_state_sha256",
                    "initial_rgb_sha256",
                    "source_sha256",
                    "sensor_protocol_sha256",
                    "recognizer_sha256",
                    "capture",
                )
            )
            and full["utterances"][0] == short["utterances"][0]
            and full["utterances"][1] != short["utterances"][1]
            and full["transcripts"][0] == short["transcripts"][0]
            and full["transcripts"][1] != short["transcripts"][1],
            "Unmatched correction experiment",
        )
        pairs.append(
            {
                "seed": seed,
                "reverse": reverse,
                "full": full["episode"],
                "short": short["episode"],
                "full_passed": full["passed"],
                "short_passed": short["passed"],
            }
        )
    return pairs


def inventory(root):
    """Include a trial even when startup failed before its config was saved."""
    found = set()
    for path in root.iterdir():
        if not path.is_dir():
            continue
        if re.fullmatch(
            r"\d{8}-\d{6}-robotwin-(?:en|zh)-(?:stream|serial)-.+", path.name
        ):
            found.add(path.name)
        elif (path / "config.json").is_file():
            config = read(path / "config.json")
            if config.get("command") == "run" and config.get("scene") == "robotwin":
                found.add(path.name)
    return found


def verify(
    root, reports, *, asr=False, complete=False, reference=None, no_historical=False
):
    root = root.resolve(strict=True)
    seen = set()
    groups = {}
    included = {}
    interruptions = []
    for path in reports:
        require(path.name not in groups, "Repeated results file")
        published = read(path)
        if no_historical:
            require(
                ("numeral_study" in published and reference is None)
                or ("holdout_study" in published and reference is not None),
                "Local mode requires a numerical study or a holdout with --reference",
            )
        group = {
            "report_sha256": hashfile(path),
            "episodes": 0,
            "passed": 0,
            "physical_substeps": 0,
            "attributed_starts": 0,
            "obsolete_starts": 0,
            "speech_pairs_in_expected_order": 0,
            "checked_input_prompts": 0,
            "rerun_utterances": 0,
            "matched_timing_fields": 0,
        }
        groups[path.name] = group
        runs = published["episodes"]
        for interruption in published.get("startup_interruptions", []):
            name, retry = interruption["episode"], interruption["retried_as"]
            require(
                name not in seen
                and Path(name).name == name
                and Path(retry).name == retry
                and retry == runs[-1]["episode"]
                and not (root / name).is_symlink()
                and not (root / retry).is_symlink()
                and interrupted_start(root / name, root / retry) == interruption,
                "Missing startup evidence or different retry",
            )
            seen.add(name)
            interruptions.append(interruption)
        included[path.name] = runs
        for run in runs:
            name = run["episode"]
            folder = root / name
            require(
                name not in seen
                and name == Path(name).name
                and folder.resolve(strict=True).parent == root
                and not folder.is_symlink(),
                "Invalid or duplicate episode",
            )
            seen.add(name)
            require(episode(folder) == run, f"Changed measurement in {name}")
            receipt = inspect(folder, reprocess=asr)
            require(
                receipt["integrity"]
                and receipt["receipt_sha256"] == run["hashes_sha256"]
                and receipt["recorded_success"]
                == receipt["rescored_success"]
                == run["passed"]
                and receipt["starts"] == run["moves"],
                f"Independent audit failed for {name}",
            )
            group["episodes"] += 1
            group["passed"] += int(run["passed"])
            group["physical_substeps"] += run["verified_physics_times"]
            group["attributed_starts"] += run["moves"]
            group["obsolete_starts"] += run["stale_starts"]
            order = spoken_intent(run)
            require(
                order or not run["passed"], f"Unexpected spoken directions in {name}"
            )
            group["speech_pairs_in_expected_order"] += int(order)
            prompts = input_checks(folder, run["transcripts"])
            require(prompts == receipt["generations"], "Incomplete model request logs")
            group["checked_input_prompts"] += prompts
            group["rerun_utterances"] += receipt["instructions"] if asr else 0
            group["matched_timing_fields"] += latency_fields(run, measure(folder))
        if "dual" in published:
            from tools.v04_robotwin_dual_report import load_evidence, summarize

            require(summarize(runs) == published["dual"], "Changed dual-arm controls")
            require(
                [load_evidence(root / run["episode"]) for run in runs]
                == published["loads"],
                "Changed dual-arm lift intervals",
            )
        if "age_study" in published:
            from tools.v04_robotwin_age import summarize as age_summary

            require(
                age_summary(root, runs) == published["age_study"],
                "Different controls or image age evidence",
            )
        if "box_study" in published:
            from tools.v04_robotwin_box import compare

            require(
                compare(root, runs) == published["box_study"],
                "Different speech controls or load evidence",
            )
        if "numeral_study" in published:
            from tools.v04_robotwin_numerals import compare as compare_numerals

            require(
                compare_numerals(root, runs, no_historical=no_historical)
                == published["numeral_study"],
                "Different numeral instruction or timing evidence",
            )
        if "box_holdout_study" in published:
            from tools.v04_robotwin_boxholdout import compare as box_holdout

            options = {"reference": reference} if reference is not None else {}
            require(
                box_holdout(root, runs, **options) == published["box_holdout_study"],
                "Different box correction or paired controls",
            )
        if "holdout_study" in published:
            from tools.v04_robotwin_holdout import compare as holdout

            options = {"reference": reference} if reference is not None else {}
            require(
                holdout(root, runs, no_historical=no_historical, **options)
                == published["holdout_study"],
                "Different holdout inputs or timing evidence",
            )
        if "study" in published:
            delivery = runs[0].get("gentle", False) and not runs[0]["brief"]
            reuse = runs[0].get("gentle", False) and not delivery
            steering = runs[0].get("brief", False) and not reuse
            count = 16 if delivery else 8 if steering or reuse else 32
            actual = study(
                runs[:count], steering=steering, reuse=reuse, delivery=delivery
            )
            require(actual == published["study"], "Changed comparison")
            if delivery:
                require(
                    [edit_camera(root / r["episode"]) for r in runs]
                    == published["edit_cameras"],
                    "Changed camera attribution",
                )
            if "directions" in published:
                require(
                    direction_check(runs[:count], runs[count:])
                    == published["directions"],
                    "Changed counterfactual",
                )
            else:
                require(len(runs) == count, "Unexpected extra trial")
    if complete:
        available = inventory(root)
        require(
            available == seen,
            f"Episode inventory mismatch {sorted(available.symmetric_difference(seen))}",
        )
    result = {
        "groups": groups,
        "totals": {
            key: sum(g[key] for g in groups.values())
            for key in next(iter(groups.values()))
            if key != "report_sha256"
        },
        "asr": asr,
        "complete_trial_inventory": complete,
        "scope": (
            "File digests, transcript direction, verbatim future transcript and "
            "sensor label scans, action attribution, rescoring, "
            "independent timing and study reconstruction. Native visual replay "
            "is a separate check on individually identified recordings."
        ),
    }
    if {"robotwin-demand.json", "robotwin-semantic.json"} <= included.keys():
        result["wording_pairs"] = paired_corrections(
            root, included["robotwin-demand.json"], included["robotwin-semantic.json"]
        )
    if interruptions:
        result["startup_interruptions"] = interruptions
        result["launches_including_interrupted_startups"] = len(seen)
    return result


def main():
    from tools.v04_robotwin_numerals import add_replication_option

    parser = argparse.ArgumentParser(description=__doc__)
    add_replication_option(parser)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--asr", action="store_true")
    parser.add_argument(
        "--complete",
        action="store_true",
        help="Require coverage of every RoboTwin spoken run in the raw directory",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Matching prior-stage report for a new holdout replication",
    )
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            verify(
                args.raw,
                args.reports,
                asr=args.asr,
                complete=args.complete,
                reference=args.reference,
                no_historical=args.no_historical,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
