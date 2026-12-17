"""Rebuild the frozen S/B follow-up, separating new layouts from reversed tasks."""

from __future__ import annotations

import json
from pathlib import Path

from streamrua.bench.audit import read, require, rows
from streamrua.bench.recorder import hashfile
from tools.v04_robotwin_numerals import (
    assignments,
    check_schedule,
    commands_for,
    group,
    matched,
    measure_trials,
    run,
)
from tools.v04_robotwin_numerals import check_published as check_primary
from tools.v04_robotwin_numerals import tables as primary_tables
from tools.v04_robotwin_report import digest, median

REFERENCE = Path(__file__).resolve().parents[1] / "docs/v04/robotwin-numerals.json"
BLOCKS = (
    (4, "SB", False),
    (3, "BS", True),
    (0, "SB", True),
    (7, "BS", False),
    (5, "SB", True),
    (2, "BS", False),
    (1, "SB", False),
    (6, "BS", True),
)
INITIAL = ("initial_state_sha256", "initial_rgb_sha256", "initial_sensor_sha256")


def plan():
    return commands_for(assignments(BLOCKS))


def layout(folder, trial):
    """Measure initial positions offline, after all actions have finished."""
    with (folder / "steps.jsonl").open() as log:
        initial = json.loads(next(log))["state"]
    require(
        initial["step"] == 0 and digest(initial) == trial["initial_state_sha256"],
        "Different initial physical state",
    )
    return {
        "seed": trial["seed"],
        "cube_pose": initial["objects"]["red"],
        "bins": initial["bins"],
        **{k: trial[k] for k in INITIAL},
    }


def edit_reply(folder):
    """Inspect the unmodified first reply after a correction, including OBSERVE."""
    first = next(
        (
            e
            for e in rows(folder / "events.jsonl")
            if e.get("kind") == "dispatch" and e.get("version") == 2
        ),
        None,
    )
    if first is None:
        return None
    output = folder / f"q{first['seq']:03d}/output.txt"
    text = output.read_text(encoding="utf8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return {
        "seq": first["seq"],
        "sha256": hashfile(output),
        "bytes": output.stat().st_size,
        "move_lines": sum(line.split()[0] == "MOVE" for line in lines),
        "ends_in_observe": bool(lines and lines[-1] == "OBSERVE"),
    }


def compare(root, trials, *, reference=REFERENCE, no_historical=False):
    measurements = measure_trials(root, trials, list(assignments(BLOCKS)))
    for t, m in zip(trials, measurements, strict=True):
        m["edit_reply"] = edit_reply(root / t["episode"])
    layouts = []
    for a, b in zip(trials[::2], trials[1::2], strict=True):
        start = layout(root / a["episode"], a)
        require(start == layout(root / b["episode"], b), "Different layout within pair")
        layouts.append(start)
    return tables(
        trials,
        measurements,
        layouts,
        reference=reference,
        no_historical=no_historical,
    )


def identity(trial):
    return trial["seed"], trial["lang"], trial["reverse"]


def compare_pairs(members):
    """Count all outcomes, including failures and edits lacking a takeover."""
    split = {
        name: sorted(
            [(t, m) for t, m in members if m["condition"] == name],
            key=lambda pair: identity(pair[0]),
        )
        for name in ("S", "B")
    }
    serial, compact = ([t for t, _ in split[k]] for k in ("S", "B"))
    require(
        len({identity(t) for t in serial}) == len(serial)
        and len(members) == len(serial) + len(compact),
        "Duplicate or unexpected S/B pair",
    )
    contrast = matched("S", "B", serial, compact)
    pairs = contrast["pairs"]
    for t, p in zip(serial, pairs, strict=True):
        p.update(lang=t["lang"], reverse=t["reverse"])
    outcomes = {
        "both_pass": sum(p["old_passed"] and p["new_passed"] for p in pairs),
        "lost": sum(p["old_passed"] and not p["new_passed"] for p in pairs),
        "gained": sum(not p["old_passed"] and p["new_passed"] for p in pairs),
        "both_fail": sum(not (p["old_passed"] or p["new_passed"]) for p in pairs),
        "same_asr": sum(p["same_asr"] for p in pairs),
        "at_least_30pct": sum((p["reduction_pct"] or 0) >= 30 for p in pairs),
    }
    result = {"contrast": contrast, "outcomes": outcomes}
    for key, entries in split.items():
        stats = group([t for t, _ in entries])
        for field, moment in [("onset", "first_audible"), ("acceptance", "accepted")]:
            stats["moving_with_support_at_" + field] = sum(
                bool(m.get("windows", {}).get(moment, {}).get("moving_with_support"))
                for _, m in entries
            )
        stats.update(
            direct_pct=round(100 * stats["direct"] / len(entries), 5),
            success_pct=round(100 * stats["passed"] / len(entries), 5),
            edit_substeps=sum(m.get("edit_substeps", 0) for _, m in entries),
            supported_edit_substeps=sum(
                m.get("supported_edit_substeps", 0) for _, m in entries
            ),
            transfer_substeps=sum(t.get("transfer_substeps", 0) for t, _ in entries),
            bilateral_substeps=sum(t.get("bilateral_substeps", 0) for t, _ in entries),
            requested_observation=sum(
                bool(m["camera"].get("observe")) for _, m in entries
            ),
            refreshed_before_control=sum(
                any(
                    obs["refresh_before_first_control"]
                    for obs in m["camera"].get("observe", [])
                )
                for _, m in entries
            ),
        )
        for field in (
            "first_line_bytes",
            "first_delta_to_line_ms",
            "first_line_to_control_ms",
            "audible_to_turn_ms",
            "control_to_turn_ms",
            "audible_to_last_packet_ms",
        ):
            stats["medians"][field] = median(m.get(field) for _, m in entries)
        stats["medians"].update(
            median_tick_period_ms=median(
                t.get("median_tick_period_ms") for t, _ in entries
            ),
            image_age_at_submit_ms=median(
                t.get("v2", {}).get("camera_age_at_submit_ms") for t, _ in entries
            ),
            first_fresh_after_acceptance_ms=median(
                m["camera"].get("first_fresh_after_acceptance_ms") for _, m in entries
            ),
            prior_hold_ticks=median(
                t.get("transport", {}).get("prior_hold_ticks") for t, _ in entries
            ),
        )
        result[key] = stats
    return result


def validate_layouts(layouts, original):
    """Require four genuine new scenes and four exact original states."""
    require(
        len(layouts) == 8
        and [d["seed"] for d in layouts] == [s for s, _, _ in BLOCKS]
        and len({tuple(d["cube_pose"][:2]) for d in layouts}) == 8
        and all(len({d[k] for d in layouts}) == 8 for k in INITIAL),
        "Repeated initial state, camera or block pose",
    )
    for start in layouts:
        seed = start["seed"]
        if seed < 4:
            require(
                all(start[k] == original[seed][k] for k in INITIAL),
                "Reversed task used a different initial layout",
            )


def tables(trials, measurements, layouts, *, reference=REFERENCE, no_historical=False):
    primary = read(reference)
    require(
        primary["numeral_study"]
        == primary_tables(
            primary["episodes"],
            primary["numeral_study"]["measurements"],
            no_historical=no_historical,
        ),
        "Changed source comparison or reference measurements",
    )
    source = [
        (t, m)
        for t, m in zip(
            primary["episodes"], primary["numeral_study"]["measurements"], strict=True
        )
        if m["condition"] in ("S", "B")
    ]
    origin = {t["seed"]: t for t, m in source if m["condition"] == "S"}
    validate_layouts(layouts, origin)
    starts = {d["seed"]: d for d in layouts}
    clips = {(t["lang"], t["reverse"]): t["utterances"] for t in origin.values()}
    protocols = {m["condition"]: t["sensor_protocol_sha256"] for t, m in source}
    held = list(zip(trials, measurements, strict=True))
    require(
        len({t["episode"] for t, _ in source + held}) == len(source + held) == 24
        and len({t["source_sha256"] for t, _ in source + held}) == 1
        and len({t["recognizer_sha256"] for t, _ in source + held if t["lang"] == "en"})
        == 1
        and len({t["recognizer_sha256"] for t, _ in source + held if t["lang"] == "zh"})
        == 1,
        "Repeated recording, changed recognizer or changed source",
    )
    for (t, m), (name, spec) in zip(held, assignments(BLOCKS), strict=True):
        seed = t["seed"]
        require(
            m["episode"] == t["episode"]
            and m["condition"] == name
            and all(t[k] == value for k, value in spec.items())
            and t["sensor_protocol_sha256"] == protocols[name]
            and t.get("anchor_age") == (None if name == "S" else 12)
            and t["model"] == origin[0]["model"]
            and t["capture"] == "demand"
            and t["rgbd"] == "native"
            and all(t[k] == starts[seed][k] for k in INITIAL)
            and t["utterances"] == clips[t["lang"], t["reverse"]]
            and (seed >= 4 or t["reverse"] != origin[seed]["reverse"]),
            "Unplanned follow-up control, speech clip or image",
        )
    return {
        "scope": (
            "Four exploratory pairs, four new layouts and four mirrored tasks. "
            "The eight later pairs repeat the frozen S and B conditions unchanged. "
            "The combined twelve pairs use eight distinct scenes."
        ),
        "reference_sha256": hashfile(reference),
        "plan": plan(),
        "layouts": layouts,
        "cohorts": {
            "first_four": compare_pairs(source),
            "new_layouts": compare_pairs(
                [pair for pair in held if pair[0]["seed"] >= 4]
            ),
            "reversed": compare_pairs([pair for pair in held if pair[0]["seed"] < 4]),
            "later_eight": compare_pairs(held),
            "all_twelve": compare_pairs(source + held),
        },
        "measurements": measurements,
    }


def check_published(report, runtime, reference=REFERENCE):
    check_schedule(report, runtime, "holdout", plan())
    study = report["holdout_study"]
    previous = read(reference.with_name("robotwin-numerals-runtime.json"))
    check_primary(
        read(reference), previous, reference.with_name("robotwin-delivery.json")
    )
    files = previous["study_files"]["numerals"]
    require(
        runtime["declaration"]["primary_report_sha256"] == hashfile(reference)
        and runtime["declaration"]["primary_declaration_sha256"]
        == files["predeclared.json"]
        and runtime["declaration"]["source_tar_sha256"] == files["source.tar.gz"]
        and study
        == tables(
            report["episodes"],
            study["measurements"],
            study["layouts"],
            reference=reference,
        ),
        "Different reference or published holdout",
    )


if __name__ == "__main__":
    run(__doc__, "holdout_study", plan(), compare, reference=REFERENCE)
