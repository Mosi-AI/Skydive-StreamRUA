"""Compare frozen S and B controls on matched explicit box corrections."""

from __future__ import annotations

from pathlib import Path

from streamrua.bench.audit import read, require
from streamrua.bench.recorder import hashfile
from tools.v04_robotwin_holdout import (
    INITIAL,
    compare_pairs,
    edit_reply,
    layout,
)
from tools.v04_robotwin_holdout import check_published as check_full
from tools.v04_robotwin_holdout import plan as full_plan
from tools.v04_robotwin_numerals import (
    assignments,
    check_schedule,
    commands_for,
    measure_trials,
    run,
)
from tools.v04_robotwin_report import median

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/v04/robotwin-holdout.json"
# Adjacent pairs differ in language, direction and condition order. The even
# indices preserve all eight assignments from the full-speech follow-up.
BLOCKS = (
    (4, "SB", False),
    (11, "BS", True),
    (3, "BS", True),
    (12, "SB", False),
    (0, "SB", True),
    (15, "BS", False),
    (7, "BS", False),
    (8, "SB", True),
    (5, "SB", True),
    (10, "BS", False),
    (2, "BS", False),
    (13, "SB", True),
    (1, "SB", False),
    (14, "BS", True),
    (6, "BS", True),
    (9, "SB", False),
)


def design():
    for name, spec in assignments(BLOCKS):
        yield name, {**spec, "box": True}


def plan():
    return commands_for(design())


def clip(lang, reverse):
    direction = "left" if reverse else "right"
    return f"docs/v04/speech/{lang}/box-{direction}.wav"


def corrections():
    """File digests only. Transcript text must come from the recording."""
    return {
        name: hashfile(ROOT / name)
        for name in sorted({clip(s["lang"], s["reverse"]) for _, s in design()})
    }


def compare(root, trials, *, reference=REFERENCE):
    measurements = measure_trials(root, trials, list(design()))
    for t, m in zip(trials, measurements, strict=True):
        m["edit_reply"] = edit_reply(root / t["episode"])
    starts = []
    for a, b in zip(trials[::2], trials[1::2], strict=True):
        pose = layout(root / a["episode"], a)
        require(pose == layout(root / b["episode"], b), "Changed box layout in a pair")
        starts.append(pose)
    return tables(trials, measurements, starts, reference=reference)


def validate_layouts(starts, prior):
    require(
        [p["seed"] for p in starts] == [s for s, _, _ in BLOCKS]
        and len({tuple(p["cube_pose"][:2]) for p in starts}) == 16
        and all(len({p[field] for p in starts}) == 16 for field in INITIAL),
        "Repeated pose, sensor input or initial state",
    )
    require(
        starts[::2] == prior, "Changed initial pose or cameras on an existing layout"
    )


def verify_fixture(t, m, assignment, baseline, starts, audio):
    """Check only after collection. The live model cannot access these files."""
    name, spec = assignment
    seed = t["seed"]
    before = baseline[t["lang"], t["reverse"], name]
    require(
        m["condition"] == name
        and m["episode"] == t["episode"]
        and all(t[k] == v for k, v in spec.items())
        and all(t[k] == starts[seed][k] for k in INITIAL)
        and all(
            t.get(k) == before.get(k)
            for k in (
                "model",
                "source_sha256",
                "adapter_revision",
                "capture",
                "rgbd",
                "sensor_protocol_revision",
                "sensor_protocol_sha256",
                "anchor_age",
                "recognizer_sha256",
            )
        ),
        "Changed box assignment, controller, recognizer or source",
    )
    expected = [before["utterances"][0], audio[clip(t["lang"], t["reverse"])]]
    require(
        len(before["utterances"]) == 2
        and before["utterances"][1] != expected[1]
        and t["utterances"] == expected,
        "Missing or swapped box audio",
    )


def timed_cohort(members):
    result = compare_pairs(members)
    for name in ("S", "B"):
        rows = [(t, m) for t, m in members if m["condition"] == name]
        v = [t.get("v2", {}) for t, _ in rows]
        stats = result[name]
        stats["medians"]["first_physics_sample_ms"] = median(
            item.get("first_physics_sample_ms") for item in v
        )
        stats["partial_matches_final"] = sum(
            bool(m.get("partial_matches_final")) for _, m in rows
        )
        stats["direction_words_match"] = sum(
            bool(m["direction_words_match"]) for _, m in rows
        )
        stats["discarded_queued"] = sum(t["discarded"] for t, _ in rows)
    return result


def tables(trials, measurements, starts, *, reference=REFERENCE):
    previous = read(reference)
    full = previous["holdout_study"]
    require(full["plan"] == full_plan(), "Changed full-speech reference")
    validate_layouts(starts, full["layouts"])
    layouts = {p["seed"]: p for p in starts}
    old = list(zip(previous["episodes"], full["measurements"], strict=True))
    now = list(zip(trials, measurements, strict=True))
    require(
        len(old) == 16
        and len(now) == 32
        and len({t["episode"] for t, _ in old + now}) == 48
        and len({t["source_sha256"] for t, _ in old + now}) == 1,
        "Missing, repeated or different-source recording",
    )
    audio = corrections()
    baseline = {(t["lang"], t["reverse"], m["condition"]): t for t, m in old}
    for (trial, measured), assignment in zip(now, design(), strict=True):
        verify_fixture(trial, measured, assignment, baseline, layouts, audio)
    shared = [pair for pair in now if pair[0]["seed"] < 8]
    novel = [pair for pair in now if pair[0]["seed"] >= 8]
    for (before, m0), (after, m1) in zip(old, shared, strict=True):
        require(
            m0["condition"] == m1["condition"]
            and all(
                before[k] == after[k] for k in ("lang", "seed", "reverse", *INITIAL)
            ),
            "Reassigned an existing full-speech pair",
        )
    return {
        "scope": (
            "The primary comparison covers all 16 S/B pairs. Each pair uses the "
            "same complete explicit box correction. Seeds 0-7 repeat the earlier "
            "assignments and 8-15 are new. Earlier full-speech runs are a separate "
            "reference and do not enter this comparison."
        ),
        "reference_sha256": hashfile(reference),
        "plan": plan(),
        "correction_files": audio,
        "layouts": starts,
        "cohorts": {
            "all_sixteen": timed_cohort(now),
            "same_layouts": timed_cohort(shared),
            "new_layouts": timed_cohort(novel),
        },
        "measurements": measurements,
    }


def check_published(report, runtime, reference=REFERENCE):
    check_schedule(report, runtime, "boxholdout", plan())
    previous = read(reference.with_name("robotwin-holdout-runtime.json"))
    check_full(read(reference), previous, reference.with_name("robotwin-numerals.json"))
    files = previous["study_files"]["holdout"]
    declaration = runtime["declaration"]
    study = report["box_holdout_study"]
    require(
        declaration["holdout_report_sha256"] == hashfile(reference)
        and declaration["holdout_inventory_sha256"]
        == hashfile(reference.with_name("robotwin-holdout-inventory.json"))
        and declaration["holdout_declaration_sha256"] == files["predeclared.json"]
        and declaration["source_tar_sha256"] == files["source.tar.gz"]
        and declaration["correction_files"] == study["correction_files"]
        and study
        == tables(
            report["episodes"],
            study["measurements"],
            study["layouts"],
            reference=reference,
        ),
        "Different speech, timing, reference or assignments",
    )


if __name__ == "__main__":
    run(__doc__, "box_holdout_study", plan(), compare, reference=REFERENCE)
