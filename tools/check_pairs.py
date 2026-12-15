"""Recompute the published four-mode comparison. Python standard library only."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "cases.json").read_text())
DESIGN = next(c for c in PLAN["cases"] if c["id"] == "D10")
MODES = DESIGN["modes"]
N = DESIGN["trials_per_mode"]
FIRST = 13


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def ranks(numbers):
    """Nearest rank. An unobserved turn occupies a position at +infinity."""
    values = sorted(numbers)

    def at(p):
        if not values:
            return None
        v = values[math.ceil(p * len(values)) - 1]
        return "inf" if v == math.inf else v

    return dict(n=len(values), p50=at(0.5), p95=at(0.95), max=at(1))


def schedule():
    for trial in range(1, N + 1):
        offset = (trial - 1) % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            for case in ("D10", "D08"):
                yield f"{trial:02}-{case}-{mode}"


def gap_values(rows):
    return [(b[0] - a[0]) / 1e6 for a, b in zip(rows, rows[1:])]


def check_trace(trial, sample, view):
    """Check an episode from the relative control clocks, distances and arm calls."""
    name = trial["run"]
    rows = sample["controls"]
    commit = int(trial["commit_step"])
    last = int(trial["last_request_step"])
    start = int(trial["v2_step"])
    swap = trial["case"] == "D10"
    version = 2 if swap else 3

    def verify(ok, key):
        require(ok, f"{name} differs at {key}")

    def measured(key, value):
        verify(math.isclose(float(trial[key]), value, abs_tol=1e-9), key)

    verify(len(rows) == int(trial["steps"]) - FIRST + 1, "episode length")
    verify(sample["commands"][-1] == [version, last, 0], "final request")
    verify(sample["commands"][1][1] == start, "first revision")
    verify(FIRST <= start <= last < commit <= int(trial["steps"]), "step order")
    verify(
        [(h[0], h[1]) for h in sample["handovers"]] == [(FIRST, 1), (commit, version)],
        "owners",
    )
    _, _, seq, validated = sample["handovers"][-1]
    final = next(r for r in sample["returns"] if r[1] == seq)
    owner = {v: s for _, v, s, _ in sample["handovers"]}
    forward, end, ready = final[3:]
    begin = rows[commit - FIRST][0]
    verify(
        final[0] == version and 0 <= forward <= end <= ready <= validated <= begin,
        "action clock",
    )
    for value, key in zip(
        (forward, end, ready, validated, begin, begin - ready),
        (
            "forward_start_ms",
            "forward_end_ms",
            "returned_ms",
            "validated_ms",
            "handover_ms",
            "ready_to_commit_ms",
        ),
    ):
        measured(key, value / 1e6)
    if not swap:
        previous = next(r for r in sample["returns"] if r[0] == 2)
        for index, key in ((4, "v2_v3_overlap_ms"), (5, "v2_v3_inference_overlap_ms")):
            measured(
                key,
                max(0, min(previous[index], final[index]) - max(previous[3], forward))
                / 1e6,
            )

    calls = {(row[0], row[2]): row for row in sample["calls"]}
    verify(len(calls) == len(sample["calls"]), "duplicate motion call")
    grip = -1
    waypoint = None
    turning = None
    stalls = slow = 0
    tolerances = dict(
        approach=0.003,
        descend=0.005,
        lift=0.006,
        carry=0.006,
        lower=0.005,
        clear=0.005,
        retreat=0.003,
    )
    for k, r in enumerate(rows, FIRST):
        b, e, v, s, i, phase, pending, speed, remaining, juice, milk, target, held = r
        verify(
            b <= e and (k == FIRST or rows[k - FIRST - 1][1] <= b),
            f"control clock #{k}",
        )
        verify(v == (version if k >= commit else 1) and s == owner[v], f"owner #{k}")
        line = calls.get((s, i))
        verify(line and line[1] == v and line[4] <= line[5] <= b, f"call #{k}")
        parts = line[3].split()
        if len(parts) == 4 and parts[0] == "G":
            waypoint = [int(x) / 1000 for x in parts[1:]]
        elif parts in (["O"], ["C"]):
            grip = 1 if parts[0] == "C" else -1
        else:
            verify(False, f"illegal call #{k}")
        verify(target == waypoint and held == grip, f"modified motion #{k}")
        travel = phase in tolerances and (pending or remaining >= tolerances[phase])
        slow = slow + 1 if travel and speed < PLAN["evidence"]["stall_speed_m_s"] else 0
        stalls += slow == PLAN["evidence"]["stall_consecutive_intervals"]
        if k >= commit and swap and phase == "approach" and turning is None:
            before = rows[k - FIRST - 1]
            if before[10] - milk > 0.001 and before[9] < juice:
                turning = k

    verify(int(trial["stalls"]) == stalls, "stalls")
    verify(int(trial["version_errors"]) == 0, "version errors")
    verify(trial["turn_step"] == (str(turning) if turning else ""), "turn step")
    stop = turning or commit
    if turning:
        measured("turn_ms", rows[turning - FIRST][1] / 1e6)
    else:
        verify(not trial["turn_ms"], "missing turn")
    measured(
        "extra_old_m",
        rows[last - FIRST][9]
        - min(r[9] for r in rows[last - FIRST : stop - FIRST + 1]),
    )
    prior = rows[last - FIRST + 1 : commit - FIRST]
    measured("steps_in_forward", sum(r[0] >= forward and r[1] <= end for r in prior))
    before = [r for r in prior if r[1] / 1e6 <= float(trial["receipt_ms"])]
    origin = rows[last - FIRST]
    measured("old_progress_m", origin[9] - (before[-1] if before else origin)[9])
    window = gap_values(rows[start - FIRST : stop + 6 - FIRST])
    full = gap_values(rows)
    measured("window_gap_max_ms", max(window))
    measured("full_gap_max_ms", max(full))
    endpoint = rows[stop - FIRST][1] if turning else begin
    verify(
        view["controls"]
        == [
            [round(r[0] / 1e6, 4), i, r[2]]
            for i, r in enumerate(rows, FIRST)
            if 0 <= r[0] <= endpoint
        ],
        "website control marks",
    )
    for key, val in view.items():
        if key != "controls":
            verify(trial[key] == ("" if val is None else str(val)), f"website {key}")
    return window, full


def audit(data, *, strict=True):
    """Strict is the release path. Partial schedules are only for development."""
    d = json.loads((data / "results.json").read_text())
    require(
        d["policy"] == "arm"
        and len(d["hardware"]) == 4
        and all("4090" in c for c in d["hardware"]),
        "Incorrect reference platform",
    )
    blob = (data / "intervals.json.gz").read_bytes()
    require(
        hashlib.sha256(blob).hexdigest() == d["intervals_sha256"], "Interval digest"
    )
    samples = json.loads(gzip.decompress(blob))
    require(
        samples["format"] == "streamrua.clocks.v1" and samples["first_step"] == FIRST,
        "Unknown clock format",
    )
    with (data / "trials.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    names = [t["run"] for t in rows]
    order = list(schedule())
    complete = names == order
    require(
        complete or (not strict and names == order[: len(rows)]), "Unbalanced schedule"
    )
    require(
        len(names) == len(d["timelines"]) and set(names) == set(samples["runs"]),
        "Missing observations",
    )
    digest = json.loads((ROOT / "requirements/weights.json").read_text())[
        "model.safetensors"
    ]["sha256"]
    keys = (
        "torch",
        "transformers",
        "backend",
        "arm_backend",
        "fused_delta",
        "motion_prefix",
        "visual_prefix",
        "vision_batch",
        "vision_graph",
    )
    require(len({tuple(t[k] for k in keys) for t in rows}) == 1, "Mixed runtime")
    intervals = {}
    for row, view in zip(rows, d["timelines"]):
        name = row["run"]
        require(
            name == f"{int(row['trial']):02}-{row['case']}-{row['mode']}",
            "Bad trial identity",
        )
        require(
            row["policy"] == "arm" and row["weight_sha256"] == digest,
            "Mixed weights or policy",
        )
        require(
            (row["success"] == "True") == (not row["errors"]), f"{name} failure record"
        )
        group = [
            r for r in rows if r["case"] == row["case"] and r["trial"] == row["trial"]
        ]
        matched = (
            len(group) == 4
            and len(
                {(r["v2_step"], r["v2_state"], r["v2_rgb"], r["prefix"]) for r in group}
            )
            == 1
        )
        final = matched and len({(r["last_state"], r["last_rgb"]) for r in group}) == 1
        require(
            str(matched) == row["matched"] and str(final) == row["last_matched"],
            f"{name} pairing",
        )
        intervals[name] = check_trace(row, samples["runs"][name], view)

    for case in ("D10", "D08"):
        for mode in MODES:
            summary = d["measurements"][case][mode]
            subset = [r for r in rows if r["case"] == case and r["mode"] == mode]
            for key, value in summary.items():
                if key == "n":
                    expected = len(subset)
                elif key in (
                    "success",
                    "native",
                    "untriggered",
                    "paired",
                    "last_matched",
                ):
                    field = "matched" if key == "paired" else key
                    expected = sum(r[field] == "True" for r in subset)
                elif key in ("stalls", "version_errors"):
                    expected = sum(int(r[key]) for r in subset)
                elif key in ("control_gap_ms", "full_gap_ms"):
                    index = 0 if key == "control_gap_ms" else 1
                    expected = ranks(
                        v for r in subset for v in intervals[r["run"]][index]
                    )
                elif key == "turn_ms":
                    expected = (
                        ranks(float(r[key] or "inf") for r in subset)
                        if case == "D10"
                        else None
                    )
                else:
                    expected = ranks(float(r[key]) for r in subset if r[key])
                require(
                    value == expected, f"{case} {mode} {key}: {value} != {expected}"
                )

    target = DESIGN["expect"]
    s = d["measurements"]["D10"]["stream-4"]

    def meets(value, key):
        return isinstance(value, (float, int)) and value <= target[key]

    checks = dict(
        all_started=complete,
        paired=complete and all(t["matched"] == "True" for t in rows),
        success=s["success"] >= target["stream4_min_successes"],
        version=s["version_errors"] == 0,
        stalls=s["stalls"] == 0,
        all_observed=s["ready_to_commit_ms"]["n"] == N,
        turn=meets(s["turn_ms"]["p95"], "stream4_turn_p95_ms"),
        commit=meets(s["ready_to_commit_ms"]["p95"], "stream4_ready_to_commit_p95_ms"),
        gap_p95=meets(s["control_gap_ms"]["p95"], "stream4_control_gap_p95_ms"),
        gap_max=meets(s["control_gap_ms"]["max"], "stream4_control_gap_max_ms"),
    )
    require(checks == d["comparison_checks"], "Published thresholds differ")
    if strict:
        require(all(checks.values()), f"D10 thresholds missed: {checks}")
    return dict(
        episodes=len(rows),
        controls=sum(len(v["controls"]) for v in samples["runs"].values()),
        failures=[r["run"] for r in rows if r["errors"]],
        checks=checks,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=ROOT / "docs/data")
    print(json.dumps(audit(parser.parse_args().data), indent=2))
