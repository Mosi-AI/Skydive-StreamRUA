"""Read one raw LIBERO registration without loading any simulator or model.

python -m tools.v05.libero.continuity /path/to/attempt
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

LOW_MM_S = 20


def _ms(ns):
    return round(ns / 1e6, 6)


def _rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


@dataclass(frozen=True)
class Sample:
    step: int
    version: int
    key: tuple | None
    line: str | None
    done: bool
    begin: int
    end: int
    sim_ms: float
    travel_mm: float

    @property
    def speed(self):
        return self.travel_mm * 1000 / self.sim_ms


def _samples(rows):
    # Compact the 500 Hz joint/contact stream. TCP measurements are available
    # at the lower control rate, never interpolate fictitious substep poses.
    result = []
    last = None
    for step, row in enumerate(rows):
        state = row["state"]
        if row["step"] != step:
            raise ValueError("Nonconsecutive state records")
        if step:
            native = state["substeps"]
            begin, end = native[0]["host_ns"], native[-1]["host_ns"]
            dt = (state["sim_time"] - last["sim_time"]) * 1000
            if not (
                row["begin"] <= begin <= end <= row["end"]
                and (not result or result[-1].end < begin)
                and dt > 0
            ):
                raise ValueError("Invalid physics clock")
            key = None if row["hold"] else (row["seq"], row["index"])
            if key and row["owner"] != row["version"]:
                raise ValueError("Obsolete control authority")
            result.append(
                Sample(
                    step,
                    row["owner"],
                    key,
                    row["line"],
                    row["done"],
                    begin,
                    end,
                    dt,
                    1000 * math.dist(last["eef"], state["eef"]),
                )
            )
        last = state
    return result


def _windows(path, events, finals):
    marks = defaultdict(dict)
    calls = {}
    for e in events:
        if e["event"] == "worker" and e["kind"] in ("begin", "finish", "fault"):
            marks[e["seq"]][e["kind"]] = e["received"]
    for e in events:
        if e["event"] != "dispatch":
            continue
        seq = e["seq"]
        doc = json.loads((path / "queries" / f"{seq:04d}" / "input.json").read_bytes())
        v, kind, sent = doc["version"], doc["kind"], doc["created_ns"]
        if doc["seq"] != seq or e["version"] != v or seq in calls:
            raise ValueError("Inconsistent query identity")
        if kind == "action" and sent < finals[v]["final_ns"]:
            raise ValueError("Action request predates confirmed speech")
        stamps = marks[seq]
        start = stamps.get("begin")
        end = stamps.get("finish", stamps.get("fault"))
        if start is not None and (start < sent or (end is not None and end < start)):
            raise ValueError("Inconsistent inference clocks")
        calls[seq] = {
            "seq": seq,
            "version": v,
            "kind": kind,
            "created_ns": sent,
            "begin_ns": start,
            "end_ns": end,
        }
    return calls


def _overlap(lo, hi, calls, *, start="begin_ns"):
    """Union intersection, so concurrent lanes cannot double-count elapsed time."""
    total = 0
    spans = sorted(
        (q[start], q["end_ns"])
        for q in calls
        if q[start] is not None and q["end_ns"] is not None
    )
    for a, b in spans:
        if a >= hi:
            break
        total += max(0, min(b, hi) - max(a, lo))
        lo = max(lo, b)
    return total


def _split(samples, calls, finals):
    groups = []
    for s in samples:
        if s.key is None:
            continue
        q = calls[s.key[0]]
        if (
            q["kind"] != "action"
            or q["version"] != s.version
            or q["created_ns"] > s.begin
            or s.begin < finals[s.version]["final_ns"]
        ):
            raise ValueError("Unconfirmed or non-action model output executed")
        if groups and groups[-1][-1].key == s.key:
            prior = groups[-1][-1]
            if prior.step + 1 != s.step or prior.done or prior.line != s.line:
                raise ValueError("Noncontiguous command")
            groups[-1].append(s)
        else:
            if any(g[0].key == s.key for g in groups):
                raise ValueError("Repeated command")
            groups.append([s])
    return groups


def _stats(values):
    x = sorted(values)
    if not x:
        return {"n": 0}
    return {
        "n": len(x),
        "min": round(x[0], 6),
        "median": round(statistics.median(x), 6),
        "p95": round(x[math.ceil(0.95 * len(x)) - 1], 6),
        "max": round(x[-1], 6),
    }


def _low(samples):
    spans = []
    for s in samples:
        if s.speed >= LOW_MM_S:
            continue
        if not spans or spans[-1][-1].step + 1 != s.step:
            spans.append([])
        spans[-1].append(s)
    return [
        {
            "first_step": g[0].step,
            "last_step": g[-1].step,
            "sim_ms": round(sum(s.sim_ms for s in g), 6),
            "host_ms": _ms(g[-1].end - g[0].begin),
        }
        for g in spans
    ]


def _gap(samples, left, right):
    # step is one-based. Exclude both driven endpoints from the held slice.
    held = samples[left.step : right.step - 1]
    if any(s.key for s in held):
        raise ValueError("Unexpected intervening command")
    return {
        "last_step": left.step,
        "next_step": right.step,
        "held_ticks": len(held),
        "held_sim_ms": round(sum(s.sim_ms for s in held), 6),
        "held_idle_ms": _ms(right.begin - held[0].begin) if held else 0,
        "boundary_host_ms": _ms(right.begin - left.end),
        "pre_hold_host_ms": _ms(held[0].begin - left.end) if held else 0,
    }


def _boundary(samples, before, after, calls):
    a, b = before[-1], after[0]
    q = calls[b.key[0]]
    other = a.key[0] != b.key[0]

    def low_ms(points):
        low = itertools.takewhile(lambda s: s.speed < LOW_MM_S, points)
        return round(sum(s.sim_ms for s in low), 6)

    return {
        **_gap(samples, a, b),
        "from": a.key,
        "to": b.key,
        "different_seq": other,
        "exit_tcp_mm_s": round(a.speed, 6),
        "entry_tcp_mm_s": round(b.speed, 6),
        "exit_low": a.speed < LOW_MM_S,
        "entry_low": b.speed < LOW_MM_S,
        "exit_low_sim_ms": low_ms(reversed(before)),
        "entry_low_sim_ms": low_ms(after),
        "next_request_minus_last_sample_ms": _ms(q["created_ns"] - a.end),
        "next_inference_on_prior_move_ms": _ms(_overlap(before[0].begin, a.end, [q])),
        "next_request_on_prior_move_ms": _ms(
            _overlap(before[0].begin, a.end, [q], start="created_ns")
        ),
        "next_inference_in_gap_ms": _ms(_overlap(a.end, b.begin, [q])),
    }


def _turn(samples, version, final, groups, calls):
    requests = [q for q in calls.values() if q["version"] == version]
    action = [q for q in requests if q["kind"] == "action"]
    moves = [g for g in groups if g[0].version == version]
    if not moves:
        raise ValueError(f"No physical action for version {version}")
    driven = [s for g in moves for s in g]
    boundaries = [_boundary(samples, a, b, calls) for a, b in itertools.pairwise(moves)]
    gaps = [b for b in boundaries if b["held_ticks"]]
    # Differences across idle holds or a change of speech are never speed samples.
    consecutive = [
        (a, b) for a, b in itertools.pairwise(driven) if b.step == a.step + 1
    ]
    host = [b.end - a.end for a, b in consecutive]
    total_span = sum(g[-1].end - g[0].begin for g in moves)
    low = _low(driven)
    overlap = cross = solver = 0
    commands = []
    for g in moves:
        seq, index = g[0].key
        lo, hi = g[0].begin, g[-1].end
        other = [q for q in action if q["seq"] != seq]
        overlap += _overlap(lo, hi, action)
        cross += _overlap(lo, hi, other)
        solver += sum(_overlap(s.begin, s.end, action) for s in g)
        commands.append(
            {
                "seq": seq,
                "index": index,
                "line": g[0].line,
                "first_step": g[0].step,
                "last_step": g[-1].step,
                "completed": g[-1].done,
                "host_ms": _ms(hi - lo),
                "cross_seq_inference_ms": _ms(_overlap(lo, hi, other)),
            }
        )
    return {
        "version": version,
        "text": final["text"],
        "calls_by_kind": dict(Counter(q["kind"] for q in requests)),
        "action_calls": len(action),
        "calls_with_motion": len({g[0].key[0] for g in moves}),
        "parsed_action_lines": sum(q["parsed_lines"] for q in action),
        "started_actions": len(moves),
        "completed_actions": sum(g[-1].done for g in moves),
        "first_step": driven[0].step,
        "last_step": driven[-1].step,
        "final_to_first_solver_ms": _ms(driven[0].begin - final["final_ns"]),
        "driven_ticks": len(driven),
        "driven_sim_ms": round(sum(s.sim_ms for s in driven), 6),
        "driven_command_span_ms": _ms(total_span),
        "gap_count": len(gaps),
        "held_ticks": sum(b["held_ticks"] for b in gaps),
        "held_idle_ms": round(sum(b["held_idle_ms"] for b in gaps), 6),
        "held_sim_ms": round(sum(b["held_sim_ms"] for b in gaps), 6),
        "longest_held_ms": max((b["held_idle_ms"] for b in gaps), default=0),
        "full_gap_host_ms": round(sum(b["boundary_host_ms"] for b in gaps), 6),
        "longest_full_gap_ms": max((b["boundary_host_ms"] for b in gaps), default=0),
        "driven_host_interval_ms": _stats(dt / 1e6 for dt in host),
        "driven_sim_interval_ms": _stats(s.sim_ms for s in driven),
        "tcp_sim_mm_s": _stats([s.speed for s in driven]),
        "tcp_host_mm_s": _stats(
            [b.travel_mm * 1e9 / (b.end - a.end) for a, b in consecutive]
        ),
        "low_speed_segments": low,
        "low_speed_sim_ms": round(sum(w["sim_ms"] for w in low), 6),
        "longest_low_speed_sim_ms": max((w["sim_ms"] for w in low), default=0),
        "action_inference_overlap_ms": _ms(overlap),
        "different_seq_inference_overlap_ms": _ms(cross),
        "action_inference_overlap_fraction": overlap / total_span
        if total_span
        else None,
        "different_seq_inference_overlap_fraction": cross / total_span
        if total_span
        else None,
        "solver_only_inference_overlap_ms": _ms(solver),
        "commands": commands,
        "boundaries": boundaries,
    }


def report(path: Path):
    meta = json.loads((path / "meta.json").read_bytes())
    if meta["scene"] != "libero":
        raise ValueError("Expected one LIBERO recording")
    events = list(_rows(path / "events.jsonl"))
    finals = {e["version"]: e for e in events if e["event"] == "final"}
    samples = _samples(_rows(path / "states.jsonl"))
    calls = _windows(path, events, finals)
    groups = _split(samples, calls, finals)
    if not groups:
        raise ValueError("No driven LIBERO samples")
    lines = Counter(e["seq"] for e in events if e["event"] == "line")
    for q in calls.values():
        q["parsed_lines"] = lines[q["seq"]]
        if q["kind"] != "action":
            continue
        # A later request may be in flight during several earlier lines or
        # produce only an END. Include either case without assuming serial turns.
        prior = [
            g for g in groups if g[0].version == q["version"] and g[0].key[0] < q["seq"]
        ]
        q["inference_on_earlier_sequences_ms"] = _ms(
            sum(_overlap(g[0].begin, g[-1].end, [q]) for g in prior)
        )
        q["request_on_earlier_sequences_ms"] = _ms(
            sum(_overlap(g[0].begin, g[-1].end, [q], start="created_ns") for g in prior)
        )
    turns = [_turn(samples, v, f, groups, calls) for v, f in finals.items()]
    switches = []
    for a, b in itertools.pairwise(groups):
        if a[-1].version != b[0].version:
            f = finals[b[0].version]
            switches.append(
                dict(
                    **_gap(samples, a[-1], b[0]),
                    previous=a[-1].version,
                    version=b[0].version,
                    onset_to_final_ms=_ms(f["final_ns"] - f["onset_ns"]),
                    onset_to_first_solver_ms=_ms(b[0].begin - f["onset_ns"]),
                )
            )
    last = groups[-1][-1]
    tail = samples[last.step :]
    stop = next(
        (
            e["ns"]
            for e in reversed(events)
            if e["event"] == "stop"
            and e["version"] == last.version
            and e["reason"] == "END"
        ),
        None,
    )
    return {
        "schema": "libero.continuity.1",
        "run": path.name,
        "definitions": {
            "bounds": "Within a final ASR version, first through last driven control only.",
            "held_idle_ms": "First held solver sample to first resumed solver sample.",
            "boundary_host_ms": "Last driven solver sample to next first, including sensing and cadence.",
            "low_mm_s": LOW_MM_S,
            "low": "TCP displacement / simulation dt. Holds excluded. Jaw-only motion can be slow.",
            "inference": "Union of measured action worker begin..finish/fault, intersected with each command's first..last solver sample. Solver-only uses each driven tick separately.",
            "host_interval": "Consecutive non-hold TCP measurements, last solver to last solver.",
            "request": "Creation to measured worker finish/fault, including any queue delay. Unmeasured intervals contribute zero.",
        },
        "calls": list(calls.values()),
        "turns": turns,
        "excluded_switches": switches,
        "excluded_tail": {
            "held_ticks": len(tail),
            "held_sim_ms": round(sum(s.sim_ms for s in tail), 6),
            "held_idle_ms": _ms(tail[-1].end - tail[0].begin) if tail else 0,
            "last_drive_to_record_end_ms": _ms(samples[-1].end - last.end),
            "last_drive_to_end_confirmation_ms": None
            if stop is None
            else _ms(max(0, stop - last.end)),
            "settled": any(e["event"] == "settled" for e in events),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.run), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
