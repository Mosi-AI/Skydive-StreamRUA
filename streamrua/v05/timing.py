"""All track spans use the actual host clock. No timing estimates or filled gaps."""

import math
from itertools import pairwise

from ..bench.recorder import hashfile
from .audit import demand, load


def union(spans):
    result = []
    for a, b in sorted(spans):
        if a >= b:
            continue
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def shared(a, b):
    return union((max(i, x), min(j, y)) for i, j in a for x, y in b if i < y and x < j)


def duration(spans):
    return sum(b - a for a, b in spans)


def arm_mm(state):
    return [*(1000 * v for v in state["eef"]), state["opening_mm"]]


def displacement(a, b):
    """Maximum of TCP travel and jaw travel in mm, across all arms."""
    demand(len(a) == len(b) and len(a) in (4, 8), "Incomplete arm readings")
    return max(
        max(math.dist(a[i : i + 3], b[i : i + 3]), abs(b[i + 3] - a[i + 3]))
        for i in range(0, len(a), 4)
    )


def tracks(folder, ev, states, *, vector=arm_mm):
    start = next(e["start_ns"] for e in ev if e["event"] == "speech")
    end = next(e["ns"] for e in ev if e["event"] == "settled")

    def ts(ns):
        return (ns - start) / 1e9

    audio, models, motion, actions = [], [], [], []
    began = {}
    for e in ev:
        if e["event"] == "speech":
            v = e["version"]
            p = folder / "audio" / f"{v}.wav"
            doc = load(p.with_suffix(".json"))
            t = ts(e["start_ns"])
            audio.append(
                {
                    "v": v,
                    "start": t,
                    "end": t + doc["samples"] / 16000,
                    "onset": ts(doc["onset_ns"]),
                    "final": ts(doc["final_ns"]),
                    "text": doc["text"],
                    "sha256": hashfile(p),
                }
            )
        if e["event"] == "worker":
            key = e["seq"]
            if e["kind"] == "begin":
                began[key] = ts(e["received"])
            elif e["kind"] in ("finish", "fault") and key in began:
                a, b = began.pop(key), ts(e["received"])
                if b > 0:
                    models.append([max(a, 0), b])
        if e["event"] == "start":
            actions.append(
                {
                    "v": e["version"],
                    "seq": e["seq"],
                    "index": e["index"],
                    "raw": e["line"],
                    "absolute": e["absolute"],
                    "start": ts(e["ns"]),
                    "end": None,
                }
            )
    demand(not began, "Unclosed inference interval")
    active = {(a["seq"], a["index"]): a for a in actions}
    for old, r in pairwise(states):
        a, b = old["state"], r["state"]
        if not r["hold"]:
            active[r["seq"], r["index"]]["end"] = ts(r["end"])
        # A single sensor displacement interval. Use sample wall time even
        # when a host tick overruns the nominal 50 ms period.
        lo, hi = max(0.0, ts(old["end"])), ts(r["end"])
        mm = displacement(vector(a), vector(b))
        if hi > lo and mm >= 3 * (hi - lo):
            motion.append([lo, hi])
    motion = union(motion)
    voice = [[e["start"], e["end"]] for e in audio]
    model = union(models)
    overlap = shared(model, motion)
    # Keep initial finger settling on the real track. It is outside the
    # manipulation interval and must not create a spurious mid-task stop.
    active_motion = shared(motion, [[actions[0]["start"], ts(end)]]) if actions else []
    window = [[active_motion[0][0], active_motion[-1][1]]] if active_motion else []
    gaps = [[a[1], b[0]] for a, b in pairwise(active_motion) if b[0] - a[1] >= 0.5]
    return {
        "origin_ns": start,
        "length": ts(end),
        "audio": audio,
        "voice": voice,
        "model": model,
        "motion": motion,
        "actions": actions,
        "pauses_s": gaps,
        "metrics": {
            "motion_s": duration(motion),
            "model_s": duration(model),
            "overlap_s": duration(overlap),
            "motion_during_speech_s": duration(shared(motion, voice)),
            "all_three_s": duration(shared(overlap, voice)),
            "motion_fraction": duration(active_motion) / duration(window)
            if window
            else None,
            "model_fraction_in_motion": duration(overlap) / duration(model)
            if model
            else None,
        },
    }
