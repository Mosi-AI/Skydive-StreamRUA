"""Shared film and browser clock for the mixed-input demonstration.

Keep all real camera frames in order. Between samples, the cursor and input
state follow recorded host events. Both WAVs play at their original rate.
"""

from __future__ import annotations

import itertools
import json
from bisect import bisect_right
from pathlib import Path

from streamrua.camera.audit import require, streams
from tools.camera_parallel import intersection, spans

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("resolve", "vision", "plan", "motion")


def filename(real=False):
    return ROOT / (
        "docs/data/camera/stream-real.json" if real else "docs/data/camera/stream.json"
    )


def mapping(data, real):
    jobs, commits = streams(data, strict=True)
    v = {q["version"]: q for q in jobs.values() if q["task"] == "plan"}
    require(
        list(v) == [1, 2, 3, 4]
        and [e["version"] for e in commits.values()] == [1, 2, 4],
        "Recorded handover",
    )
    requests = [e for e in data["events"] if e["event"] == "request"]
    words = [q["received_ns"] for q in requests]
    starts = [r["ts"] for r in data["events"] if r["event"] == "voice_start"]
    require(
        len(starts) == 2
        and [r["source"] for r in requests] == ["cli", "asr", "asr", "script"],
        "Expected mixed input",
    )
    steps = data["steps"]
    sensors = {s["step"]: s["begin_ns"] for s in steps}
    line = v[4]["lines"][0]["received_ns"]
    one, two, four = list(commits)
    last = steps[-1]["step"]
    require(
        sensors[four - 1] < line < sensors[four], "First motion was not between frames"
    )
    peak = intersection(spans(data)[1])
    require(len(peak["workers"]) == 4, "No four-way overlap")
    mid = (peak["start"] + peak["end"]) // 2
    # Each interval containing audio has a 1:1 wall-time slope. A sub-ms
    # roundoff at its far endpoint does not stretch or resample the WAV.
    if real:
        anchors = [(0, words[0]), (data["times"][-1], sensors[last])]
    else:
        anchors = [
            (0, words[0]),
            (1850, sensors[one]),
            (5950, starts[0]),
            (5950 + round((words[1] - starts[0]) / 1e6), words[1]),
            (10100, sensors[two]),
            (16900, starts[1]),
            (16900 + round((words[2] - starts[1]) / 1e6), words[2]),
            (20900, words[3]),
            (24000, v[4]["resolve"]["received_ns"]),
            (26000, v[4]["vision"]["received_ns"]),
            (28000, v[4]["plan"]["received_ns"]),
            (29600, line),
            (31200, sensors[four]),
            (32700, sensors[four + 3]),
            (42600, sensors[last]),
        ]
    require(
        all(a[0] < b[0] and a[1] < b[1] for a, b in itertools.pairwise(anchors)),
        "Time-map ordering",
    )
    screen, wall = zip(*anchors)

    def project(ns):
        if real:
            return round((ns - words[0]) / 1e6)
        k = bisect_right(wall, ns) - 1
        if wall[k] == ns:
            return screen[k]
        return screen[k] + round(
            (ns - wall[k]) * (screen[k + 1] - screen[k]) / (wall[k + 1] - wall[k])
        )

    pts = dict(anchors)
    for ns in list(sensors.values())[1:]:
        at = project(ns)
        require(pts.get(at, ns) == ns, "Two camera samples at one PTS")
        pts[at] = ns
    # Preserve sub-frame observations such as the arrival of the first line.
    # Never change robot ownership until the next physical control sample.
    for ns in [
        *starts,
        *words,
        mid,
        line,
        *[v[4][kind]["received_ns"] for kind in STAGES[:3]],
    ]:
        t = project(ns)
        if t not in pts:
            pts[t] = ns
    duration = screen[-1] + 50 if real else 44000
    for a, b in zip(sorted(pts), sorted(pts)[1:]):
        count = max(1, round((b - a) / 40))
        for j in range(1, count):
            at = a + round((b - a) * j / count)
            pts[at] = pts[a] + (at - a) * (pts[b] - pts[a]) // (b - a)
    pts.update({t: wall[-1] for t in range(screen[-1] + 50, duration, 50)})
    events = [
        (q["worker"], q["seq"], k, q[k]["compute_ns"], q[k]["end_ns"])
        for q in jobs.values()
        for k in STAGES
        if q.get(k)
    ]
    sensor_times = list(sensors.values())
    frames = []
    for at, ns in sorted(pts.items()):
        row = steps[bisect_right(sensor_times, ns) - 1]
        lanes = [None] * 4
        for worker, seq, kind, a, b in events:
            if a <= ns < b:
                require(lanes[worker] is None, "Concurrent calls on a single replica")
                lanes[worker] = {"seq": seq, "running": kind}
        ver = bisect_right(words, ns)
        frames.append(
            {
                "at": at,
                "ns": ns,
                "step": row["step"],
                "arm": row["version"],
                "version": ver,
                "lanes": lanes,
                "focus": v[ver]["worker"],
            }
        )
    require({f["step"] for f in frames} == set(sensors), "Missing camera sample")
    require(
        all(
            b["at"] > a["at"] and b["ns"] >= a["ns"]
            for a, b in itertools.pairwise(frames)
        ),
        "Time reversed",
    )
    speech = [
        {"version": i + 2, "at": project(t), "text": requests[i + 1]["text"]}
        for i, t in enumerate(starts)
    ]
    cues = []

    def add(key, t, zh, en):
        f = next(f for f in frames if f["ns"] >= t)
        cues.append({"key": key, "at": f["at"], "step": f["step"], "zh": zh, "en": en})
        return f

    add("first", words[0], "先拿橙汁", "Pick up juice")
    add("milk", starts[0], "语音改拿牛奶", "Ask for milk")
    add("v2", words[1], "识别出「换成牛奶」", "Milk recognized")
    add("swap", sensors[two], "放回橙汁", "Return the juice")
    add("back", starts[1], "语音要求放回", "Ask to put it back")
    add("v3", words[2], "收到放回指令", "Return requested")
    add("v4", words[3], "打字改回第一盒", "Type ‘the first one’")
    p = add("peak", mid, "四路同时推理", "Four calls at once")
    require(all(p["lanes"]), "Four-way overlap missing from reel")
    add("resolve", v[4]["resolve"]["received_ns"], "第一盒是橙汁", "It means juice")
    add(
        "vision",
        v[4]["vision"]["received_ns"],
        "找到橙汁和篮子",
        "Choose juice and basket",
    )
    add("plan", v[4]["plan"]["received_ns"], "先还牛奶再拿橙汁", "Plan both moves")
    pending = add("line", line, "第一行动作到达", "First move arrives")
    took = add("commit", sensors[four], "新动作接手", "New plan takes over")
    require(pending["arm"] == 2 and took["arm"] == 4, "Arm changed early")
    released = [
        s for s in steps if s["version"] == 4 and s["control"]["line"] == "OPEN"
    ]
    add("return", released[0]["begin_ns"], "牛奶放回原处", "Milk returned")
    add("end", released[-1]["begin_ns"], "橙汁进篮", "Juice delivered")
    require(
        all(a["at"] < b["at"] for a, b in itertools.pairwise(cues)), "Non-distinct cue"
    )
    return {"duration": duration, "frames": frames, "cues": cues, "speech": speech}


def verify(data, real=False):
    timeline = mapping(data, real)
    require(timeline == json.loads(filename(real).read_bytes()), "Stale homepage clock")
    return timeline


if __name__ == "__main__":
    from streamrua.camera.audit import load_public

    for real in (False, True):
        timeline = mapping(load_public("mixed"), real)
        filename(real).write_text(
            json.dumps(timeline, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
