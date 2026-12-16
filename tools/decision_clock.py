"""Align the edited view to the original control samples and worker replies.

No events are moved to an earlier sample. The only additional sample is a
repeat of step 427 at the instant the first v4 line arrived at the host.
A response can be read here before the main loop consumes it. Only the
recorded control command can change the colour of the arm lane.
"""

from __future__ import annotations

import json
from pathlib import Path
from streamrua.camera.audit import require, streams

PATH = Path(__file__).resolve().parents[1] / "docs/data/camera/pacing.json"

# (source step, reading hold in milliseconds, Chinese and English chapter titles)
# "line" is an event between steps, on the same source frame as step 427.
CUES = {
    406: (2400, "两路复核", "Two reviews"),
    407: (2600, "先放回去", "Put it back"),
    410: (3400, "再次改口", "One more edit"),
    413: (2850, "四路并行", "Four calls"),
    415: (3600, "那盒是橙汁", "Resolve the carton"),
    416: (2600, "旧复核丢弃", "Reject old reviews"),
    420: (2350, "新指令配图", "Read the image"),
    421: (3600, "选出物品与终点", "Pick item and target"),
    425: (3650, "先归还牛奶", "Plan the return"),
    427: (1900, "把计划写成动作", "Write the moves"),
    "line": (3650, "首行到达", "First line arrives"),
    428: (3950, "机械臂接手", "Control changes"),
    430: (2400, "丢弃旧动作", "Discard stale moves"),
    458: (2100, "复核新目标", "Check the new goal"),
    769: (1850, "橙汁入篮", "Juice delivered"),
}


def ordered(d):
    jobs, commits = streams(d, strict=True)
    require(d["code"] == "relay" and d["summary"]["passed"], "Wrong recording")
    require(
        [
            (jobs[s]["step"], jobs[s]["version"], jobs[s]["worker"])
            for s in (12, 13, 14, 15)
        ]
        == [(404, 2, 0), (405, 2, 1), (406, 3, 2), (409, 4, 3)],
        "Unexpected jobs",
    )
    require(
        [jobs[s]["vision"]["text"] for s in (12, 13, 14, 15)]
        == ["D A", "D A", "D D", "G A"],
        "Unexpected choices",
    )
    require(
        jobs[15]["resolve"]["text"] == "把橙汁放进篮子里。"
        and jobs[15]["plan"]["text"] == "BACK D, SEND G A"
        and jobs[15]["lines"][0]["line"] == "MOVE D 270",
        "Unexpected decision",
    )
    require(list(commits) == [13, 163, 428], "Wrong takeover")
    require(d["steps"][0]["step"] == 12 and d["steps"][-1]["step"] == 769, "Range")
    require(
        all(r["version"] == 2 for r in d["steps"] if 401 <= r["step"] < 428)
        and all(r["version"] == 4 for r in d["steps"] if r["step"] >= 428),
        "Arm version",
    )
    return jobs


def schedule(d, jobs=None):
    jobs = ordered(d) if jobs is None else jobs
    first = jobs[15]["lines"][0]["received_ns"]
    commit = next(
        e for e in d["events"] if e["event"] == "commit" and e["version"] == 4
    )
    t = 0
    for i, row in enumerate(d["steps"]):
        n = row["step"]
        if n < 401:
            continue
        now = row["begin_ns"]
        yield i, t, now, n
        t += CUES.get(n, (0,))[0]
        if n == 769:
            break
        delta = d["times"][i + 1] - d["times"][i]
        if n == 427:
            require(
                now < first < commit["ts"] <= d["steps"][i + 1]["begin_ns"],
                "Invalid first line time",
            )
            t += round((first - now) / 1e6) * 3
            yield i, t, first, "line"
            t += CUES["line"][0] + 50
        else:
            # Preserve every camera frame. Slow only the decision window and
            # compress the remaining transport (marked 4x in the film).
            t += (
                delta * 3 if 406 <= n < 430 else round(delta / 4) if n >= 461 else delta
            )
    yield i, t, now, "end"


def snapshot(q, now):
    """Keep each finished pair visible until the next pair is available."""
    ready = [
        c
        for c in ("resolve", "vision", "plan")
        if q.get(c) and q[c]["received_ns"] <= now
    ]
    lines = [line for line in q["lines"] if line["received_ns"] <= now]
    if lines:
        return "motion", len(lines)
    return (ready[-1], 0) if ready else ("resolve", 0)


def materialize(d):
    jobs = ordered(d)
    turns = [e for e in d["events"] if e["event"] == "request"]
    retired = {e["seq"]: e["ts"] for e in d["events"] if e["event"] == "discard"}
    tracks = [
        [q for q in jobs.values() if q["worker"] == worker and q["seq"] >= 5]
        for worker in range(4)
    ]
    peak_start = max(
        jobs[s][k]["compute_ns"]
        for s, k in [(12, "vision"), (13, "vision"), (14, "vision"), (15, "resolve")]
    )
    peak_end = min(
        jobs[s][k]["end_ns"]
        for s, k in [(12, "vision"), (13, "vision"), (14, "vision"), (15, "resolve")]
    )
    require(peak_start <= d["steps"][413 - 12]["begin_ns"] < peak_end, "Overlap")
    frames = []
    cues = []
    for idx, t, now, key in schedule(d, jobs):
        row = d["steps"][idx]
        n = row["step"]
        ver = sum(r["received_ns"] <= now for r in turns)
        arm = row["version"]
        pairs = []
        for i, track in enumerate(tracks):
            q = next((item for item in track[::-1] if item["ts"] <= now), None)
            if not q:
                pairs.append(None)
                continue
            seq = q["seq"]
            stage, lines = snapshot(q, now)
            active = next(
                (
                    k
                    for k in ("resolve", "vision", "plan", "motion")
                    if q.get(k) and q[k]["compute_ns"] <= now < q[k]["end_ns"]
                ),
                None,
            )
            # At the overlap and the explicit input stops, show the next
            # question first. Never expose its reply before host reception.
            if seq in (12, 13, 14) and n >= 413 and stage == "resolve":
                stage = "vision"
            elif seq == 15 and n >= 419 and stage == "resolve":
                stage = "vision"
            elif seq == 15 and n >= 427 and stage == "plan":
                stage = "motion"
            pairs.append(
                dict(
                    seq=seq,
                    stage=stage,
                    running=active,
                    lines=lines,
                    answered=bool(lines)
                    if stage == "motion"
                    else q[stage]["received_ns"] <= now,
                    discarded=retired.get(seq, float("inf")) <= now,
                )
            )
        goal = jobs[{2: 5, 3: 14, 4: 15}[ver]]
        stamps = (
            [turns[ver - 1]["received_ns"]]
            + [goal[k]["received_ns"] for k in ("resolve", "vision", "plan")]
            + [
                goal["lines"][0]["received_ns"],
                next(
                    (r["begin_ns"] for r in d["steps"] if r["version"] == ver), 10**15
                ),
            ]
        )
        require(stamps == sorted(stamps), "Call order")
        level = sum(stamp <= now for stamp in stamps)
        if key in CUES:
            ms, zh, en = CUES[key]
            cues.append(dict(at=t, until=t + ms, key=str(key), step=n, zh=zh, en=en))
        frames.append(
            dict(
                at=t,
                step=n,
                ns=now,
                version=ver,
                arm=arm,
                phase=level,
                elapsed=round((now - turns[-1]["received_ns"]) / 1e6, 3),
                lanes=pairs,
                move=row["control"]["line"],
            )
        )
    require(len(cues) == len(CUES), "Missing cue")
    return {
        "source": d["video"],
        "cards": d["config"]["replicas"],
        "cues": cues,
        "frames": frames,
    }


def verify(d, path=PATH):
    data = materialize(d)
    require(json.loads(path.read_text()) == data, "Stale decision timeline")
    return data
