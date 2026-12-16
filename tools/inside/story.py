"""Public timeline for the narrated handover film. All clocks are integer milliseconds."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.check_pairs import require

HERE = Path(__file__).parent
DATA, MEDIA = ROOT / "docs/data", ROOT / "docs/media"
NAME = "inside"
CHAPTERS = {
    "a": ("把橙汁换成牛奶", "From juice to milk", "D05"),
    "b": ("模型看见了什么", "What the model sees", "D05"),
    "c": ("新指令送到哪里", "Routing an edit", "D05"),
    "d": ("第一次推理，选择目标", "Choosing a goal", "D05"),
    "e": ("第二次推理，写出动作", "Writing motion commands", "D05"),
    "f": ("放慢看交接前的九步", "Nine more control steps", "D05"),
    "g": ("第 140 步，新动作接手", "Taking control at step 140", "D05"),
    "h": ("从指令到夹爪", "From text to contact", "D05"),
    "i": ("还在推理，又改口了", "A revision during inference", "D08"),
    "j": ("说到一半改口", "A spoken correction", "D07"),
    "k": ("转向速度和运动连续性", "Latency and continuity", "D10"),
}
POINTS = {
    "a": 220,
    "b": 310,
    "c": 320,
    "d": 350,
    "e": 320,
    "f": 260,
    "g": 330,
    "h": 310,
    "i": 300,
    "j": 300,
    "k": 300,
}
GAP = 320
INTRO = [220, 4260, 6510, 10300, 13870, 16450, 20530]
ORIGINAL = "还是橙汁不对改拿牛奶放进篮子"
SLOW = 40
RAMP = 30
STILLS = (
    ("c2", "lanes", 200),
    ("b5", "inputs", 2600),
    ("e2", "motion", 2200),
    ("e4c", "swap", 2000),
    ("j5", "voice", 2200),
    ("i3", "burst", 2200),
)
NARRATION = [
    s.split("|")
    for s in (HERE / "narration.txt").read_text(encoding="utf8").splitlines()
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def models():
    return load(DATA / "decisions.json")["episodes"]


def traces():
    return {
        name: json.loads(
            gzip.decompress((DATA / "traces" / (name + ".json.gz")).read_bytes())
        )
        for name in ("D05", "D08", "D07")
    }


def stamp(t):
    return (
        f"{t // 3600000:02d}:{t // 60000 % 60:02d}:{t // 1000 % 60:02d}.{t % 1000:03d}"
    )


def event(t, kind, **where):
    (row,) = [
        r
        for r in t["events"]
        if r["event"] == kind and all(r.get(k) == v for k, v in where.items())
    ]
    return row


def schedule(clips):
    cursor, scenes, cues = 0, [], []
    for name, (zh, en, case) in CHAPTERS.items():
        start = cursor
        cursor += POINTS[name]
        for key, cn, english in NARRATION:
            if not key.startswith(name):
                continue
            if key == "f4":
                cursor = max(cursor, start + 15550)
            if name == "a":
                cursor = INTRO[int(key[1]) - 1]
            n = int(clips[key]["samples"])
            duration = (n + 23) // 24
            require(800 < duration <= 10000, key + " length")
            cues.append(
                dict(key=key, start=cursor, end=cursor + duration, zh=cn, en=english)
            )
            cursor += duration + GAP
            if key == "j1":
                cues.append(
                    dict(
                        key="voice",
                        start=cursor,
                        end=cursor + 4142,
                        zh=ORIGINAL,
                        en="The juice… no, switch to milk. Put it in the basket.",
                    )
                )
                cursor += 4142 + 1170
        cursor += 210
        if name == "a":
            cursor = 23384
        if name == "f":
            cursor = max(cursor, start + 471 * SLOW + 1120)
        if name == "k":
            cursor += 1400
        scenes.append(dict(key=name, zh=zh, en=en, case=case, start=start, end=cursor))
    require(
        all(x["end"] + 70 < y["start"] for x, y in zip(cues, cues[1:])),
        "Overlapping narration",
    )
    return dict(chapters=scenes, cues=cues, duration_ms=cursor)


def cue_of(plan, key):
    return next(c for c in plan["cues"] if c["key"] == key)


def span_of(plan, key):
    return next(c for c in plan["chapters"] if c["key"] == key)


def voice_origin(plan, trace):
    return cue_of(plan, "voice")["start"] - round(
        event(trace, "voice_start")["at_ns"] / 1e6
    )


def timestamps(plan, t):
    """Keep every 1× physical frame. The remaining shots are editorial annotations."""
    stamps = {0, plan["duration_ms"] - 50}
    for chapter in plan["chapters"]:
        key = chapter["key"]
        a, b = chapter["start"], chapter["end"]
        stamps.add(a)
        if key == "a":
            stamps.update(round(s["begin_ns"] / 1e6) for s in t["D05"]["steps"][13:])
            continue
        if key == "j":
            zero = voice_origin(plan, t["D07"])
            stamps.update(range(cue_of(plan, "j4")["start"], b, 80))
            stamps.update(
                zero + round(s["begin_ns"] / 1e6)
                for s in t["D07"]["steps"][13:]
                if a <= zero + round(s["begin_ns"] / 1e6) < b
            )
            stamps.update(range(a, zero, 80))
            continue
        if key == "h":
            for n, first, last in [(2, 147, 218), (3, 277, 338), (4, 397, 477)]:
                base = cue_of(plan, "h" + str(n))["start"]
                rows = t["D05"]["steps"]
                stamps.update(
                    base + round((s["begin_ns"] - rows[first]["begin_ns"]) / 1e6)
                    for s in rows[first : last + 1]
                )
        if key == "c":
            stamps.update(range(a, cue_of(plan, "c3")["start"], 80))
            stamps.update(
                range(cue_of(plan, "c4b")["start"], cue_of(plan, "c5")["start"], 80)
            )
        if key == "f":
            stamps.update(range(a, b, 50))
        elif key == "i":
            stamps.update(range(a, b, 80))
        elif key == "g":
            stamps.update(range(cue_of(plan, "g4")["start"], b, 50))
        else:
            stamps.update(range(a, b, 480))
    for c in plan["cues"]:
        if c["key"][0] not in "ahijf" and c["key"] != "voice":
            stamps.update(range(c["start"], c["start"] + 720, 60))
            stamps.add(c["end"])
    return sorted(i for i in stamps if i < plan["duration_ms"])


def captions(plan, lang):
    seq = ["WEBVTT\n\n"]
    for i, c in enumerate(plan["cues"], 1):
        seq.append(f"{i}\n{stamp(c['start'])} --> {stamp(c['end'])}\n{c[lang]}\n\n")
    return "".join(seq).rstrip() + "\n"


def stills(plan, times):
    for cue, name, offset in STILLS:
        start = cue_of(plan, cue)["start"] + offset
        yield "inside-" + name + ".webp", cue, next(t for t in times if t >= start)


def audit(plan):
    """Reconstruct the film schedule, input bindings and worker timing without a GPU."""
    clips = plan["clips"]
    require(set(clips) == {r[0] for r in NARRATION}, "Narration inventory")
    require(
        all(
            (row["speed"], row["speaker"]) == (1.12, 3)
            and len(bytes.fromhex(row["sha256"])) == 32
            for row in clips.values()
        ),
        "Narrator identity",
    )
    for field, value in schedule(clips).items():
        require(plan[field] == value, "Edited narration " + field)
    require(plan["bindings"] == bindings(), "Film recording provenance")
    t, ep = traces(), models()
    require(plan["events"] == signals(t, ep), "Film control events")
    require(plan["lanes"] == {key: lanes(v) for key, v in t.items()}, "Film lanes")
    motion = verify_motion(ep)
    times = timestamps(plan, t)
    require(
        len(times) == plan["frames"]
        and plan["size"] == [1920, 1080]
        and plan["sha256"] == sha(MEDIA / "inside.mp4"),
        "Film source or clock",
    )
    expected = {
        name: dict(pts_ms=ms, key=cue, sha256=sha(MEDIA / name))
        for name, cue, ms in stills(plan, times)
    }
    require(plan["stills"] == expected, "Film stills")
    for lang in ("zh", "en"):
        require(
            (MEDIA / f"inside.{lang}.vtt").read_text(encoding="utf8")
            == captions(plan, lang),
            "Film captions " + lang,
        )
    return dict(
        chapters=len(plan["chapters"]),
        spoken_cues=len(plan["cues"]),
        duration_ms=plan["duration_ms"],
        frames=len(times),
        motion_tokens=len(motion["token_ns"]),
        stills=len(expected),
    )


def bindings():
    paths = [
        "data/decisions.json",
        "data/stock.json",
        "data/results.json",
        "data/inside-motion.json",
        "../assets/zh-correction-01.wav",
    ]
    for key in ("D05", "D08", "D07"):
        paths += ["data/traces/" + key + ".json.gz", "media/stage-" + key + ".mp4"]
    return {p: sha(ROOT / "docs" / p) for p in paths}


def signals(t, ep):
    """Look up the precise handover instead of estimating it from video motion."""
    d = t["D05"]
    r = d["steps"]
    e = event(d, "command", version=2)
    c = ep["D05"]["commands"][1]
    base = e["received_ns"]
    seq = c["seq"]

    def on(name):
        return event(d, name, seq=seq)

    reply = on("worker_return")

    def rel(n):
        return round((n - base) / 1e6, 3)

    h = on("handover")
    ms = dict(
        assigned=rel(on("assigned")["assigned_ns"]),
        snapshot=rel(reply["render_ns"]),
        forward=rel(reply["forward_start_ns"]),
        selected=rel(reply["forward_end_ns"]),
        first=rel(event(d, "arm_call", seq=seq, index=0)["decoded_ns"]),
        returned=rel(reply["returned_ns"]),
        receipt=rel(on("receipt")["received_ns"]),
        validated=rel(h["validation_ns"]),
        commit=rel(r[c["commit_step"]]["begin_ns"]),
    )
    require(
        list(ms.values()) == sorted(ms.values())
        and ms["commit"] == c["request_to_commit_ms"],
        "Invalid handover clock",
    )
    owner = [s["step"] for s in r[e["step"] + 1 :] if s["version"] == 1]
    require(
        owner == list(range(131, 140)) and all(r[i]["phase"] == "lift" for i in owner),
        "Continuation of the original approved lift",
    )
    require(
        h["join"]["start"] == [r[139][x] for x in ["eef", "velocity", "acceleration"]],
        "Actual state at handover",
    )
    workers = {
        key: [
            a["worker"]
            for a in t[key]["events"]
            if a["event"] == "assigned" and a.get("kind") == "command"
        ]
        for key in t
    }
    require(
        workers == {"D05": [2, 2], "D08": [2, 3, 2], "D07": [2, 2]},
        "Command assignment changed",
    )
    require(all(t[key]["run"] == ep[key]["run"] for key in t), "Mixed recordings")
    other = ep["D08"]["commands"]
    discard = other[1]["discard_ms"]
    require(
        other[1]["reason"] == "stale_version"
        and not other[1]["accepted"]
        and other[2]["receipt_ms"] < discard < other[2]["commit_ms"]
        and event(t["D08"], "injection_begin", seq=other[1]["seq"])["policy"]
        == "reorder"
        and all(r["version"] != 2 for r in t["D08"]["steps"][13:]),
        "Controlled stale reply",
    )
    require(event(t["D07"], "voice_final")["text"] == ORIGINAL, "Transcription")
    return dict(
        runs={key: t[key]["run"] for key in t},
        workers=workers,
        d05_ms=ms,
        prior_steps=owner,
        changed=e["step"],
        command=seq,
        voice=ORIGINAL,
    )


def verify_motion(d):
    ep = d["D05"]
    c = ep["commands"][1]
    data = load(DATA / "inside-motion.json")
    require(
        data["run"] == ep["run"] and data["seq"] == c["seq"], "Wrong token sequence"
    )
    p = c["program"]
    ref = next(
        r
        for r in load(DATA / "stock.json")["pairs"]
        if r["run"] == ep["run"] and r["seq"] == c["seq"]
    )
    ids = ref["saved_ids"]
    times = data["token_ns"]
    require(
        len(times) == len(ids) == p["tokens"]
        and len(times) == 124
        and 0 < times[0]
        and all(a < b for a, b in zip(times, times[1:]))
        and times[-1] <= p["generation_ns"],
        "Model token clock",
    )
    require(
        all(
            round(times[line["token_end"] - 1] / 1e6, 3) == line["decoded_ms"]
            for line in p["lines"]
        ),
        "Completed motion lines",
    )
    require(
        data["cache"]["hit"]
        and data["cache"]["reused_tokens"] == 512
        and data["cache"]["suffix_tokens"] + 512 == p["prompt_tokens"],
        "Actual cached prefix",
    )
    return data


def lanes(trace):
    """Express measured command and observer lifetimes on one relative time base."""
    e = trace["events"]
    rows = trace["steps"]
    start = event(trace, "command", version=2)["received_ns"]

    def rel(ns):
        return round((ns - start) / 1e6, 3)

    req = [
        dict(v=r["version"], text=r["text"], step=r["step"], t=rel(r["received_ns"]))
        for r in e
        if r["event"] == "command"
    ]
    switch = next(row for row in rows[13:] if row["version"] > 1)
    pivot = rel(switch["begin_ns"])
    switches = event(trace, "handover", version=switch["version"])
    jobs = []
    first, last = -440, round(pivot) + 385
    for a in e:
        if a["event"] != "assigned" or rel(a["assigned_ns"]) > last:
            continue
        seq = a["seq"]
        reply = next(
            (x for x in e if x["event"] == "worker_return" and x["seq"] == seq), None
        )
        if not reply:
            continue
        recv = event(trace, "receipt", seq=seq)
        end = rel(recv["received_ns"])
        if end < first:
            continue
        retired = next(
            (x for x in e if x["event"] == "discard" and x["seq"] == seq), None
        )
        jobs.append(
            dict(
                number=seq,
                worker=a["worker"],
                version=a["version"],
                role=a["kind"],
                frame=a["input_step"],
                at=rel(a["assigned_ns"]),
                available=rel(reply["render_ns"]),
                forward=rel(reply["forward_start_ns"]),
                selected=rel(reply["forward_end_ns"]),
                ready=rel(reply["returned_ns"]),
                receipt=end,
                discard=rel(retired["at_ns"]) if retired else None,
            )
        )
    frames = [
        dict(step=r["step"], at=rel(r["render_ns"]))
        for r in rows[13:]
        if first <= rel(r["render_ns"]) < last
    ]
    steps = [
        dict(
            step=r["step"],
            at=rel(r["begin_ns"]),
            request=r["requested"],
            owner=r["version"],
            phase=r["phase"],
            seq=r["arm"]["seq"],
            index=r["arm"]["index"],
        )
        for r in rows[13:]
        if first <= rel(r["begin_ns"]) < last
    ]
    require(
        [r["v"] for r in req] == list(range(1, len(req) + 1))
        and req[-1]["v"] == switch["version"]
        and all(
            r["owner"] == (1 if r["at"] < pivot else switch["version"]) for r in steps
        ),
        "Timeline control version",
    )
    for j in jobs:
        require(
            j["available"] == rel(rows[j["frame"]]["render_ns"])
            and j["available"]
            <= j["forward"]
            <= j["selected"]
            <= j["ready"]
            <= j["receipt"]
            and ((j["worker"] < 2) == (j["role"] == "observe")),
            "Timeline job",
        )
    (task,) = [r for r in jobs if r["number"] == switches["seq"]]
    require(
        task["receipt"] <= rel(switches["validation_ns"]) <= pivot, "Timeline handover"
    )
    return dict(
        first=first,
        last=last,
        pivot=pivot,
        check=rel(switches["validation_ns"]),
        step=switch["step"],
        task=task,
        jobs=jobs,
        frames=frames,
        control=steps,
        requests=req,
    )
