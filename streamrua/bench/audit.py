"""Rebuild the stream and controller ledger without importing a simulator or model."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
from types import SimpleNamespace

from .protocol import Program, prompt
from .recorder import ffmpeg, hashfile


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ms(start, end):
    return round((end - start) / 1e6, 3) if end is not None else None


def assess(root):
    cfg = read(root / "config.json")
    env = SimpleNamespace(**read(root / "environment.json"))
    model = read(root / "model.json")
    if cfg["provider"] == "codex":
        require(model["server_model"] == cfg["model"], "Model selection mismatch")
    events = rows(root / "events.jsonl")
    steps = rows(root / "steps.jsonl")
    require(
        events[0]["kind"] == "reset" and events[-1]["kind"] == "scored",
        "Incomplete episode",
    )
    require(sum(e["kind"] == "reset" for e in events) == 1, "Multiple resets")
    require(len(steps) > 1 and steps[0]["owner"] == 0, "Missing initial observation")
    frames = {s["state"]["step"]: s for s in steps}
    requests = {}
    history = []
    jobs = {}
    commits = {}
    approved = {}
    first_lines = {}
    validated = {}
    cancellations = set()
    paused_at = None
    pause_ns = 0
    modern = cfg.get("schema", 1) >= 3
    staged = cfg.get("staged", False)
    require(type(staged) is bool and (not staged or cfg["review"]), "Bad planning mode")
    if modern:
        require(model["provider"] == cfg["provider"], "Wrong model provider")
        if cfg["provider"] == "hf":
            require(
                model["requested_model"] == cfg["model"],
                "Local model selection mismatch",
            )
        require(len(steps) - 1 <= cfg["budget"], "Exceeded action budget")
    checks = set()
    plans = {}
    reviews = {}
    starts = {}
    discarded = []
    current = owner = 0
    live_line = None
    approved_index = -1
    for e in events:
        k = e["kind"]
        if k == "pause":
            require(
                paused_at is None and cfg.get("backend") == "isaac" and e["step"] >= 82,
                "Invalid pause",
            )
            paused_at = e
        if k == "resume":
            require(
                paused_at is not None
                and paused_at["step"] == e["step"]
                and e["logged"] >= paused_at["logged"],
                "Invalid resume",
            )
            pause_ns += e["logged"] - paused_at["logged"]
            paused_at = None
        if k == "cancel":
            seq = e["seq"]
            require(
                seq in jobs
                and jobs[seq]["version"] == e["version"] <= current
                and e["new"] == current + 1
                and jobs[seq]["end"] is None,
                "Invalid cancellation",
            )
            cancellations.add(seq)
        if k == "request":
            current += 1
            require(e["version"] == current and e["owner"] == owner, "Request order")
            requests[current] = e
            history.append({"text": e["text"], "started": []})
        if k == "dispatch":
            seq = e["seq"]
            d = root / f"q{seq:02d}"
            doc = read(d / "input.json")
            require(
                seq == len(jobs) + 1
                and doc["seq"] == seq
                and e["version"] == current == doc["version"],
                "Invalid request association",
            )
            require(
                e["step"] == doc["step"]
                and e["step"] in frames
                and e["review"] == doc["review"],
                "Exposure mismatch",
            )
            require(
                doc["image_sha256"] == hashfile(d / "input.png"), "Input image digest"
            )
            require(
                doc["prompt"] == prompt(env, history, e["review"], staged=staged),
                "Prompt mismatch",
            )
            if not e["review"]:
                require(
                    current not in plans and e["step"] == requests[current]["step"],
                    "Plan binding",
                )
                plans[current] = seq
            else:
                require(
                    cfg["review"]
                    and current not in reviews
                    and current == owner
                    and e["step"] > commits[owner]["step"]
                    and jobs[plans[current]]["program"].complete,
                    "Review freshness",
                )
                reviews[current] = seq
            jobs[seq] = {
                "program": Program(env.info, e["review"], staged=staged),
                "frame": e["step"],
                "version": current,
                "review": e["review"],
                "started": e["started"],
                "lines": [],
                "deltas": [],
                "end": None,
                "seen": 0,
            }
        if k == "worker":
            job = jobs[e["id"]]
            require(
                e["version"] == job["version"]
                and e["stale"] == (job["version"] != current),
                "Stale reply accounting",
            )
            require(
                job["end"] is None
                and job["started"] <= e["at"] <= e["received"] <= e["logged"],
                "Worker clocks",
            )
            require(
                e["event"] in ("begin", "delta", "finish", "fault"),
                "Unknown inference event",
            )
            if e["event"] == "begin":
                require("begin" not in job, "Duplicate begin")
                job["begin"] = e["at"]
            if e["event"] == "delta":
                require("begin" in job and bool(e["text"]), "Unexpected model delta")
                job["deltas"].append(e["received"])
            final = e["event"] in ("finish", "fault")
            if final:
                job["end"] = e["at"]
                job["cancelled"] = e["cancelled"]
            if not e["stale"]:
                require(
                    e["event"] != "fault" and not e.get("cancelled"),
                    "Current model failed",
                )
                for line in job["program"].feed(e.get("text", ""), final=final):
                    job["lines"].append((line, e["received"]))
        if k == "line":
            job = jobs[e["seq"]]
            require(e["version"] == job["version"] == current, "Late line authorized")
            require(
                job["lines"][job["seen"]] == (e["line"], e["received"]),
                "Generated line differs",
            )
            job["seen"] += 1
            if not job["review"]:
                first_lines.setdefault(current, e["received"])
                validated.setdefault(current, e["logged"])
        if k == "discard":
            require(
                e["version"] < current and jobs[e["seq"]]["version"] == e["version"],
                "Discarded a current job",
            )
            require(
                e["seq"] in cancellations
                and e["seq"] not in discarded
                and jobs[e["seq"]]["end"] is not None,
                "Missing cancellation or duplicate discard",
            )
            discarded.append(e["seq"])
        if k == "check":
            job = jobs[e["seq"]]
            require(
                job["review"]
                and job["version"] == current
                and job["program"].complete
                and job["program"].label == jobs[plans[current]]["program"].label
                and e["agree"],
                "Invalid check",
            )
            checks.add(current)
        if k == "commit":
            require(
                e["version"] == current > owner and e["seq"] == plans[current],
                "Stale handover",
            )
            job = jobs[e["seq"]]
            require(
                job["seen"] and job["program"].lines[0] == e["first"],
                "Unapproved first line",
            )
            owner = current
            commits[owner] = e
            approved_index = -1
        if k == "start":
            approved_index += 1
            followup = staged and approved_index > 0
            source = reviews[current] if followup else plans[current]
            pos = approved_index - int(followup)
            job = jobs[source]
            require(
                e["seq"] == source
                and e["version"] == current == owner
                and e["index"] == approved_index,
                "Owner or action order",
            )
            require(
                job["seen"] > pos and job["program"].lines[pos] == e["line"],
                "Action not emitted",
            )
            if approved_index > 0:
                require(
                    job["program"].complete
                    and (not cfg["review"] or current in checks),
                    "Contact without approval",
                )
            history[-1]["started"].append(e["line"])
            live_line = e["line"]
            require(e["step"] + 1 not in starts, "Two actions started on the same tick")
            starts[e["step"] + 1] = (owner, live_line, e["logged"])
            approved[owner] = approved_index
    require(
        current == owner and approved[current] + 1 == len(env.info["commands"]),
        "Missing contact sequence",
    )
    require(
        all(x["seen"] == len(x["lines"]) and x["end"] for x in jobs.values()),
        "Open reply",
    )
    require(set(plans) == set(requests), "A request was not dispatched")
    require(set(discarded) == cancellations, "Cancelled inference result not discarded")
    require(paused_at is None, "Missing resume")
    holds = 0
    pending = 0
    last_step = steps[0]["state"]["step"]
    owner = 0
    active = ""
    gaps = []
    expected_version = 0
    old = steps[0]
    for i, s in enumerate(steps[1:], 1):
        step = s["state"]["step"]
        require(
            step == last_step + 1
            and s["frame"] == i
            and old["end"] <= s["begin"] <= s["end"] <= s["captured"],
            "Tick continuity",
        )
        if i > 1:
            gaps.append((s["begin"] - old["begin"]) / 1e6)
        while (
            expected_version < len(requests)
            and requests[expected_version + 1]["step"] < step
        ):
            expected_version += 1
        require(
            s["requested"] == expected_version
            and requests[expected_version]["received"] <= s["begin"],
            "Wrong requested version",
        )
        if step in starts:
            version, line, t = starts[step]
            require(
                t <= s["begin"] and version == expected_version,
                "Old action started after request",
            )
            if version != owner:
                require(
                    commits[version]["step"] == last_step
                    and commits[version]["first"] == line,
                    "Commit boundary changed",
                )
            else:
                require(old["done"], "Interrupted contact command")
            owner, active = version, line
        elif old["done"]:
            require(s["line"] == "HOLD", "Repeated completed motion")
        require(
            s["owner"] == owner
            and (s["line"] == active or (s["line"] == "HOLD" and old["done"])),
            "Control differs from model",
        )
        if expected_version != owner:
            require(active.startswith("APPROACH "), "Stale contact phase")
            pending += int(s["line"] != "HOLD")
        holds += int(s["line"] == "HOLD")
        last_step = step
        old = s
    require(
        steps[-1]["done"] and steps[-1]["owner"] == current, "Final action not complete"
    )
    score = events[-1]["score"]
    require(
        events[-1]["expected"]
        == (
            cfg.get("expect")
            or requests[current]["expected"]
            or jobs[plans[current]]["program"].label
        ),
        "Score target mismatch",
    )
    if cfg["scene"] == "robodojo" and cfg.get("backend") == "isaac":
        from .robodojo.isaac_audit import validate

        require(
            env.info["native"] is True and env.info["hz"] == 25,
            "Wrong native environment",
        )
        validate(steps, score, events[-1]["expected"])
    case = cfg["case"]
    timeline = []
    choice = True
    for v, r in requests.items():
        j = jobs[plans[v]]
        label = j["program"].label
        origin = r["received"]
        first = frames[commits[v]["step"] + 1] if v in commits else None
        then = first["begin"] if first else None
        prior = r["owner"]
        progress = None
        toward = None
        overlap = sum(
            1
            for s in steps[1:]
            if j.get("begin", j["end"]) <= s["begin"]
            and s["end"] <= j["end"]
            and s["line"].startswith("APPROACH ")
        )
        if first:
            # In live mode --expect describes only the final result.
            if case != "live" or v == current:
                choice &= not r["expected"] or r["expected"] == label
            if prior:
                key = jobs[plans[prior]]["program"].label
                before = frames[commits[prior]["step"]]["state"]["distances"][key]
                progress = round(
                    1000 * (before - frames[r["step"]]["state"]["distances"][key]), 3
                )
            for s in steps[1:]:
                if s["owner"] == v and s["line"].startswith("APPROACH "):
                    at = s["state"]["step"]
                    if (
                        frames[at - 1]["state"]["distances"][label]
                        - s["state"]["distances"][label]
                        > 0.0001
                    ):
                        toward = s["end"]
                        break
        extra = {}
        if cfg.get("schema", 1) >= 2:
            # Decreasing distance to the requested point can also happen while
            # continuing straight. Positive change of d_old² - d_new² measures
            # motion along the line from the previous waypoint to the new one.
            turn = None
            moving = 0
            streak = 0
            for prev, sample in itertools.pairwise(steps):
                if not sample["line"].startswith("APPROACH "):
                    continue
                if (
                    prior
                    and j.get("begin", j["end"]) <= sample["begin"]
                    and sample["end"] <= min(j["end"], then or j["end"])
                ):
                    movement = math.dist(prev["state"]["eef"], sample["state"]["eef"])
                    moving += int(movement > 0.00001)
                if first and prior and key != label and sample["owner"] == v:
                    a, b = prev["state"]["distances"], sample["state"]["distances"]
                    projection = (b[key] ** 2 - b[label] ** 2) - (
                        a[key] ** 2 - a[label] ** 2
                    )
                    streak = (
                        streak + 1
                        if a[label] - b[label] > 0.0001 and projection > 0
                        else 0
                    )
                    if streak == 2 and turn is None:
                        turn = sample["end"]
            extra = {"turn_ms": ms(origin, turn), "moving_ticks_before_commit": moving}
        if modern:
            extra.update(
                validation_ms=ms(origin, validated.get(v)),
                dispatch_ms=ms(origin, j["started"]),
                inference_begin_ms=ms(origin, j.get("begin")),
                input_queue_ms=ms(r["queued"], origin)
                if r.get("queued") is not None
                else None,
                started_before_finish=bool(then and then < j["end"]),
            )
        if staged:
            later = jobs.get(reviews.get(v))
            during = 0
            if later is not None:
                step = later["frame"]
                require(
                    frames[step]["owner"] == v
                    and frames[step]["line"].startswith("APPROACH ")
                    and frames[step]["end"] <= later["started"],
                    "Follow-up must use an observation after taking control",
                )
                during = sum(
                    1
                    for prev, s in itertools.pairwise(steps)
                    if s["owner"] == v
                    and s["requested"] == v
                    and s["line"].startswith("APPROACH ")
                    and later.get("begin", later["end"]) <= s["begin"]
                    and s["end"] <= later["end"]
                    and math.dist(prev["state"]["eef"], s["state"]["eef"]) > 0.00001
                )
            extra.update(
                followup_step=later["frame"] if later else None,
                followup_first_line_ms=ms(origin, later["lines"][0][1])
                if later and later["lines"]
                else None,
                followup_finish_ms=ms(origin, later["end"]) if later else None,
                followup_moving_ticks=during,
            )
        timeline.append(
            dict(
                **extra,
                version=v,
                requested_step=r["step"],
                expected=r["expected"],
                selected=label,
                first_delta_ms=ms(origin, j["deltas"][0]) if j["deltas"] else None,
                first_line_ms=ms(origin, first_lines.get(v)),
                control_ms=ms(origin, then),
                closer_ms=ms(origin, toward),
                finish_ms=ms(origin, j["end"]),
                deltas=len(j["deltas"]),
                first_step=first["state"]["step"] if first else None,
                progress_before_edit_mm=progress,
                started_before_last_delta=bool(
                    then and j["deltas"] and then < j["deltas"][-1]
                ),
                moving_ticks_during_request=overlap,
            )
        )
    if case != "live":
        expected_count = {
            "straight": 1,
            "switch": 2,
            "reverse": 2,
            "rapid": 4,
            "recall": 3,
        }[case]
        require(
            len(timeline) == expected_count and 1 in commits, "Missing scripted changes"
        )
        first, second = cfg["pair"] or env.info["labels"][:2]
        if case == "reverse":
            first, second = second, first
        targets = [first, second, first, second][:expected_count]
        require(
            [r["expected"] for r in requests.values()] == targets,
            "Scripted case changed",
        )
        require(
            all(
                requests[i]["text"] == env.instructions[t]
                for i, t in enumerate(targets, 1)
                if not (case == "recall" and i == 3)
            ),
            "Instruction or evaluation convention changed",
        )
        if expected_count > 1:
            p = timeline[1]["requested_step"]
            start = frames[commits[1]["step"]]["state"]["distances"]
            actual = frames[p]["state"]["distances"]
            chosen = timeline[0]["selected"]
            require(
                start[chosen] - actual[chosen] + 1e-8 >= cfg["trigger_mm"] / 1000
                and not frames[p]["done"],
                "Not a mid-motion edit",
            )
    stream = all(
        t["deltas"] >= 2 and t["closer_ms"] is not None
        for t in timeline
        if t["first_step"] is not None
    )
    if staged:
        stream &= timeline[-1]["followup_moving_ticks"] > 0
    if len(requests) > 1:
        stream &= timeline[-1]["moving_ticks_during_request"] > 0
    if cfg.get("schema", 1) >= 2 and len(requests) > 1:
        last = timeline[-1]
        stream &= last["moving_ticks_before_commit"] > 0
        if (
            requests[current]["owner"]
            and last["selected"] != timeline[requests[current]["owner"] - 1]["selected"]
        ):
            stream &= last["turn_ms"] is not None
    passed = bool(score["passed"] and choice and stream)
    if case == "live" and cfg["expect"]:
        choice = timeline[-1]["selected"] == cfg["expect"]
        passed = bool(score["passed"] and choice and stream)
    if case == "live" and not cfg["expect"]:
        passed = None
    return dict(
        passed=passed,
        case=case,
        scene=cfg["scene"],
        model=cfg["model"],
        provider=cfg["provider"],
        native=env.info.get("native"),
        physical=score,
        stream=stream,
        matched=bool(choice),
        controls=list(commits),
        stale_contact_ticks=0,
        continued_approach_ticks=pending,
        discarded=discarded,
        checks=sorted(checks),
        holds=holds,
        steps=len(steps) - 1,
        frames=len(steps),
        max_interval_ms=round(max(gaps, default=0), 3),
        wall_motion_s=round((steps[-1]["end"] - steps[1]["begin"]) / 1e9, 3),
        sim_motion_s=round((len(steps) - 1) / env.info["hz"], 3),
        timeline=timeline,
        **({"staged": True} if staged else {}),
        **({"physics_pause_ms": round(pause_ns / 1e6, 3)} if modern else {}),
    )


def integrity(root):
    require(not (root / "hashes.json").is_symlink(), "Unexpected manifest symlink")
    manifest = read(root / "hashes.json")
    require(
        not any(p.is_symlink() for p in root.rglob("*")), "Unexpected evidence symlink"
    )
    actual = {
        str(p.relative_to(root)): hashfile(p)
        for p in root.rglob("*")
        if p.is_file() and p != root / "hashes.json"
    }
    require(
        actual == manifest and "summary.json" in manifest and "config.json" in manifest,
        "Evidence digest mismatch",
    )
    return {
        "integrity": True,
        "files": len(actual),
        "assessed": False,
        "recorded_pass": read(root / "summary.json").get("passed"),
    }


def verify(root, video=False):
    integrity(root)
    result = assess(root)
    require(result == read(root / "summary.json"), "Derived result changed")
    if video:
        cmd = [
            ffmpeg(),
            "-v",
            "error",
            "-xerror",
            "-i",
            str(root / "camera.mp4"),
            "-map",
            "0:v:0",
            "-progress",
            "pipe:1",
            "-f",
            "null",
            "-",
        ]
        status = subprocess.check_output(cmd, text=True)
        decoded = [
            int(s.split("=")[1]) for s in status.splitlines() if s.startswith("frame=")
        ][-1]
        require(decoded == result["frames"], "Video frame count mismatch")
    return result
