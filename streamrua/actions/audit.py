"""Reconstruct programs, command ownership and timing independently of the simulator."""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from contextlib import closing
from dataclasses import asdict
from itertools import pairwise

from ..bench.audit import integrity, ms, read, require, rows, verify_video
from ..bench.recorder import hashfile, new_dir, save
from ..bench.replay import compare
from .base import Move, create, make_program, prompt, scoring_key
from .rua import parse_call, resolve
from .speech import SOURCES, spoken_instruction


def transcripts(events):
    texts, lines = {}, {}
    for e in events:
        if e["kind"] == "dispatch":
            texts[e["seq"]] = ""
            lines[e["seq"]] = []
        elif e["kind"] == "worker" and e["event"] == "delta":
            texts[e["id"]] += e["text"]
        elif e["kind"] == "line":
            lines[e["seq"]].append(
                {k: e[k] for k in ("index", "line", "move", "received", "step")}
            )
    return {i: (s, lines[i]) for i, s in texts.items()}


def export_text(root):
    """Also export partial responses from aborted episodes. Never overwrite evidence."""
    for seq, (text, lines) in transcripts(rows(root / "events.jsonl")).items():
        folder = root / f"q{seq:02d}"
        folder.mkdir(exist_ok=True)
        if not (folder / "output.txt").exists():
            with (folder / "output.txt").open("xb") as f:
                f.write(text.encode())
        if not (folder / "parsed.json").exists():
            save(folder / "parsed.json", lines)


def _programs(root, cfg, env, events, steps):
    requests, jobs, starts, pending = {}, {}, {}, deque()
    history, discarded, expected = [], [], deque()
    info = env["info"]
    last_target = None
    owner = version = view = 0
    last_step = last_time = pause_ns = 0
    paused = None
    for e in events:
        kind, step = e["kind"], e["step"]
        require(
            last_step <= step < len(steps) and last_time <= e["logged"], "Event order"
        )
        require(steps[step]["end"] <= e["logged"], "Event before completed tick")
        last_step, last_time = step, e["logged"]
        require(not expected or kind == "line", "Missing parsed line")
        if kind == "reset":
            require(not version and step == 0, "Late reset")
        elif kind == "request":
            version += 1
            view = 0
            require(e["version"] == version and e["owner"] == owner, "Request order")
            require(
                steps[step]["end"] <= e["received"] <= e["logged"], "Request timestamp"
            )
            requests[version] = e
            utterance = (
                spoken_instruction(cfg["scene"], e["text"])
                if e["source"] in SOURCES
                else e["text"]
            )
            history.append({"text": utterance, "started": []})
        elif kind == "dispatch":
            seq, view = e["seq"], view + 1
            require(
                seq == len(jobs) + 1 and view == e["view"] <= cfg["max_views"],
                "View order",
            )
            require(
                max(requests[version]["received"], steps[step]["end"])
                <= e["started"]
                <= e["logged"],
                "Dispatch timestamp",
            )
            if view > 1:
                prev = jobs[seq - 1]
                require(
                    prev["end"]
                    and prev["end"] <= e["started"]
                    and prev["program"].stop == "OBSERVE"
                    and owner == version
                    and not pending
                    and (view == 2 or steps[step]["done"]),
                    "Observation without a model request",
                )
            folder = root / f"q{seq:02d}"
            doc = read(folder / "input.json")
            require(
                (seq, version, view, step)
                == tuple(doc[k] for k in ("seq", "version", "view", "step"))
                and e["version"] == version,
                "Wrong input",
            )
            require(
                doc["image_sha256"] == hashfile(folder / "input.png")
                and doc["rgb"] == steps[step]["rgb"],
                "Camera digest",
            )
            require(
                doc["prompt"]
                == prompt(
                    info,
                    doc["observation"],
                    history,
                    view == 1,
                    edit_seconds=cfg.get("edit_seconds", 0),
                    rua_prompt=cfg.get("rua_prompt"),
                    voice=bool(cfg.get("voice")),
                ),
                "Prompt mismatch",
            )
            jobs[seq] = {
                "version": version,
                "view": view,
                "program": make_program(info, view == 1),
                "dispatched": e["started"],
                "last_received": e["started"],
                "begin": None,
                "end": None,
                "cancelled": False,
                "deltas": [],
                "first": None,
                "validated": None,
                "frame": step,
            }
        elif kind == "cancel":
            job = jobs[e["seq"]]
            require(
                job["version"] < version == e["new"]
                and not job["end"]
                and not job["cancelled"],
                "Invalid cancellation",
            )
            job["cancelled"] = True
        elif kind == "worker":
            seq = e["id"]
            job = jobs[seq]
            stale = version != job["version"]
            require(
                job["version"] == e["version"]
                and e["stale"] == stale
                and not job["end"]
                and job["last_received"] <= e["received"] <= e["logged"],
                "Worker response ordering",
            )
            event = e["event"]
            job["last_received"] = e["received"]
            require(
                event == "delta" or not e.get("text"),
                "Only text deltas may contain model output",
            )
            if event == "begin":
                require(not job["begin"] and not job["deltas"], "Duplicate inference")
                job["begin"] = e["received"]
                continue
            if event == "delta":
                require(
                    job["begin"] and isinstance(e["text"], str) and e["text"],
                    "Invalid delta",
                )
                job["deltas"].append(e["received"])
            else:
                require(event in ("finish", "fault"), "Unknown response")
                job["end"] = e["received"]
            if stale:
                require(job["cancelled"], "Uncancelled obsolete job")
                continue
            require(
                seq == len(jobs) and not e.get("cancelled") and event != "fault",
                "Bad response",
            )
            program = job["program"]
            delta = e["text"] if event == "delta" else ""
            for line, move in program.feed(delta, final=bool(job["end"])):
                idx = len(program.lines) - 1
                if view == 1:
                    require(
                        (
                            idx == 0
                            and move
                            and (
                                not isinstance(move, Move)
                                or (move.grip >= 60 and move.z >= 80)
                            )
                        )
                        or (idx == 1 and program.stop == "OBSERVE"),
                        "Unsafe first command",
                    )
                expected.append(
                    (seq, idx, line, asdict(move) if move else None, e["received"])
                )
        elif kind == "line":
            require(
                expected
                and expected.popleft()
                == tuple(e[k] for k in ("seq", "index", "line", "move", "received"))
                and e["version"] == version,
                "Parsed output differs from raw stream",
            )
            if e["move"] is not None:
                job = jobs[e["seq"]]
                if not job["first"]:
                    job.update(first=e["received"], validated=e["logged"])
                pending.append(e)
        elif kind in ("start", "discard"):
            require(pending, "No corresponding model command")
            line = pending.popleft()
            require(
                all(e[k] == line[k] for k in ("seq", "index", "line")),
                "Changed command order",
            )
            if kind == "discard":
                require(line["version"] < version, "Dropped current command")
                discarded.append([e["seq"], e["index"]])
                continue
            require(
                e["version"] == line["version"] == version
                and step + 1 not in starts
                and step + 1 < len(steps)
                and e["logged"] <= steps[step + 1]["begin"],
                "Unowned command or stale dispatch",
            )
            require(
                e["stream_open"] == (jobs[e["seq"]]["end"] is None),
                "Incorrect stream status",
            )
            owner = version
            raw = (
                parse_call(e["line"])
                if "arm_frame" in info
                else Move.parse(e["line"], info["limits"])
            )
            # Assessment 1 used the principal Euler branch even for a nearly
            # vertical wrist. Reproduce that behavior only for those archives.
            last_target = resolve(
                raw,
                info,
                steps[step]["state"],
                last_target,
                legacy_euler=cfg.get("assessment", 1) == 1,
            )
            if jobs[e["seq"]]["view"] == 1:
                require(
                    last_target.z >= 80 and last_target.grip >= 60, "Unsafe approach"
                )
            if "target" in e or "arm_frame" in info:
                compare(e["target"], asdict(last_target), key="servo target", tol=1e-9)
            starts[step + 1] = {**e, "target": asdict(last_target)}
            history[-1]["started"].append(line["line"])
        elif kind == "pause":
            require(paused is None and steps[step]["done"], "Invalid pause")
            paused = e
        elif kind == "resume":
            require(paused and paused["step"] == step, "Invalid resume")
            pause_ns += e["logged"] - paused["logged"]
            paused = None
        elif kind == "scored":
            require(e == events[-1] and step == len(steps) - 1, "Invalid score time")
        elif kind != "rejected":
            raise ValueError(f"Unexpected event {kind}")
    terminal = steps[-1]["state"]["terminal"]
    require(
        not expected and (not pending or terminal) and owner == version,
        "Unfinished queue",
    )
    require(
        all(j["end"] for j in jobs.values())
        and (terminal or jobs[len(jobs)]["program"].stop == "END"),
        "Unfinished generation",
    )
    for seq, (text, lines) in transcripts(events).items():
        folder = root / f"q{seq:02d}"
        require(
            (folder / "output.txt").read_bytes() == text.encode()
            and read(folder / "parsed.json") == lines,
            "Transcript mismatch",
        )
    return requests, jobs, starts, discarded, pause_ns


def _controls(steps, requests, jobs, starts):
    active = None
    requested = continued = 0
    for n, s in enumerate(steps):
        require(
            s["frame"] == s["state"]["step"] == n and s["begin"] <= s["end"],
            "Tick order",
        )
        if not n:
            require(
                (s["owner"], s["requested"], s["line"]) == (0, 0, None),
                "Initial command",
            )
            continue
        prev = steps[n - 1]
        require(
            prev["end"] <= s["begin"] and not prev["state"]["terminal"], "Illegal tick"
        )
        while requested < len(requests) and requests[requested + 1]["step"] < n:
            requested += 1
        require(
            s["requested"] == requested
            and requests[requested]["received"] <= s["begin"],
            "Wrong request",
        )
        if n in starts:
            active = starts[n]
            require(active["version"] == requested, "Started obsolete command")
            if n > 1 and not prev["done"]:
                require(
                    prev["owner"] < requested and jobs[prev["seq"]]["view"] == 1,
                    "Interrupted segment",
                )
            stop = n - 1 + active["target"]["ticks"]
        require(
            active
            and n <= stop
            and s["done"] == (n == stop or s["state"]["terminal"])
            and s["owner"] == active["version"]
            and all(s[k] == active[k] for k in ("seq", "index", "line")),
            "Control differs from model",
        )
        require(s["state"]["action"] is not None, "Missing actuator command")
        if s["owner"] < requested:
            require(jobs[s["seq"]]["view"] == 1, "Obsolete contact command")
            continued += 1
    require(steps[-1]["done"] or steps[-1]["state"]["terminal"], "Unfinished motion")
    return continued


def _timeline(cfg, steps, requests, jobs):
    result = []
    for v, request in requests.items():
        calls = [j for j in jobs.values() if j["version"] == v]
        job = calls[0]
        origin = request["received"]
        first = next((s for s in steps if s["owner"] == v), None)
        key = request["expected"]
        if v == len(requests):
            key = cfg.get("expect") or key
        prior = requests.get(request["owner"], {}).get("expected")
        then = first["begin"] if first else None
        turn = toward = None
        moving = follow = streak = 0
        for prev, s in pairwise(steps):
            motion = math.dist(prev["state"]["eef"], s["state"]["eef"]) > 1e-5
            if (
                motion
                and job["begin"]
                and job["begin"] <= s["begin"]
                and s["end"] <= min(job["end"], then or job["end"])
            ):
                moving += 1
            if motion and any(
                j["begin"] and j["begin"] <= s["begin"] and s["end"] <= j["end"]
                for j in calls[1:]
            ):
                follow += 1
            if not key or not first or s["owner"] != v or jobs[s["seq"]]["view"] != 1:
                continue
            a, b = prev["state"]["distances"], s["state"]["distances"]
            if a[key] - b[key] > 0.0001:
                toward = toward or s["end"]
            if prior and key != prior:
                projection = (b[prior] ** 2 - b[key] ** 2) - (
                    a[prior] ** 2 - a[key] ** 2
                )
                streak = (
                    streak + 1 if a[key] - b[key] > 0.0001 and projection > 0 else 0
                )
                if streak == 2 and turn is None:
                    turn = s["end"]
        result.append(
            {
                "version": v,
                "expected": key,
                "requested_step": request["step"],
                "first_step": first["frame"] if first else None,
                "first_action": first["line"] if first else None,
                "dispatch_ms": ms(origin, job["dispatched"]),
                "inference_begin_ms": ms(origin, job["begin"]),
                "first_delta_ms": ms(
                    origin, job["deltas"][0] if job["deltas"] else None
                ),
                "first_line_ms": ms(origin, job["first"]),
                "validation_ms": ms(origin, job["validated"]),
                "control_ms": ms(origin, then),
                "closer_ms": ms(origin, toward),
                "turn_ms": ms(origin, turn),
                "finish_ms": ms(origin, job["end"]),
                "moving_ticks_before_commit": moving,
                "followup_moving_ticks": follow,
                "deltas": len(job["deltas"]),
                "views": len(calls),
                "started_before_finish": bool(then and then < job["end"]),
                "input_queue_ms": ms(request["queued"], origin)
                if request.get("queued")
                else None,
            }
        )
    return result


def check_approaches(scene, steps, starts, timeline):
    """Post-hoc only. A slight decrease in range alone need not indicate the right destination."""
    # Measured from the logged body frame. The X5 shampoo mesh has an
    # off-centre origin near one end of the lying bottle.
    tolerance = {"libero": 50, "robotwin": 50, "robodojo": 130}[scene]
    passed = True
    for entry in timeline:
        n, key = entry["first_step"], entry["expected"]
        if not n:
            continue
        prev = steps[n - 1]
        entry["interrupted_motion"] = bool(
            n > 1
            and not prev["done"]
            and math.dist(prev["state"]["eef"], steps[n - 2]["state"]["eef"]) > 1e-5
        )
        if not key:
            continue
        waypoint = starts[n]["target"]
        xy = [waypoint["x"], waypoint["y"]]
        objects = prev["state"]["objects"]
        errors = {}
        for tag in ("A", "B"):
            obj = objects[tag]
            pos = obj["pos"] if isinstance(obj, dict) else obj
            errors[tag] = math.dist(xy, [1000 * x for x in pos[:2]])
        entry["approach_error_mm"] = round(errors[key], 3)
        entry["approach_limit_mm"] = tolerance
        entry["approach_matches"] = (
            errors[key] <= tolerance
            and errors[key] < errors["B" if key == "A" else "A"]
        )
        passed &= entry["approach_matches"]
    return passed


def assess(root):
    cfg = read(root / "config.json")
    require(cfg["schema"] == 4 and cfg["policy"] == "actions", "Not a numeric episode")
    env = read(root / "environment.json")
    info = env["info"]
    require(
        ("arm_frame" in info) == (cfg.get("action_format") == "rua"),
        "Control format mismatch",
    )
    model = read(root / "model.json")
    require(model["provider"] == cfg["provider"], "Provider mismatch")
    if cfg["provider"] == "codex":
        require(model["server_model"] == cfg["model"], "Server model mismatch")
    if cfg["provider"] == "hf":
        require(model["requested_model"] == cfg["model"], "Local model mismatch")
    if cfg["provider"] in ("chat", "responses"):
        require(model["model"] == cfg["model"], "API model mismatch")
    events, steps = rows(root / "events.jsonl"), rows(root / "steps.jsonl")
    require(
        events[0]["kind"] == "reset"
        and events[-1]["kind"] == "scored"
        and sum(e["kind"] == "reset" for e in events) == 1,
        "Incomplete episode",
    )
    require(1 < len(steps) <= cfg["budget"] + 1, "Invalid tick count")
    requests, jobs, starts, discarded, pauses = _programs(root, cfg, env, events, steps)
    continued = _controls(steps, requests, jobs, starts)
    case = cfg["case"]
    if cfg.get("voice"):
        from .speech_audit import validate_speech

        validate_speech(root, cfg, requests)
    else:
        require(
            not any(r["source"] in SOURCES for r in requests.values()),
            "Missing speech record",
        )
    score = events[-1]["score"]
    target = scoring_key(cfg)
    require(
        isinstance(score, dict)
        and score.get("target") == target
        and "passed" in score
        and (type(score["passed"]) is bool if target else score["passed"] is None),
        "Invalid score or scoring target",
    )
    if cfg.get("backend") == "isaac":
        from .isaac_audit import validate

        validate(steps, score, events[-1]["expected"])
    require(events[-1]["expected"] == scoring_key(cfg), "Scoring target mismatch")
    if case != "live":
        a, b = cfg.get("pair") or env["instructions"]
        order = {
            "straight": [a],
            "switch": [a, b],
            "reverse": [b, a],
            "rapid": [a, b, a, b],
            "recall": [a, b, a],
        }[case]
        require(
            [r["expected"] for r in requests.values()] == order,
            "Missing scripted request",
        )
        for v, r in requests.items():
            if cfg.get("voice"):
                continue
            require(
                r["text"]
                == (
                    "Actually do the first request again."
                    if case == "recall" and v == 3
                    else env["instructions"][r["expected"]]
                ),
                "Edited request text",
            )
        if len(requests) > 1:
            n = requests[2]["step"]
            move = starts[1]["target"]

            def residual(row):
                return math.dist(
                    (move["x"], move["y"]), [x * 1000 for x in row["state"]["eef"][:2]]
                )

            require(
                not steps[n]["done"]
                and steps[n]["owner"] == 1
                and residual(steps[0]) - residual(steps[n]) + 1e-7 >= cfg["trigger_mm"],
                "Missing mid-motion edit",
            )
    if case == "live" and cfg.get("assessment", 1) >= 2:
        # The browser can send free text. Only exact preset button text has an
        # unambiguous reference target. Resolve it here, after all motion ended.
        names = {text: label for label, text in env["instructions"].items()}
        requests = {
            v: {**r, "expected": names.get(r["text"])} for v, r in requests.items()
        }
    timeline = _timeline(cfg, steps, requests, jobs)
    end = timeline[-1]
    stream = (
        end["followup_moving_ticks"] > 0 and end["views"] >= 2 and end["deltas"] >= 2
    )
    if len(requests) > 1:
        stream &= end["moving_ticks_before_commit"] > 0
        prior = requests.get(requests[len(requests)]["owner"], {}).get("expected")
        if prior and prior != end["expected"]:
            stream &= end["turn_ms"] is not None
    matched = all(
        r["closer_ms"] is not None
        for r in timeline
        if r["first_step"] and r["expected"]
    )
    if cfg.get("assessment", 1) >= 2:
        matched &= check_approaches(cfg["scene"], steps, starts, timeline)
    passed = (
        bool(score["passed"] and stream and matched) if events[-1]["expected"] else None
    )
    return {
        "policy": "actions",
        "passed": passed,
        "case": case,
        "scene": cfg["scene"],
        "model": cfg["model"],
        "provider": cfg["provider"],
        "native": info["native"],
        "physical": score,
        "stream": stream,
        "matched": matched,
        "controls": [t["version"] for t in timeline if t["first_step"]],
        "steps": len(steps) - 1,
        "frames": len(steps),
        "moves": len(starts),
        "moves_streamed": sum(e["stream_open"] for e in starts.values()),
        "cancelled": sum(j["cancelled"] for j in jobs.values()),
        "discarded": discarded,
        "continued_approach_ticks": continued,
        "stale_contact_ticks": 0,
        "wall_motion_s": round((steps[-1]["end"] - steps[1]["begin"]) / 1e9, 3),
        "sim_motion_s": round((len(steps) - 1) / info["hz"], 3),
        "physics_pause_ms": round(pauses / 1e6, 3),
        "timeline": timeline,
    }


def verify_episode(root, video=False):
    integrity(root)
    result = assess(root)
    require(result == read(root / "summary.json"), "Derived result changed")
    if video:
        verify_video(root, result["frames"])
    return result


def replay_episode(root, scene):
    """Execute the logged numbers on a new simulator and compare the resulting physics."""
    from PIL import Image, ImageChops, ImageStat

    cfg = read(root / "config.json")
    require(cfg["scene"] == scene, "Wrong environment")
    events, steps = rows(root / "events.jsonl"), rows(root / "steps.jsonl")
    out = new_dir(root.resolve().parent, "recheck-" + scene)
    print("Replay", out, flush=True)
    starts = {e["step"] + 1: e["line"] for e in events if e["kind"] == "start"}
    queries = {}
    for e in events:
        if e["kind"] == "dispatch":
            queries.setdefault(e["step"], []).append(root / f"q{e['seq']:02d}")
    native = cfg["backend"] == "isaac"
    exact = views = 0
    errors = []
    previous = None
    target = events[-1]["expected"]
    with closing(
        create(
            scene,
            cfg["backend"],
            cfg["seed"],
            out,
            expected=target,
            action_format=cfg.get("action_format", "move"),
            rua_frame=cfg.get("rua_frame"),
        )
    ) as env:
        require(
            env.info["task"] == read(root / "environment.json")["info"]["task"],
            "Different task",
        )
        last_target = None
        for n, s in enumerate(steps):
            if n in starts:
                raw = (
                    parse_call(starts[n])
                    if "arm_frame" in env.info
                    else Move.parse(starts[n], env.info["limits"])
                )
                last_target = resolve(
                    raw,
                    env.info,
                    env.state(),
                    last_target,
                    legacy_euler=cfg.get("assessment", 1) == 1,
                )
                env.start(last_target)
            if n:
                require(bool(env.tick()) == s["done"], f"Duration changed at {n}")
            actual = json.loads(json.dumps(env.state(), allow_nan=False))
            expected = s["state"].copy()
            if native and "dispatcher_time" in expected:
                stamp = actual.pop("dispatcher_time")
                require(
                    math.isfinite(stamp) and stamp != previous, f"Stale camera at {n}"
                )
                previous = stamp
                expected.pop("dispatcher_time")
            compare(actual, expected, f"step {n}")
            rgb = env.frame().convert("RGB")
            exact += int(hashlib.sha256(rgb.tobytes()).hexdigest() == s["rgb"])
            for folder in queries.get(n, []):
                doc = read(folder / "input.json")
                with Image.open(folder / "input.png") as ref:
                    image = ref.convert("RGB")
                require(
                    hashlib.sha256(image.tobytes()).hexdigest() == s["rgb"],
                    "Input does not match raw camera",
                )
                if native:
                    # RTX uses stochastic samples. Check the unmarked input itself.
                    mae = (
                        sum(ImageStat.Stat(ImageChops.difference(image, rgb)).mean) / 3
                    )
                    require(mae <= 4, f"Model image MAE {mae} at {n}")
                    errors.append(mae)
                else:
                    require(
                        env.observe() == doc["observation"],
                        f"Different observation at {n}",
                    )
                    require(
                        image.tobytes() == rgb.tobytes(),
                        f"Different model image at {n}",
                    )
                views += 1
        if target:
            compare(env.score(target), events[-1]["score"], "score")
    require(native or exact == len(steps), "Different camera frames")
    report = {
        "recording": root.name,
        "passed": True,
        "states": len(steps),
        "exact_rgb": exact,
        "inputs": views,
        "rtx_image_mae": errors,
        "commands": len(starts),
        "score_checked": bool(target),
    }
    save(out / "report.json", report)
    return report
