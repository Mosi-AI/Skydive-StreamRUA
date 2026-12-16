"""Independent checks for the camera-driven recordings, no simulator imports."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import re

from streamrua.camera.audit import load_public, require, streams, decode
from tools import (
    grounding,
    vision_pairs,
    camera_timing,
    camera_report,
    camera_interrupt,
    camera_parallel,
    decision_clock,
    check_mixed,
    scaling_report,
    camera_lookup,
    camera_history,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/data/camera"
DIALOGUE = {
    "juicefirst": ("juice", 759, [13, 159, 423]),
    "milkfirst": ("milk", 763, [13, 160, 422]),
    "milkagain": ("milk", 763, [13, 160, 422]),
    "juiceagain": ("juice", 755, [13, 160, 423]),
}
CASES = {
    **DIALOGUE,
    "change": ("milk", 260, [13, 27]),
    "swap": ("milk", 493, [13, 147]),
    "repeat": ("juice", 250, [13, 23, 37]),
    "return": ("return", 235, [13, 147]),
    "online": ("milk", 539, [13, 173]),
    "fast": ("milk", 517, [13, 160]),
    "single": ("milk", 275, [13, 36]),
    "rapid": ("return", 275, [13, 169]),
    "rush": ("return", 270, [13, 165]),
    "order": ("juice", 771, [13, 165, 436]),
    "relay": ("juice", 757, [13, 163, 428]),
    "mixed": ("juice", 765, [13, 162, 430]),
    "parallel": ("juice", 773, [13, 165, 437]),
    "burst": ("return", 266, [13, 163]),
}
MISSES = {
    "ambiguous": ("juice", 24, [13, 23]),
    "conflict": ("milk", 231, [13, 167]),
    "bound": ("return", 172, [13]),
    "lost": ("juice", 506, [13, 158, 434]),
}
RECORDINGS = CASES | MISSES
WEIGHTS = {
    "Fast-RUA-4B-SFT": "9df2b14eab3608b60ad6dbdf07471ec4c2b64304561edd988aeeeb713123aab2",
    "Fast-RUA-9B-SFT": "ef90734af6fdb8da482c58e4e73fd98b6af5520a39dd819f73f6836af384d1db",
}


def read(name):
    return json.loads((DATA / name).read_text())


def webp(path):
    if path.parent == DATA:
        return bool(re.fullmatch(r"(held-(milk|orange)|layout-[0-6])\.webp", path.name))
    return (
        path.parent.parent == DATA
        and path.parent.name in RECORDINGS
        and bool(re.fullmatch(r"[1-9][0-9]*\.webp", path.name))
    )


def verify_dialogue(data, jobs, commits):
    from .camera_dialogue import CASES as suite, CHECKS, TURNS

    cfg = data["config"]
    key, shuffle, initial, second = suite[list(DIALOGUE).index(data["code"])]
    messages = [initial, second, TURNS[2][1], TURNS[3][1]]
    plans = [j for j in jobs.values() if j["task"] == "plan"]
    reviews = [j for j in jobs.values() if j["task"] == "check"]
    require(
        cfg["shuffle"] == data["regions"]["shuffle"] == shuffle
        and cfg["seed"] == 0
        and cfg["preempt"]
        and cfg["early_text"]
        and cfg["capture"] == "arrival"
        and [m["role"] for m in cfg["replicas"]] == ["check", "check", "full", "full"]
        and len({m["cuda_index"] for m in cfg["replicas"]}) == 4,
        "Dialogue settings",
    )
    require(
        [j["step"] for j in plans] == [turn[0] for turn in TURNS]
        and [j["messages"] for j in plans] == [messages[:i] for i in range(1, 5)]
        and [j["step"] for j in reviews] == list(CHECKS)
        and len(commits) == 3
        and all(c["stream_open"] for c in commits.values()),
        "Changed order or review probes",
    )
    target, basket = ("G", "A") if shuffle == 34 else ("C", "G")
    other = "D"
    if key == "milk":
        target, other = other, target
    require(
        [j["worker"] for j in plans] == [2, 2, 2, 3]
        and [j["hand"] for j in plans] == [None, target, other, other]
        and [j["vision"]["text"] if j.get("vision") else None for j in plans]
        == [target + " " + basket, other + " " + basket, None, target + " " + basket]
        and plans[2]["complete"]["stopped"]
        and not plans[2]["lines"]
        and plans[-1]["resolve"]["text"] == initial
        and plans[-1]["lines"][0]["line"].split()[:2] == ["MOVE", other],
        "Changed visual pairing or return",
    )
    require(
        all(not j.get("plan") for j in jobs.values())
        and len(data["regions"]["book"]) == 7
        and sum(e["event"] == "check" for e in data["events"]) == 7,
        "Dialogue strategy or checks",
    )


def score(data):
    name = data["code"]
    goal, n, first = RECORDINGS[name]
    passed = name in CASES
    report = data["summary"]
    steps = data["steps"]
    states = data["scoring"]
    jobs, commits = streams(data, strict=True)
    cfg = data["config"]
    require(
        not cfg["browser"]
        and bool(cfg.get("voice")) == (name == "mixed")
        and cfg["started_ns"] == 0,
        "Private session",
    )
    multi = name in camera_parallel.MULTI or name in DIALOGUE or name == "mixed"
    wall = multi or name in (
        "online",
        "fast",
        "conflict",
        "rapid",
        "rush",
        "bound",
        "single",
        "order",
        "lost",
    )
    if wall:
        received = next(
            e["received_ns"] for e in data["events"] if e["event"] == "request"
        )
        pts = [0] + [round((r["begin_ns"] - received) / 1e6) for r in steps[1:]]
        require(
            len(cfg["replicas"]) == (4 if multi else 1)
            and cfg["parallel_camera"]
            and cfg["strategy"]
            == (
                "resolved"
                if name in DIALOGUE
                else "planned"
                if name in ("online", "conflict", "order", "relay", "parallel", "mixed")
                else "direct"
            ),
            "Camera configuration",
        )
        if name == "relay":
            decision_clock.verify(data)
        if name == "mixed":
            check_mixed.route(data, jobs, commits)
        elif name in DIALOGUE:
            verify_dialogue(data, jobs, commits)
        elif multi:
            require(
                camera_parallel.summarize(data) == read("overlap.json")[name],
                "Worker timing or route",
            )
        elif name in ("order", "lost"):
            requests = [j for j in jobs.values() if j["task"] == "plan"]
            require(
                [j["step"] for j in requests] == [12, 146, 406, 416]
                and [j["hand"] for j in requests] == [None, "G", "D", "D"]
                and requests[-1]["messages"]
                == [
                    "把橙汁放进篮子里。",
                    "换成牛奶。",
                    "先把手里的放回原处。",
                    "还是把最开始要的那盒放进篮子里。",
                ],
                "Long order conversation",
            )
            require(
                [j["vision"]["text"] for j in requests]
                == ["G A", "D A", "D D", "G A" if passed else "E A"]
                and requests[2]["complete"]["stopped"]
                and all(r["version"] != 3 for r in steps),
                "Long order visual choices or stale v3",
            )
            checks = [e for e in data["events"] if e["event"] == "check"]
            disagree = [
                (e["step"], e["goal"], e["expected"]) for e in checks if not e["agree"]
            ]
            require(
                len(checks) == (16 if passed else 11)
                and disagree
                == ([(243, "G A", "D A")] if passed else [(512, "C A", "E A")]),
                "Disagreement trace",
            )
            if passed:
                require(
                    requests[-1]["resolve"]["text"] == "把橙汁放进篮子里。"
                    and requests[-1]["plan"]["text"] == "BACK D, SEND G A"
                    and any(e["step"] == 286 and e["agree"] for e in checks)
                    and [
                        r["step"]
                        for r, s in zip(steps[1:], steps)
                        if r["control"]["line"] == "CLOSE"
                        and (s["control"] or {}).get("line") != "CLOSE"
                    ]
                    == [90, 361, 634],
                    "Transfer plan or three distinct grasps",
                )
            else:
                require(
                    states[-1]["contacts"]["milk_1"]["grasp"]
                    and data["outcome"]["error"]
                    == "Refused('Unconfirmed gripper transition')",
                    "Expected the final release to be blocked",
                )
        elif name in ("rapid", "bound"):
            t = camera_interrupt.timing(data)
            require(
                t["earlier_answer"] == "D A"
                and not t["earlier_steps"]
                and not t["stale"]
                and t["earlier_tokens"] == (7 if passed else 69)
                and t["cut"] == t["stopped"] == passed
                and t["earlier_lines"] == (1 if passed else 13),
                "Overlapping revisions",
            )
            if passed:
                require(
                    t["answer"] == "G G"
                    and t["dispatch_ns"] < t["start_ns"] < 616_000_000
                    and t["checks"] == 6
                    and not t["disagreements"],
                    "Interrupted motion",
                )
            else:
                require(
                    t["answer"] is None
                    and t["start_ns"] is None
                    and t["checks"] == 3
                    and t["reason"]
                    == "Refused('Pending revision at clearance boundary')",
                    "Late revision",
                )
        elif name in ("rush", "single"):
            sent = [
                (j["version"], j["step"]) for j in jobs.values() if j["task"] == "plan"
            ]
            require(
                sent == [(1, 12), (3, 152) if name == "rush" else (2, 26)]
                and len(jobs) == 9
                and commits[first[-1]]["stream_open"],
                "Plan receipt",
            )
        else:
            metrics = camera_report.timing(data)
            switch = metrics["revision"]
            require(
                switch["start_ns"] < switch["done_ns"]
                and switch["stream_open"]
                and metrics["old_steps"] == first[-1] - 147
                and not metrics["stale"]
                and metrics["discards"] == 1
                and switch["frame"] == (151 if name == "online" else 146)
                and (metrics["agreements"], metrics["checks"])
                == ((13, 13) if passed else (4, 5)),
                "Recording does not support the handover display",
            )
    else:
        pts = list(range(0, (n + 1) * 50, 50))
    require(
        data["times"] == pts
        and report["clock"] == cfg["clock"] == ("wall" if wall else "step"),
        "Simulation time base",
    )
    require(
        list(commits) == first == report["first_steps"]
        and (
            [1, 2, 4]
            if name in DIALOGUE or name in ("order", "lost", "relay", "parallel", "mixed")
            else [1, 3]
            if name in ("rush", "rapid", "burst")
            else list(range(1, len(first) + 1))
        )
        == report["versions"]
        and len(jobs) == report["requests"]
        and len(states) == report["rgb_checked"] == len(steps) == n + 1
        and report["actions"] == n
        and report["expected"] == goal
        and report["passed"] is passed
        and report["execution_complete"] is passed
        and data["outcome"]["execution_complete"] is passed,
        "Public score or trajectory",
    )
    if name != "mixed":
        require(
            all(
                e.get("source") in (None, "script", "cli")
                and not e["event"].startswith(("asr", "voice"))
                for e in data["events"]
            ),
            "Private messages",
        )
    for m in cfg["replicas"]:
        expected = ("cuda", "torch.bfloat16") if wall else ("cpu", "torch.float32")
        require(
            m["weights_sha256"] == WEIGHTS[m["model"]]
            and (m["device"], m["dtype"]) == expected,
            "Unexpected checkpoint or device",
        )
    for j in jobs.values():
        role = cfg["replicas"][j["worker"]]["model"]
        require(
            role
            == "Fast-RUA-" + ("4B" if name in ("change", "single") else "9B") + "-SFT",
            "Decision model",
        )
        if j["motion"]:
            require(
                cfg["replicas"][j["motion"]["worker"]]["model"]
                == (
                    "Fast-RUA-9B-SFT"
                    if wall and name not in ("single", "parallel")
                    else "Fast-RUA-4B-SFT"
                ),
                "Actor",
            )
    for s, r in zip(states, steps, strict=True):
        require(s["step"] == r["step"], "Unaligned post-run scoring")
        if r["control"] is None:
            continue
        c = r["control"]
        require(
            len(c["action"]) == 7 and all(abs(v) <= 1 for v in c["action"]),
            "OSC command range",
        )
        if c["line"].startswith("MOVE "):
            _, k, z = c["line"].split()
            source = data["regions"]["book"][k]["center"]
            target = c["setpoint"]
            require(
                target == [v * 0.001 for v in (*source[:2], int(z))],
                "Moved outside selected image patch",
            )
        if c["line"] in ("CLOSE", "OPEN"):
            require(r["requested"] == r["version"], "New gripper step while pending")
    if name == "ambiguous":
        missed = jobs[3]
        fixed = streams(load_public("repeat"), strict=True)[0][3]
        require(
            missed["rgb"] == fixed["rgb"]
            and missed["messages"] == fixed["messages"]
            and missed["hand"] is fixed["hand"] is None
            and not missed["motion"]
            and missed["resolve"]["text"] == "把橙汁放回原位。"
            and fixed["resolve"]["text"] == "把橙汁放进篮子里。"
            and missed["plan"]["text"] == "BACK C"
            and fixed["plan"]["text"] == "SEND C G"
            and missed["decided"]["error"] == "Return conflicts with finger reading",
            "Failed resolver example",
        )
    elif name == "conflict":
        (bad,) = metrics["disagreements"]
        require(
            bad == dict(step=241, answer="G A", expected="D A")
            and all(r["control"]["line"] != "OPEN" for r in steps[1:])
            and states[-1]["contacts"]["orange_juice_1"]["grasp"]
            and data["outcome"]["error"] == "Refused('Unconfirmed gripper transition')",
            "Failed check example",
        )
    elif name not in ("order", "lost", "parallel"):
        require(
            all(x["event"] != "check" or x["agree"] for x in data["events"]),
            "Unconfirmed check",
        )
    targets = {"milk": "milk_1", "juice": "orange_juice_1", "return": None}
    for key in ("milk_1", "orange_juice_1"):
        obj = report["objects"][key]
        held = [r["step"] for r in states if r["contacts"][key]["grasp"]]
        distance = round(
            1000 * math.dist(states[0]["pos"][key], states[-1]["pos"][key]), 3
        )
        require(
            obj["displacement_mm"] == distance
            and len(held) == obj["grasp_steps"]
            and obj["first_grasp"] == (held[0] if held else None),
            "Grasp or displacement",
        )
        highest = round(max(r["pos"][key][2] for r in states) * 1000, 2)
        require(
            highest == obj["highest_mm"]
            and obj["released"] == (not states[-1]["contacts"][key]["any_gripper"]),
            "Lift or release",
        )
        if not passed:
            continue
        require(obj["released"], "Unreleased object")
        if held:
            longest = run = 0
            for j, s in enumerate(states):
                on = (
                    s["contacts"][key]["grasp"]
                    and s["pos"][key][2] - states[0]["pos"][key][2] >= 0.080
                )
                run = run + 1 if on else 0
                longest = max(longest, run)
            require(longest >= 5, "Sustained grasp missing")
        for r in states[-10:]:
            flags = r["contacts"][key]
            require(not flags["any_gripper"], "Final contact with gripper")
            if key == targets[goal]:
                require(
                    held and flags["in_basket"] and flags["on_basket"],
                    "Final placement",
                )
            else:
                require(
                    not flags["in_basket"] and flags["on_table"] and distance <= 15,
                    "Return",
                )
    return dict(
        steps=n,
        requests=len(jobs),
        first=first,
        wall=wall,
        passed=passed,
        seconds=pts[-1] / 1000,
    )


def predictions(key, d):
    from statistics import median

    m = d["meta"]
    require(
        m["model"] == f"Fast-RUA-{key.upper()}-SFT"
        and m["weights_sha256"] == WEIGHTS[m["model"]]
        and m["device"] == "cpu"
        and m["dtype"] == "torch.float32",
        "Expected a real CPU prediction",
    )
    require(d["cases"] == ["change", "swap", "repeat"], "Prediction sample set")
    expected = {}
    for label in d["cases"]:
        src = load_public(label)
        replicas = src["config"]["replicas"]
        for e in src["events"]:
            if (
                e.get("kind") in ("resolve", "vision", "plan", "motion")
                and replicas[e["worker"]]["model"] == m["model"]
            ):
                expected[label, e["seq"], e["kind"]] = e
    scores = {}
    require(len(d["rows"]) == len(expected) * 2, "Prediction count")
    for method in ("stock", "stream"):
        rows = [r for r in d["rows"] if r["variant"] == method]
        for r, (i, e) in zip(rows, expected.items(), strict=True):
            require(
                (r["case"], r["seq"], r["kind"]) == i
                and r["ids"] == e["ids"]
                and r["text"] == e["text"]
                and r["parity"]
                and r["matches_recording"]
                and not r["fallback"],
                "Prediction parity",
            )
            require(
                r["backend"] == ("stock" if method == "stock" else "static"),
                "Prediction engine",
            )
            if (
                method == "stock"
                or r["kind"] == "vision"
                or (r["kind"] == "resolve" and r["case"] == "swap")
            ):
                require(r["cache"] is None, "Unexpected cross-request reuse")
            else:
                length = (r["cache"]["fixed_tokens"] // 64) * 64
                require(
                    0 < length < e["tokens_in"]
                    and r["cache"]["reused_tokens"]
                    == (length if r["cache"]["hit"] else 0),
                    "Prefix",
                )
        lines = [r["first_line_ms"] for r in rows if r["first_line_ms"] is not None]
        scores[method] = dict(
            requests=len(rows),
            output_tokens=sum(len(r["ids"]) for r in rows),
            identical=len(rows),
            parity=len(rows),
            reused_tokens=sum((r["cache"] or {}).get("reused_tokens", 0) for r in rows),
            first_line_ms=median(lines) if lines else None,
        )
    require(scores == d["summary"], "Prediction summary")
    return scores


def audit(pixels=False):
    result = {}
    files = set()
    for name in RECORDINGS:
        d = load_public(name)
        result[name] = score(d)
        for e in d["events"]:
            if e["event"] != "dispatch":
                continue
            image = DATA / name / f"{e['seq']}.webp"
            files.add(image)
            require(image.is_file(), "Missing visual request")
            if pixels:
                from PIL import Image

                require(
                    sha256(Image.open(image).convert("RGB").tobytes()).hexdigest()
                    == e["rgb"],
                    "Visual request changed",
                )
    from experiments.models.camera_qa import audit as check_large

    joint = read("pairs.json")
    large = read("qa35.json")
    large_scores = check_large(large, joint)
    require(large_scores == large["scores"], "35B camera question summary")
    for q in joint["samples"]:
        files.add(DATA / q["image"])
        for key in ["4b", "9b"]:
            require(
                q[key]["text"] == decode(q[key]["ids"]), "Vision pair token decoding"
            )
    require(set(DATA.rglob("*.webp")) == files, "Unexpected or missing camera data")
    return dict(
        cases=result,
        localization=grounding.audit(read("grounding.json")),
        scaling=check_scaling(),
        history=camera_history.audit(read("history.json")),
        lookup={
            key: camera_lookup.audit(read("lookup-" + key + ".json"))
            for key in ("4b", "9b", "dialogue")
        },
        series=camera_report.audit(read("series.json")),
        interruptions=camera_interrupt.audit(read("interruptions.json")),
        predictions={
            k: predictions(k, read("predictions-" + k + ".json")) for k in ("4b", "9b")
        },
        pairs=vision_pairs.audit(joint, pixels=pixels),
        qa35=large_scores,
        timing=camera_timing.audit(read("rendering.json")),
    )


def check_scaling():
    results = {}
    unique = set()
    for key, count, scheme in (
        ("probe", 1, "probe"),
        ("1", 1, "fixed"),
        ("4", 4, "fixed"),
        ("route", 4, "route"),
    ):
        batch = read("scaling-" + key + ".json")
        require(
            len(batch["workers"]) == count and batch["schedule"] == scheme,
            "Experimental group",
        )
        results[key] = scaling_report.audit(batch)
        for row in batch["rows"]:
            unique.add(row["hashes"]["events.jsonl"])
    require(len(unique) == 48, "Repeated trial between groups")
    return results


def physics(name):
    from streamrua.camera.score import public_replay

    result, _ = public_replay(name)
    require(result["passed"] == (name in CASES), "Unexpected outcome for " + name)
    return name, result


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    parser = argparse.ArgumentParser(
        description="Recheck all exported visual requests and model responses"
    )
    parser.add_argument(
        "--physics",
        action="store_true",
        help="Replay all episodes, including the retained failures",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    parser.add_argument(
        "--output", type=Path, help="Save each physics result under a new directory"
    )
    args = parser.parse_args()
    if args.output and not args.physics:
        parser.error("Use --output with --physics")
    result = audit(pixels=args.physics)
    if not args.physics:
        print(json.dumps(result, indent=2))
        return
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    order = sorted(RECORDINGS, key=lambda k: -RECORDINGS[k][1])
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        for name, report in executor.map(physics, order):
            print(
                name,
                report["actions"],
                report["rgb_checked"],
                report["passed"],
                flush=True,
            )
            if args.output:
                with (args.output / (name + ".json")).open("x") as out:
                    print(json.dumps(report, indent=2), file=out)


if __name__ == "__main__":
    main()
