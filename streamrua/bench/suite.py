"""Validate a small experiment plan before starting any paid or local inference."""

from __future__ import annotations

import json
import math
import shlex
import subprocess
from pathlib import Path

from .audit import read, require
from .recorder import new_dir, save

BASE = Path(__file__).resolve().parents[2]
LAUNCH = ["./run.sh", "bench"]
NAMES = {
    "scene",
    "policy",
    "action_format",
    "rua_frame",
    "rua_prompt",
    "max_views",
    "edit_seconds",
    "backend",
    "cases",
    "model",
    "provider",
    "device",
    "pair",
    "seed",
    "review",
    "voice",
    "staged",
    "unpaced",
    "swap_labels",
    "timeout",
    "budget",
    "gap",
    "trigger_mm",
}


def expand(data, parse):
    require(
        isinstance(data, dict) and set(data) <= {"version", "defaults", "runs"},
        "Unknown plan field",
    )
    require(
        type(data.get("version")) is int and data["version"] == 1,
        "Expected plan version 1",
    )
    defaults = data.get("defaults", {})
    require(
        isinstance(defaults, dict) and set(defaults) <= NAMES, "Unknown plan defaults"
    )
    require(
        isinstance(data.get("runs"), list) and data["runs"], "Provide one or more runs"
    )
    commands = []
    for row in data["runs"]:
        require(isinstance(row, dict) and set(row) <= NAMES, "Unknown run field")
        values = {**defaults, **row}
        scene = values.pop("scene", None)
        cases = values.pop("cases", ["switch"])
        require(type(scene) is str and not scene.startswith("-"), "Missing scene")
        require(type(cases) is list and cases, "Provide one or more cases")
        require("model" in values, "Declare the model explicitly")
        flags = []
        for k, v in values.items():
            flag = "--" + k.replace("_", "-")
            if k in ("review", "unpaced", "swap_labels", "staged", "voice"):
                require(type(v) is bool, f"Expected a boolean for {k}")
                if v:
                    flags.append(flag)
                elif k == "review":
                    flags.append("--no-review")
            elif k == "pair":
                require(
                    isinstance(v, list)
                    and len(v) == 2
                    and all(
                        isinstance(label, str)
                        and len(label) == 1
                        and "A" <= label <= "Z"
                        for label in v
                    )
                    and v[0] != v[1],
                    "Invalid pair",
                )
                flags.extend([flag, *v])
            else:
                if k in ("timeout", "trigger_mm", "edit_seconds"):
                    require(
                        type(v) in (float, int) and math.isfinite(v),
                        f"Expected a number for {k}",
                    )
                elif k in ("seed", "gap", "budget", "max_views"):
                    require(type(v) is int, f"Expected an integer for {k}")
                else:
                    require(
                        isinstance(v, str)
                        and v
                        and v.isprintable()
                        and not v.startswith("-"),
                        f"Invalid value for {k}",
                    )
                flags.extend([flag, str(v)])
        for case in cases:
            require(
                case in ("switch", "reverse", "rapid", "straight", "recall"),
                "Unknown or interactive case in suite",
            )
            argv = ["run", scene, "--case", case, *flags]
            parse(argv)
            commands.append(argv)
    return commands


def invoke(argv, log):
    with log.open("x") as output:
        return subprocess.run(
            LAUNCH + argv,
            cwd=BASE,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def attempt(folder, argv, replay):
    out = folder / "episodes"
    out.mkdir()
    row = {
        "command": LAUNCH + argv,
        "passed": False,
        "verified": False,
        "replayed": False,
    }
    row["run_code"] = invoke(argv + ["--out", str(out)], folder / "run.log")
    episodes = list(out.iterdir())
    if len(episodes) != 1 or not (episodes[0] / "summary.json").is_file():
        row["error"] = "Episode was not saved, see run.log"
        return row
    root = episodes[0]
    row["episode"] = str(root.relative_to(folder.parent))
    result = read(root / "summary.json")
    row["result"] = result
    if result.get("error"):
        row["error"] = result["error"]
        return row
    row["verified"] = (
        invoke(["verify", str(root), "--video"], folder / "verify.log") == 0
    )
    if replay and row["verified"]:
        row["replayed"] = (
            invoke(["replay", argv[1], str(root)], folder / "replay.log") == 0
        )
        if row["replayed"]:
            reports = list(out.glob("*-recheck-*/report.json"))
            require(
                len(reports) == 1 and read(reports[0])["recording"] == root.name,
                "Missing replay evidence",
            )
            row["report"] = str(reports[0].relative_to(folder.parent))
    row["passed"] = (
        row["run_code"] == 0
        and result.get("passed") is True
        and row["verified"]
        and (row["replayed"] or not replay)
    )
    return row


def suite(options, parse):
    data = read(options.plan)
    commands = expand(data, parse)
    if options.dry_run:
        for argv in commands:
            print(shlex.join(LAUNCH + argv))
        return 0
    # Respect explicit output paths. The first command supplies the default
    # archive root, so old skill-only plans continue to write to v02.
    base = new_dir(options.out or parse(commands[0]).out, "suite")
    print("Suite", base, flush=True)
    save(base / "plan.json", data)
    save(base / "commands.json", [LAUNCH + c for c in commands])
    attempts = []
    for i, argv in enumerate(commands, 1):
        folder = base / f"{i:02d}-{argv[1]}-{argv[3]}"
        folder.mkdir()
        print(f"[{i}/{len(commands)}]", shlex.join(LAUNCH + argv), flush=True)
        try:
            row = attempt(folder, argv, not options.skip_replay)
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
            row = {
                "command": LAUNCH + argv,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        save(folder / "attempt.json", row)
        attempts.append(row)
        print(
            "PASS" if row["passed"] else "FAIL",
            row.get("error", row.get("episode", "")),
            flush=True,
        )
        if row.get("run_code") in (130, -2):
            break
    count = sum(row["passed"] for row in attempts)
    summary = {
        "planned": len(commands),
        "attempted": len(attempts),
        "passed": count,
        "require_replay": not options.skip_replay,
        "attempts": attempts,
    }
    save(base / "suite.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "attempts"}), flush=True)
    return 0 if count == len(commands) else 1
