"""Skydive StreamRUA command line. Runs and comparison directories are append-only."""

import argparse
import json
from pathlib import Path

from .runtime import MODES
from .evidence import DISPLAY_CHOICES, DISPLAY_MS
from .scenarios import CASES, LONG_TAKES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="Run one real simulation episode")
    run.add_argument(
        "case",
        choices=[*CASES, "D01-late", "straight", "cut", *LONG_TAKES, "live"],
        default="D01",
        nargs="?",
    )
    run.add_argument("--mode", choices=MODES, default="stream-4")
    run.add_argument("--policy", choices=("arm", "tools"), default="arm")
    run.add_argument("--port", type=int, default=8765)
    run.add_argument("--voice", action="store_true")
    run.add_argument(
        "--display-ms",
        type=int,
        choices=DISPLAY_CHOICES,
        default=DISPLAY_MS,
        help="Live camera buffer from step start in ms (default 210)",
    )
    run.add_argument("--timeout", type=int, default=120)
    bench = actions.add_parser(
        "compare", help="Paired D10 and D08 trials on the same four GPUs"
    )
    bench.add_argument("--trials", type=int, help="Rotation count, default 20")
    bench.add_argument("--policy", choices=("arm", "tools"), help="Default arm")
    bench.add_argument(
        "--resume",
        type=Path,
        help="Resume between completed trials using the recorded protocol",
    )
    bench.add_argument(
        "--wait",
        type=int,
        default=36000,
        help="Max seconds to wait between device allocations",
    )
    replay = actions.add_parser("verify")
    replay.add_argument("path", type=Path)
    replay.add_argument("--physics", action="store_true")
    replay.add_argument("--all-frames", action="store_true")
    summary = actions.add_parser("inspect")
    summary.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        from .experiment import experiment, resume_experiment

        if args.resume is not None:
            if args.trials is not None or args.policy is not None:
                parser.error(
                    "--resume reads the trial count and policy from protocol.json"
                )
            resume_experiment(args.resume, args.wait)
        else:
            experiment(
                20 if args.trials is None else args.trials,
                args.wait,
                args.policy or "arm",
            )
        return 0
    if args.action == "run":
        from .experiment import run_one

        d, result = run_one(
            args.case,
            args.mode,
            port=args.port if args.case == "live" else None,
            voice_enabled=args.voice,
            display_ms=args.display_ms,
            timeout=args.timeout,
            policy=args.policy,
        )
        print(d / "realtime.mp4", flush=True)
        return 0 if result["case_pass"] else 1
    if args.action == "inspect":
        from .audit import evaluate

        print(json.dumps(evaluate(args.path), ensure_ascii=False, indent=2))
        return 0
    from .replay import verify

    result = verify(args.path, args.physics or args.all_frames, args.all_frames)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["case_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
