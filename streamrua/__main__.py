"""StreamRUA command line. Runs and comparison directories are append-only."""

import argparse
import json
from pathlib import Path

from .runtime import MODES
from .scenarios import CASES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="Run one real simulation episode")
    run.add_argument(
        "case",
        choices=[*CASES, "D01-late", "straight", "cut", "live"],
        default="D01",
        nargs="?",
    )
    run.add_argument("--mode", choices=MODES, default="stream-4")
    run.add_argument("--port", type=int, default=8765)
    run.add_argument("--voice", action="store_true")
    run.add_argument("--timeout", type=int, default=120)
    bench = actions.add_parser(
        "compare", help="Paired D10 and D08 trials on the same four GPUs"
    )
    bench.add_argument("--trials", type=int, default=20)
    replay = actions.add_parser("verify")
    replay.add_argument("path", type=Path)
    replay.add_argument("--physics", action="store_true")
    replay.add_argument("--all-frames", action="store_true")
    summary = actions.add_parser("inspect")
    summary.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        from .experiment import experiment

        experiment(args.trials)
        return 0
    if args.action == "run":
        from .experiment import run_one

        d, result = run_one(
            args.case,
            args.mode,
            port=args.port if args.case == "live" else None,
            voice_enabled=args.voice,
            timeout=args.timeout,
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
