"""StreamRUA bench, using already-installed, separate simulator environments."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import traceback
from contextlib import ExitStack, closing
from pathlib import Path

from .audit import assess, integrity, read, verify
from .client import Client
from .recorder import Writer, hashes, new_dir, save, snapshot, sources
from .runner import Session

SCENES = ("libero", "robotwin", "robodojo")


def arguments(argv=None):
    parser = argparse.ArgumentParser(prog="./run.sh bench", description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    p = commands.add_parser(
        "run", aliases=["demo", "live"], help="One new physics episode"
    )
    p.add_argument("scene", choices=SCENES)
    p.add_argument(
        "--backend",
        choices=("mujoco", "isaac"),
        help="RoboDojo only. CPU MuJoCo port (default) or native Isaac Sim",
    )
    p.add_argument(
        "--case",
        choices=("switch", "reverse", "rapid", "straight", "recall", "live"),
        default="switch",
    )
    p.add_argument(
        "--model",
        default="gpt-6.3-astra",
        help="astra or a registered HF alias or directory or an explicit server model",
    )
    p.add_argument("--provider", choices=("codex", "hf", "chat", "responses"))
    p.add_argument(
        "--device", default="cpu", help="HF only. cpu or one idle physical GPU index"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--swap-labels",
        action="store_true",
        help="Exchange A/B on an otherwise identical scene",
    )
    p.add_argument("--pair", nargs=2, metavar=("FROM", "TO"))
    p.add_argument(
        "--trigger-mm",
        type=float,
        default=25,
        help="Measured approach progress before the edit",
    )
    p.add_argument(
        "--gap",
        type=int,
        default=3,
        help="Ticks between the two extra edits in rapid mode",
    )
    p.add_argument(
        "--port", type=int, help="Live web controls on loopback (0 picks a free port)"
    )
    p.add_argument(
        "--idle",
        type=float,
        default=240,
        help="Web mode first-instruction deadline, seconds",
    )
    p.add_argument("--first", help="Live only, custom first text")
    p.add_argument(
        "--expect", help="Live only, independent expected final label for scoring"
    )
    p.add_argument("--budget", type=int, default=2500, help="Tick limit")
    p.add_argument(
        "--timeout", type=float, default=120, help="Per-inference deadline in seconds"
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ.get("STREAMRUA_RUNS", "runs")) / "v02",
    )
    p.add_argument(
        "--review",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require a matching second vision call before contact",
    )
    p.add_argument(
        "--staged",
        action="store_true",
        help="Request only APPROACH first, then obtain the remaining actions from a new moving frame",
    )
    p.add_argument(
        "--unpaced", action="store_true", help="Advance physics without rate limiting"
    )
    p = commands.add_parser(
        "suite",
        help="Run a JSON experiment plan sequentially, verify each episode and keep all attempts",
    )
    p.add_argument("plan", type=Path)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the expanded commands",
    )
    p.add_argument(
        "--skip-replay",
        action="store_true",
        help="Skip fresh physics replay, still verify video",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ.get("STREAMRUA_RUNS", "runs")) / "v02",
    )
    p = commands.add_parser(
        "probe",
        help="Make four new visual decisions from one fixed native RoboDojo frame",
    )
    p.add_argument("scene", choices=["robodojo"])
    p.add_argument("episode", type=Path)
    p.add_argument("--model", default="astra")
    p.add_argument("--provider", choices=("codex", "hf", "chat", "responses"))
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ.get("STREAMRUA_RUNS", "runs")) / "v02",
    )
    p = commands.add_parser(
        "compare", help="Check the matched A/B visual-label intervention"
    )
    p.add_argument("standard", type=Path)
    p.add_argument("exchanged", type=Path)
    p = commands.add_parser(
        "verify", help="Check hashes, model streams, command ownership and score"
    )
    p.add_argument("episode", type=Path)
    verification = p.add_mutually_exclusive_group()
    verification.add_argument(
        "--video", action="store_true", help="Also decode the complete MP4 using ffmpeg"
    )
    verification.add_argument(
        "--integrity-only",
        action="store_true",
        help="Check file digests only, including failed attempts",
    )
    p = commands.add_parser(
        "replay", help="Re-execute logged skills in the same simulator without a model"
    )
    p.add_argument("scene", choices=SCENES)
    p.add_argument("episode", type=Path)
    commands.add_parser(
        "close-isaac",
        help="Close the native worker at STREAMRUA_ISAAC_SOCKET after the episode",
    )
    p = commands.add_parser(
        "models", help="Model inventory, checksums and downloads via tools/bench.sh"
    )
    args = parser.parse_args(argv)
    if args.mode in ("run", "demo", "live"):
        if args.staged and not args.review:
            parser.error("--staged requires --review")
        if args.backend and args.scene != "robodojo":
            parser.error("--backend is specific to RoboDojo")
        if args.scene == "robodojo":
            args.backend = args.backend or "mujoco"
            if args.backend == "isaac":
                args.budget = min(args.budget, 200)
        if args.model == "astra":
            args.model = "gpt-6.3-astra"
        args.provider = args.provider or (
            "codex" if args.model == "gpt-6.3-astra" else "hf"
        )
        if args.mode == "live":
            args.case = "live"
        if args.port is not None and not 0 <= args.port <= 65535:
            parser.error("Invalid loopback port")
        if (args.first or args.expect or args.port is not None) and args.case != "live":
            parser.error("--first/--expect/--port are for live requests only")
        if args.provider != "hf" and args.device != "cpu":
            parser.error("--device is only for local Hugging Face models")
        if args.case == "live" and args.unpaced:
            parser.error("live mode uses paced control")
        if not (
            0 < args.idle <= 3600
            and 0 < args.trigger_mm < 1000
            and 0 < args.timeout <= 3600
            and args.budget >= 1
            and args.gap >= 1
        ):
            parser.error("Invalid timing or progress bound")
    return args


def run(args):
    root = new_dir(args.out, args.scene + "-" + args.provider + "-" + args.case)
    print("Episode", root, flush=True)
    config = {k: v for k, v in vars(args).items() if k != "out"}
    save(root / "config.json", dict(**config, schema=3, source=sources(args.scene)))
    error = None
    score = None
    keyboard = False
    try:
        snapshot(root, args.scene)
        module = importlib.import_module("." + args.scene, __package__)
        with ExitStack() as stack:
            env = stack.enter_context(
                closing(
                    module.create(
                        args.seed,
                        root,
                        swap_labels=args.swap_labels,
                        **({"backend": args.backend} if args.backend else {}),
                    )
                )
            )
            save(
                root / "environment.json",
                {
                    "info": env.info,
                    "instructions": env.instructions,
                    "prompt": env.prompt,
                },
            )
            print(env.info["task"], "·", args.model, flush=True)
            model = stack.enter_context(
                closing(
                    Client(args.provider, args.model, args.device, root, args.timeout)
                )
            )
            save(root / "model.json", model.meta)
            writer = stack.enter_context(closing(Writer(root)))
            try:
                score = Session(env, model, writer, args).run()
            except BaseException as exc:
                writer.event("abort", reason=str(exc))
                raise
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - retain failed simulator attempts
        error = f"{type(exc).__name__}: {exc}"
        keyboard = isinstance(exc, KeyboardInterrupt)
        with (root / "failure.log").open("x") as f:
            traceback.print_exc(file=f)
        traceback.print_exc()
    result = {"passed": False, "error": error, "physical": score}
    if error is None:
        try:
            result = assess(root)
        except Exception as exc:  # noqa: BLE001 - record failures in the separate audit stage
            result["error"] = f"{type(exc).__name__}: {exc}"
            with (root / "audit_failure.log").open("x") as f:
                traceback.print_exc(file=f)
            traceback.print_exc()
    save(root / "summary.json", result)
    hashes(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Episode", root)
    if keyboard:
        return 130
    return (
        0
        if result["passed"] or (args.case == "live" and result.get("passed") is None)
        else 1
    )


def main(argv=None):
    args = arguments(argv)
    if args.mode == "probe":
        from .robodojo.probe import run_probe

        if not 0 < args.timeout <= 3600:
            raise ValueError("Invalid timeout")
        model = "gpt-6.3-astra" if args.model == "astra" else args.model
        provider = args.provider or ("codex" if model == "gpt-6.3-astra" else "hf")
        result = run_probe(args.episode, args.out, provider, model, args.timeout)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 1
    if args.mode == "compare":
        from .contrast import compare_labels

        result = compare_labels(args.standard, args.exchanged)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 1
    if args.mode == "suite":
        from .suite import suite

        return suite(args, arguments)
    if args.mode in ("verify", "replay"):
        if getattr(args, "integrity_only", False):
            print(json.dumps(integrity(args.episode), ensure_ascii=False, indent=2))
            return 0
        if read(args.episode / "config.json").get("kind") == "frozen_image_probe":
            if args.mode != "verify" or args.video:
                raise ValueError("A frozen-image probe has no video or physics replay")
            from .robodojo.probe_audit import verify_probe

            result = verify_probe(args.episode)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        result = verify(args.episode, video=getattr(args, "video", False))
        if args.mode == "replay":
            from .replay import replay

            result = replay(args.episode, args.scene)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.mode == "close-isaac":
        from .robodojo.isaac_protocol import Connection

        with closing(Connection()) as conn:
            conn.request("shutdown")
        return 0
    if args.mode == "models":
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
