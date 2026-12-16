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
    p = commands.add_parser("serve", help="Serve a local vision model over HTTP")
    p.add_argument("--model", required=True, help="HF alias or trusted local directory")
    p.add_argument("--served-model-name", help="Required public name for a directory")
    p.add_argument("--device", default="cpu", help="cpu or one idle physical GPU index")
    p.add_argument("--host", default="127.0.0.1", help="IPv4 bind address")
    p.add_argument("--port", type=int, default=8000, help="0 selects a free port")
    p.add_argument("--timeout", type=float, default=120, help="Per-request seconds")
    p = commands.add_parser(
        "run", aliases=["demo", "live"], help="One new physics episode"
    )
    p.add_argument("scene", choices=SCENES)
    p.add_argument(
        "--policy",
        choices=("actions", "skills"),
        default="actions",
        help="Execute model-authored numeric commands (default) or reproduce the legacy scripted skills",
    )
    p.add_argument(
        "--max-views",
        type=int,
        default=6,
        help="Maximum model observations per instruction",
    )
    p.add_argument(
        "--rua-frame",
        choices=("arm", "table"),
        help="Fast-RUA arm base or an explicit table-center coordinate frame",
    )
    p.add_argument(
        "--rua-prompt",
        choices=("standard", "visual"),
        help="Include patch RGB with visual (default for Fast-RUA 9B and for voice on 4B), or use standard",
    )
    p.add_argument(
        "--action-format",
        choices=("auto", "move", "rua"),
        default="auto",
        help="LIBERO Fast-RUA tool calls or six-number MOVE lines",
    )
    p.add_argument(
        "--edit-seconds",
        type=float,
        default=0.0,
        help="Ask the model for this much initial motion time for edits. Never rescales its output",
    )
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
        default=None,
        help="Measured approach progress in mm before the edit (actions 8, skills 25)",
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
        "--voice",
        action="store_true",
        help="Streaming Mandarin ASR from paced fixtures or a push-to-talk live web session",
    )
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
        default=None,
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
        help="Historical --policy skills only. Numeric actions always use a fresh observation",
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
        default=None,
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
        "replay", help="Re-execute logged actions in the same simulator without a model"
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
    if args.mode == "serve":
        if not (0 <= args.port <= 65535 and 0 < args.timeout <= 3600):
            parser.error("Invalid service port or timeout")
        if args.device != "cpu" and not args.device.isdecimal():
            parser.error("Use cpu or a physical device number")
    if args.mode in ("run", "demo", "live"):
        if args.trigger_mm is None:
            args.trigger_mm = 8 if args.policy == "actions" else 25
        if args.policy == "actions" and (
            args.staged or args.swap_labels or not args.review
        ):
            parser.error(
                "--staged, --swap-labels and --no-review require --policy skills"
            )
        if args.policy == "skills" and args.action_format != "auto":
            parser.error("--action-format is only for model-authored actions")
        if args.out is None:
            args.out = Path(os.environ.get("STREAMRUA_RUNS", "runs")) / (
                "v03" if args.policy == "actions" else "v02"
            )
        if not 1 <= args.max_views <= 32:
            parser.error("Expected one to 32 observations per instruction")
        if not 0 <= args.edit_seconds <= 12 or (
            args.edit_seconds and args.policy != "actions"
        ):
            parser.error(
                "--edit-seconds requires the actions policy and a value from 0 to 12"
            )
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
        from .weights import ALIASES

        name = Path(args.model).name.lower().replace("_", "-")
        if args.action_format == "auto":
            use_rua = (
                args.policy == "actions"
                and args.scene == "libero"
                and (
                    "fast-rua" in name or ALIASES.get(name, "").startswith("fast-rua-")
                )
            )
            args.action_format = "rua" if use_rua else "move"
        if args.action_format == "rua" and (
            args.policy != "actions" or args.scene != "libero"
        ):
            parser.error("--action-format rua requires LIBERO and --policy actions")
        if args.rua_frame and args.action_format != "rua":
            parser.error("--rua-frame requires --action-format rua")
        if args.action_format == "rua" and not args.rua_frame:
            args.rua_frame = "arm"
        if args.rua_prompt and args.action_format != "rua":
            parser.error("--rua-prompt requires --action-format rua")
        if args.action_format == "rua" and args.rua_prompt is None:
            args.rua_prompt = (
                "visual"
                if (
                    ALIASES.get(name) == "fast-rua-9b-sft"
                    or (args.voice and ALIASES.get(name) == "fast-rua-4b-sft")
                )
                else "standard"
            )
        if args.mode == "live":
            args.case = "live"
        if args.voice and (args.policy != "actions" or args.unpaced):
            parser.error("--voice needs paced, model-authored actions")
        if args.voice and args.case == "live" and args.port is None:
            args.port = 0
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
    if args.mode == "serve":
        from . import serve

        return serve.run(args)
    if args.mode in ("run", "demo", "live") and args.policy == "actions":
        from ..actions.session import run_episode

        return run_episode(args)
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
        if read(args.episode / "config.json").get("policy") == "actions":
            from ..actions.audit import replay_episode, verify_episode

            result = verify_episode(args.episode, video=getattr(args, "video", False))
            if args.mode == "replay":
                result = replay_episode(args.episode, args.scene)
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
