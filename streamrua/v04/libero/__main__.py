"""Run the interactive Fast-RUA Python experiment using only physical simulation."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing, contextmanager
from copy import copy
from pathlib import Path
from time import monotonic_ns

from ...bench.recorder import hashes, new_dir
from ..telemetry import gpu_trace
from ..voice import Voice
from . import UPSTREAM, kernels
from .services import (
    Policy,
    check_harness,
    child_env,
    idle_group,
    policy_devices,
    sam3,
    save,
)


def create(args):
    from .records import snapshot

    root = new_dir(args.out, f"conversation-{args.model}-{args.lang}")
    print(f"Episode {root}", flush=True)
    meta = {
        "scene": "libero",
        "profile": "libero",
        "upstream": UPSTREAM,
        "benchmark": False,
        "argv": ["tools/v04_libero.sh", *sys.argv[1:]],
        **{
            k: v
            for k, v in vars(args).items()
            if isinstance(v, (int, float, str, bool)) and k != "visible"
        },
    }
    save(root / "config.json", meta)
    if args.series:
        shutil.copyfile(args.out / "source.tar.gz", root / "source.tar.gz")
    else:
        snapshot(root)
    return root


@contextmanager
def advisory_score(score):
    """Affects text about secondary detections. Mask selection stays native."""
    from rua_harness.vision import rgbd

    previous = rgbd.OTHER_SCORE
    rgbd.OTHER_SCORE = score
    try:
        yield
    finally:
        rgbd.OTHER_SCORE = previous


def episode(args, root, model, url):
    from .records import Records
    from .session import Session

    cards = policy_devices(args)
    if args.sam3_device.isdecimal():
        cards.append(args.sam3_device)
    with (
        gpu_trace(root, cards),
        Voice(root, args.lang) as voice,
        closing(Records(root)) as log,
        advisory_score(args.alternative_score),
    ):
        Session(args, root, model, url, voice, log).run()
    if args.command == "live":
        return {
            "live": True,
            "passed": None,
            "scored": False,
            "utterances": len(voice.records),
        }
    from .audit import analyze

    return analyze(root)


def failed(root, exc):
    with (root / "failure.log").open("x", encoding="utf-8") as out:
        out.write(traceback.format_exc())
    traceback.print_exc()
    return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}


def finish(root, report):
    save(root / "summary.json", report)
    hashes(root)
    print(root, report, flush=True)


def series(args, shared, model, url):
    reports = {}
    for item in args.series.split(","):
        lang, seed, order = item.split(":")
        opts = copy(args)
        opts.lang, opts.seed, opts.reverse = lang, int(seed), order == "reverse"
        opts.out = shared
        root = create(opts)
        for name in ("checkpoint.json", "sam3.json"):
            shutil.copyfile(shared / name, root / name)
        try:
            # A new environment, recognizer, dialogue and kernel on every trial.
            # No persistent variables, history or instruction go to the next one.
            if model.get() is not None:
                raise RuntimeError("Worker still has outstanding responses")
            model.seq = 0
            report = episode(opts, root, model, url)
        except (Exception, KeyboardInterrupt) as exc:
            report = failed(root, exc)
            finish(root, report)
            if isinstance(exc, KeyboardInterrupt) or model.proc.poll() is not None:
                raise
        else:
            finish(root, report)
        reports[root.name] = report["passed"]
    return {"passed": all(reports.values()), "episodes": reports}


@contextmanager
def startup(factories, parallel):
    """Enter independent contexts concurrently and unwind after all launches stop.

    Each worker owns a separate stack. A successful worker can finish just as
    its peer fails. Both stacks are retained even on that path. Interrupts
    reach the main thread, which cancels readiness waits before joining.
    """
    abort = threading.Event() if parallel else None
    begin = monotonic_ns()
    with ExitStack() as resources:
        stacks = {key: resources.enter_context(ExitStack()) for key in factories}

        def enter(key):
            start = monotonic_ns()
            handle = stacks[key].enter_context(factories[key](abort))
            return key, handle, start, monotonic_ns()

        if parallel:
            with ThreadPoolExecutor(
                max_workers=len(factories), thread_name_prefix="start"
            ) as pool:
                try:
                    futures = [pool.submit(enter, key) for key in factories]
                    records = [future.result() for future in as_completed(futures)]
                except BaseException:
                    abort.set()
                    raise
        else:
            records = [enter(key) for key in factories]
        services = {}
        clocks = {"begin_ns": begin, "parallel": parallel}
        for key, handle, start, end in records:
            services[key] = handle
            clocks[f"{key}_begin_ns"] = start
            clocks[f"{key}_ready_ns"] = end
        clocks["ready_ns"] = max(record[3] for record in records)
        yield services, clocks


@contextmanager
def stop_on_signal():
    """Treat termination as an interrupt so separate process groups get reaped."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"Stopping on signal {signum}")

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        for sig in previous:
            signal.signal(sig, interrupt)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run(args):
    from .records import snapshot

    root = new_dir(args.out, f"series-{args.model}") if args.series else create(args)
    print(f"Serving {root}", flush=True)
    if args.series:
        snapshot(root)
    try:
        card, *peers = idle_group(policy_devices(args), args.visible)
        factories = {
            "policy": lambda abort: closing(
                Policy(root, args, card, peers=peers, startup_abort=abort)
            ),
            "sam3": lambda abort: sam3(root, args, card, startup_abort=abort),
        }
        with (
            stop_on_signal(),
            startup(factories, args.parallel_startup) as (handles, clocks),
        ):
            save(root / "startup.json", clocks)
            report = (series if args.series else episode)(
                args, root, handles["policy"], handles["sam3"]
            )
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - persist all failed launches
        report = failed(root, exc)
    finish(root, report)
    return 0 if report["passed"] or report.get("live") else 1


def interpreters(args, runtime):
    """Select a policy environment independently of the SAM3 installation."""
    kernels.precision_options(args)
    base = Path(os.getenv("STREAMRUA_MODEL_PY") or runtime / "model/bin/python")
    if getattr(args, "fused_linear", False):
        if (
            args.backend not in ("eager", "graph", "cached")
            or args.attention != "sdpa"
            or args.model not in ("4b", "9b")
        ):
            raise ValueError("--fused-linear requires native 4B/9B with SDPA")
        from .kernels import DISTRIBUTIONS

        worker = Path(os.getenv("STREAMRUA_FLA_PY") or runtime / "fla/bin/python")
        # Module specifications and wheel metadata are safe on a CPU. Actual
        # binding checks run on the isolated model worker after GPU admission.
        probe = (
            "from importlib.metadata import version\n"
            "from importlib.util import find_spec\n"
            "for package in ('torch', 'transformers', 'fla', 'triton', "
            "'causal_conv1d', 'causal_conv1d_cuda'):\n"
            "    if find_spec(package) is None: raise SystemExit('missing ' + package)\n"
            f"for distribution in {DISTRIBUTIONS!r}: version(distribution)"
        )
        try:
            subprocess.run(
                [worker, "-IB", "-c", probe],
                env=child_env(""),
                timeout=30,
                capture_output=True,
                text=True,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            reason = getattr(exc, "stderr", "") or str(exc)
            raise ValueError(
                f"FLA unavailable in {worker} ({reason.strip()}). Set STREAMRUA_FLA_PY."
            ) from exc
        return worker, base
    if args.backend in ("vllm", "sglang"):
        if args.attention != "sdpa":
            raise ValueError(
                f"--backend {args.backend} selects its own attention kernel. "
                "Omit --attention flash_attention_2."
            )
        engine = os.getenv(f"STREAMRUA_{args.backend.upper()}_PY")
        return Path(engine or runtime / args.backend / "bin/python"), base
    if args.model not in ("4b", "9b"):
        raise ValueError("Native attention supports --model 4b or 9b only")
    if args.attention == "sdpa":
        return base, base
    flash = Path(os.getenv("STREAMRUA_FLASH_PY") or runtime / "flash/bin/python")
    # Probe module availability without importing Torch or initializing CUDA.
    probe = (
        "from importlib.metadata import version\n"
        "from importlib.util import find_spec\n"
        "for package in ('torch', 'transformers', 'flash_attn', 'flash_attn_2_cuda'):\n"
        "    if find_spec(package) is None: raise SystemExit('missing ' + package)\n"
        "if not version('flash-attn').startswith('2.'): raise SystemExit('expected flash-attn 2.x')"
    )
    try:
        subprocess.run(
            [flash, "-IB", "-c", probe],
            env=child_env(""),
            timeout=30,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        reason = (
            (exc.stderr or "").strip()
            if isinstance(exc, subprocess.CalledProcessError)
            else str(exc)
        )
        raise ValueError(
            f"FlashAttention 2 unavailable in {flash} ({reason}). "
            "Run ./run.sh v04 setup flash or set STREAMRUA_FLASH_PY."
        ) from exc
    return flash, base


def main():
    from . import recall

    home = Path(os.environ["STREAMRUA_NATIVE_HOME"]).resolve()
    runtime = Path(os.environ["STREAMRUA_HOME"]).resolve()
    parser = argparse.ArgumentParser(prog="tools/v04_libero.sh", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = argparse.ArgumentParser(add_help=False)
    p.set_defaults(explicit_motion=True, motion_signatures=True, return_errors=True)
    p.add_argument(
        "--model", choices=["4b", "9b", "27b-sft", "27b-rl", "27b-real"], default="4b"
    )
    p.add_argument(
        "--device",
        required=True,
        help="Idle physical GPU index, or a 2/4-way tensor group, e.g. 2,3",
    )
    p.add_argument(
        "--sam3-device", help="same, cpu, or another idle physical GPU index"
    )
    p.add_argument(
        "--parallel-startup",
        action="store_true",
        help="Load the policy and SAM3 concurrently on separate idle GPUs.",
    )
    p.add_argument("--layout", choices=["stock", "market", "pantry"], default="stock")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument(
        "--attention",
        choices=["sdpa", "flash_attention_2"],
        default="sdpa",
        help="Native 4B/9B attention. Serving backends select their own kernels.",
    )
    p.add_argument(
        "--fp8",
        action="store_true",
        help="Quantize 4B online during vLLM load. Keep the original BF16 files unchanged.",
    )
    p.add_argument(
        "--fused-linear",
        action="store_true",
        help="Use an isolated FLA and causal-conv1d worker for native Qwen3.5 linear attention. Ordinary attention continues to use SDPA.",
    )
    p.add_argument(
        "--backend",
        choices=["cached", "graph", "eager", "vllm", "sglang"],
        default="cached",
    )
    p.add_argument("--lang", choices=["zh", "en"], default="zh")
    p.add_argument(
        "--session-prefix",
        action="store_true",
        help="Reuse exact text and visual prefills across successive tool requests (cached SDPA).",
    )
    p.add_argument(
        "--session-lookup",
        type=int,
        choices=range(2, 9),
        default=0,
        help="Try same-session token lookup with greedy model verification in blocks of this width (cached SDPA).",
    )
    p.add_argument(
        "--host-embeddings",
        action="store_true",
        help="Keep the exact 9B input embedding table in host RAM. Use with --backend cached.",
    )
    p.add_argument(
        "--cancel-on-voice", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument(
        "--return-on-rejection",
        action="store_true",
        help="Stop decoding after an unhandled motion argument refusal in a streamed Python prefix. Preserve raw tokens and send the original error back to the model.",
    )
    p.add_argument(
        "--pause-on-voice",
        action="store_true",
        help="After audible input, suspend the current action between physics steps until ASR returns. No action or simulation time is injected.",
    )
    p.add_argument(
        "--stable-vision",
        action="store_true",
        help="Encode uncached camera images individually on the cached backend to isolate BF16 batch-shape effects.",
    )
    recall.arguments(p)
    p.add_argument(
        "--trace-values",
        action="store_true",
        help="Record public measurement scalars used directly in motion arguments. No feedback to the policy.",
    )
    p.add_argument("--review", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--verify-separation",
        action="store_true",
        help="Ask the model to verify independent support after release. Changes only system text.",
    )
    p.add_argument(
        "--review-camera-only",
        action="store_true",
        help="Omit the last textual tool report only in the separate stop review. Retains user history, instruction, images and proprioception.",
    )
    p.add_argument(
        "--review-motion",
        action="store_true",
        help="Show the independent reviewer a direct frame and hand state from before the latest gripper call.",
    )
    p.add_argument(
        "--review-tokens",
        type=int,
        metavar="N",
        help="Token limit for the separate post-gripper review only (default 32, or 56 with --check-release).",
    )
    p.add_argument(
        "--check-release",
        action="store_true",
        help="Ask the model to inspect contact, support and settling and return its visual feedback",
    )
    p.add_argument(
        "--inspect-result",
        action="store_true",
        help="After a gripper call, continue in the original Python conversation with current camera views instead of a separate stop review.",
    )
    p.add_argument("--alternative-score", type=float, default=0.4)
    p.add_argument("--interpret", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--raster-threads",
        type=int,
        default=4,
        help="OSMesa software raster threads (default 4)",
    )
    cameras = p.add_mutually_exclusive_group()
    cameras.add_argument(
        "--parallel-cameras",
        action="store_true",
        help="Experimental. Draw the wrist in a dedicated OSMesa context with an initial exact-image check.",
    )
    cameras.add_argument(
        "--background-wrist",
        action="store_true",
        help="Experimental. Warm the parallel wrist camera after the native first pair and verify before use.",
    )
    p.add_argument(
        "--sam-frame-cache",
        action="store_true",
        help="Reuse successful text masks for an identical RGB frame, query, camera and instruction. Native measurements still run.",
    )
    p.add_argument(
        "--anticipate-sam",
        action="store_true",
        help="Compute literal text masks from completed measurement lines during generation.",
    )
    p.add_argument("--trigger-mm", type=float, default=10)
    p.add_argument(
        "--require-speed",
        action="store_true",
        default=True,
        help="Explicit speeds on every goto and arc call are mandatory in v0.4. Kept for existing launch commands.",
    )
    p.add_argument(
        "--require-pose",
        action="store_true",
        help="Require complete model-selected poses and grip on every goto, and explicit axes and grip on arcs.",
    )
    p.add_argument("--out", type=Path, default=Path(os.environ["STREAMRUA_RUNS"]))
    p.add_argument("--budget", type=int, default=720)
    p.add_argument("--turns", type=int, default=25)
    p.add_argument("--limit", type=int, default=768)
    p.add_argument(
        "--timeout",
        type=int,
        help="Episode deadline in seconds. Defaults to 900 with CPU SAM3 or 300 with CUDA.",
    )
    run_parser = commands.add_parser("run", parents=[p], help="Paced ASR fixture")
    run_parser.add_argument(
        "--focus",
        action="store_true",
        help="Ask the same model to identify the current item on each spoken edit",
    )
    run_parser.add_argument(
        "--historical-speed-hint",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    run_parser.add_argument("--reverse", action="store_true")
    run_parser.add_argument(
        "--series",
        help="Comma-separated lang:seed:forward|reverse list for one resident policy",
    )
    live = commands.add_parser(
        "live", parents=[p], help="Loopback microphone and text console"
    )
    live.add_argument("--port", type=int, default=0)
    live.add_argument("--idle", type=int, default=120)
    live.set_defaults(
        series=None, reverse=False, focus=False, historical_speed_hint=False
    )
    compare = commands.add_parser(
        "compare", help="Pair two ordered series and compare measured takeover times"
    )
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("target", type=Path)
    compare.add_argument("--physics", action="store_true")
    cameras = commands.add_parser(
        "cameras", help="Export camera observations and exact model input images"
    )
    cameras.add_argument("episode", type=Path)
    cameras.add_argument("target", type=Path)
    verify = commands.add_parser(
        "verify", help="Audit model, speech, tool and physics evidence"
    )
    verify.add_argument("episode", type=Path)
    verify.add_argument("--physics", action="store_true")
    render = commands.add_parser(
        "render", help="Re-simulate every action and render one PNG per control step"
    )
    render.add_argument("episode", type=Path)
    render.add_argument("target", type=Path)
    render.add_argument("--width", type=int, default=1920)
    render.add_argument("--height", type=int, default=1080)
    render.add_argument(
        "--observer",
        choices=("classic", "studio", "cove"),
        default="classic",
        help="Choose the offline spectator camera. Policy cameras never change.",
    )
    cohorts = commands.add_parser(
        "report", help="Re-score completed runs in a separate directory"
    )
    cohorts.add_argument("episodes", type=Path)
    cohorts.add_argument("target", type=Path)
    cohorts.add_argument("--physics", action="store_true")
    args = parser.parse_args()
    if args.command == "compare":
        from .comparison import compare

        check_harness(home)
        result = compare(args.reference, args.candidate, args.target, args.physics)
        print(result)
        return int(not result["matched"])
    if args.command == "cameras":
        from .cameras import export

        check_harness(home)
        print(export(args.episode, args.target))
        return 0
    if args.command == "report":
        from .report import report

        check_harness(home)
        result = report(args.episodes, args.target, args.physics)
        print(result)
        return int(result["verification_errors"] != 0)
    if args.command in {"verify", "render"}:
        import json

        from . import audit, evidence

        check_harness(home)
        if args.command == "verify":
            result = evidence.verify(args.episode)
            if audit.read(args.episode / "config.json")["command"] != "live":
                result["scores"] = audit.analyze(args.episode)
            if args.physics:
                result["physics"] = evidence.replay(args.episode)
        else:
            from .cinema import render

            result = render(
                args.episode, args.target, args.width, args.height, observer=args.observer
            )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if not (
        0 <= args.seed < 2**32
        and 0 <= getattr(args, "port", 0) < 65536
        and 0 < getattr(args, "idle", 1) <= 3600
    ):
        parser.error("Invalid seed, port or idle timeout")
    if args.series and not all(
        re.fullmatch(r"(en|zh):[0-9]{1,8}:(forward|reverse)", item)
        for item in args.series.split(",")
    ):
        parser.error("Expected --series zh:1:forward,en:2:reverse,...")
    if args.observations_only and not args.interpret:
        parser.error("--observations-only requires --interpret")
    args.pose_signatures = args.require_pose
    if args.anticipate_sam and not args.stream:
        parser.error("--anticipate-sam requires --stream")
    if args.anticipate_sam and args.sam_frame_cache:
        parser.error("Choose --sam-frame-cache or --anticipate-sam")
    if args.return_on_rejection and not args.stream:
        parser.error("--return-on-rejection requires --stream")
    if args.raster_threads < 1:
        parser.error("--raster-threads must be positive")
    os.environ["LP_NUM_THREADS"] = str(args.raster_threads)
    args.home = home
    args.visible = os.getenv("STREAMRUA_VISIBLE_DEVICES")
    from ...bench.weights import manifest

    snapshot = manifest(args.model)["huggingface"].split("/")[-1]
    weight_var = (
        "STREAMRUA_WEIGHTS"
        if args.model == "4b"
        else "STREAMRUA_" + args.model.upper().replace("-", "_")
    )
    weights_root = Path(os.getenv("STREAMRUA_MODELS_HOME", runtime))
    args.weights = Path(os.getenv(weight_var, weights_root / snapshot))
    args.checkpoint = Path(os.getenv("SAM3_CHECKPOINT_PATH", home / "sam3/sam3.pt"))
    if args.historical_speed_hint:
        parser.error(
            "v0.4 requires explicit model-selected speeds. Remove --historical-speed-hint. "
            "For historical runs, use the recorded source archive."
        )
    if args.pause_on_voice and not args.cancel_on_voice:
        parser.error("--pause-on-voice requires --cancel-on-voice")
    if args.inspect_result:
        if args.check_release:
            parser.error("Use --inspect-result or --check-release, not both")
        args.review = False
    if args.check_release and not args.review:
        parser.error("--check-release requires --review")
    if args.review_camera_only and not args.review:
        parser.error("--review-camera-only requires a separate --review")
    if args.review_motion and not args.review:
        parser.error("--review-motion requires a separate --review")
    if args.review_tokens is not None:
        if not args.review:
            parser.error("--review-tokens requires a separate --review")
        if args.review_tokens <= 0:
            parser.error("--review-tokens must be positive")
    if args.stable_vision and args.backend != "cached":
        parser.error("--stable-vision requires --backend cached")
    if args.session_prefix and (
        args.backend != "cached" or args.attention != "sdpa" or args.host_embeddings
    ):
        parser.error("--session-prefix requires cached SDPA and on-device embeddings")
    if args.session_lookup and (
        args.backend != "cached" or args.attention != "sdpa" or args.host_embeddings
    ):
        parser.error("--session-lookup requires cached SDPA and on-device embeddings")
    if args.host_embeddings and (args.model != "9b" or args.backend != "cached"):
        parser.error("--host-embeddings requires --model 9b --backend cached")
    if args.sam3_device is None:
        args.sam3_device = "same" if args.model == "4b" else "cpu"
    try:
        args.model_python, args.sam_python = interpreters(args, runtime)
        policy_devices(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.timeout is None:
        args.timeout = 900 if args.sam3_device == "cpu" else 300
    if not (
        0 <= args.alternative_score <= 1
        and 0 < args.trigger_mm < 200
        and 0 < args.limit <= 2048
        and 0 < args.budget <= 4000
        and 0 < args.turns <= 60
        and 1 <= args.timeout <= 3600
    ):
        parser.error("Invalid timing or episode limit")
    check_harness(home)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
