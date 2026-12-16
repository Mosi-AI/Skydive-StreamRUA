"""Run the live local RGB-D controller or the four-turn showcase."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# The script provides user messages and observation times only. The online
# agent never receives a target label, a path, a height or an expected score.
TURNS = (
    (146, "换成牛奶。"),
    (406, "先把手里的放回原处。"),
    (409, "还是把最开始要的那盒放进篮子里。"),
)


def arguments(argv):
    parser = argparse.ArgumentParser(
        prog="./run.sh stream",
        description="Run local Fast-RUA-9B-SFT on the LIBERO RGB-D table.",
        epilog="Choose permitted idle cards using STREAMRUA_GPUS. Use ./run.sh preview for recorded examples without a GPU.",
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("live", "demo"),
        default="live",
        help="Open the loopback console (default) or inject four scripted messages.",
    )
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Use local Mandarin ASR from the live microphone or two streamed WAVs in the demo.",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="Loopback port for live mode. Default picks a free port.",
    )
    parser.add_argument(
        "--engine",
        choices=("stream", "history"),
        default="stream",
        help="Reuse a fixed prefix or also reuse identical dialogue prefill within a revision.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Write moves directly after vision and preempt stale decoding at safe boundaries.",
    )
    opts = parser.parse_args(argv)
    if opts.mode == "demo" and opts.port is not None:
        parser.error("Only live mode accepts --port")
    if opts.port is not None and not 0 <= opts.port <= 65535:
        parser.error("Expected a port between 0 and 65535")
    args = [
        "--vision",
        "9b",
        "--actor",
        "9b",
        "--gpus",
        str(opts.gpus),
        "--clock",
        "wall",
        "--engine",
        opts.engine,
        "--strategy",
        "resolved" if opts.fast else "planned",
        "--early-text",
        "--review-every",
        "42",
        "--budget",
        "1100",
    ]
    if opts.fast or opts.mode == "live":
        args.append("--preempt")
    if opts.mode == "live":
        args += ["--port", str(opts.port or 0)]
        if opts.voice:
            args.append("--voice")
    else:
        args.insert(0, "把橙汁放进篮子里。")
        if opts.voice:
            args.append("--voice-demo")
        turns = ((412, TURNS[-1][1]),) if opts.voice else TURNS
        for step, text in turns:
            args += ["--turn", str(step), text]
        for step in ((407, 408) if opts.voice else (404, 405)):
            args += ["--check", str(step)]
    return args


def main():
    args = arguments(sys.argv[1:])
    home = Path(os.environ["STREAMRUA_HOME"])
    model = Path(os.environ.get("STREAMRUA_9B", home / "Fast-RUA-9B-SFT"))
    python = home / "sim/bin/python"
    for kind in ["sim", "model"] + (
        ["voice"] if "--voice" in args or "--voice-demo" in args else []
    ):
        if not (home / kind / "bin/python").is_file():
            raise SystemExit(f"Missing {kind} environment. Run ./run.sh setup {kind}")
    if not (model / "config.json").is_file():
        raise SystemExit(
            "Missing local Fast-RUA-9B-SFT. Run python3 experiments/models/download.py 9b --download "
            "or set STREAMRUA_9B to the checkpoint directory."
        )
    os.environ.setdefault("STREAMRUA_FUSED_DELTA", "on")
    print(
        "Fast-RUA-9B-SFT · local inference · RGB-D · LIBERO / MuJoCo · 20 Hz",
        flush=True,
    )
    os.execv(python, [str(python), "-Bu", "-m", "streamrua.camera", *args])


if __name__ == "__main__":
    main()
