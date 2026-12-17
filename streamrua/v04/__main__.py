"""Simulation only. The historical bench command is independent."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .episode import execute


def main(argv=None):
    p = argparse.ArgumentParser(prog="./run.sh v04", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("run", "live"):
        a = sub.add_parser(
            command,
            help="Paced speech trial"
            if command == "run"
            else "Loopback microphone and text console",
        )
        a.add_argument("scene", choices=("robotwin", "dojo"))
        a.add_argument(
            "--pose6d",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Require explicit roll, pitch and yaw in each MOVE6 command.",
        )
        a.add_argument(
            "--dual-arm",
            action="store_true",
            help="RoboTwin only. Require an explicit arm selector on every MOVE.",
        )
        a.add_argument(
            "--team",
            action="store_true",
            help="Add a spoken follow-up task in the RoboTwin dual-arm trial.",
        )
        a.add_argument("--seed", type=int, default=0)
        a.add_argument("--mode", choices=("stream", "serial"), default="stream")
        a.add_argument("--lang", choices=("zh", "en"), default="zh")
        a.add_argument(
            "--provider", choices=("codex", "chat", "responses", "hf"), default="codex"
        )
        a.add_argument("--model", default="astra")
        a.add_argument(
            "--keep-alive",
            action="store_true",
            help="Reuse a healthy HTTP connection between completed chat or responses turns.",
        )
        a.add_argument(
            "--context",
            choices=("explicit", "session", "steer"),
            default="explicit",
            help="Explicit history, bounded Astra session, or session with reduced edit images and voice preemption",
        )
        a.add_argument(
            "--cancel-at",
            choices=("onset", "final"),
            help="Block old starts while listening. Interrupt inference at acoustic onset or at the ASR final (steer defaults to onset, other modes to final).",
        )
        a.add_argument(
            "--anchor",
            action="store_true",
            help="RoboTwin steer only. Reuse a recent identified observation with live encoders.",
        )
        a.add_argument(
            "--reuse-frame",
            action="store_true",
            help="Avoid retransmitting a known recent image to the same completed thread",
        )
        a.add_argument(
            "--anchor-age",
            type=int,
            choices=(6, 12),
            default=argparse.SUPPRESS,
            help="RoboTwin comparison. Mark the age of the historical image and expire after 6 or 12 seconds. Requires --context steer --anchor --reuse-frame.",
        )
        a.add_argument("--device", default="cpu")
        a.add_argument(
            "--out",
            type=Path,
            default=Path(os.getenv("STREAMRUA_RUNS", "runs")) / "v04",
        )
        a.add_argument("--timeout", type=float, default=120)
        a.add_argument("--budget", type=int, default=2500)
        a.add_argument("--max-views", type=int, default=8)
        a.add_argument("--idle", type=float, default=120)
        if command == "run":
            a.add_argument("--reverse", action="store_true")
            a.add_argument(
                "--natural",
                action="store_true",
                help="Use RoboDojo carry speech without proposed distances.",
            )
            a.add_argument(
                "--clear-release",
                action="store_true",
                help="Use the alternate RoboDojo undo recording asking for full release.",
            )
            a.add_argument(
                "--dojo-brief",
                action="store_true",
                default=argparse.SUPPRESS,
                help="Use short RoboDojo corrections without jaw or viewing instructions",
            )
            a.add_argument(
                "--gentle",
                action="store_true",
                help="RoboTwin speech condition with an explicit request for smooth, slow transport",
            )
            a.add_argument(
                "--brief",
                action="store_true",
                help="Use a shorter user correction in the separate RoboTwin speech condition",
            )
            a.add_argument(
                "--box",
                action="store_true",
                default=argparse.SUPPRESS,
                help="Short RoboTwin correction that explicitly requests placement in the box",
            )
            a.add_argument(
                "--carry",
                action="store_true",
                help="Request additional displacement before undo on RoboDojo",
            )
        else:
            a.add_argument("--port", type=int, default=0)
    args = p.parse_args(argv)
    if args.keep_alive and args.provider not in ("chat", "responses"):
        p.error("--keep-alive applies to chat or responses only")
    if args.dual_arm and args.scene != "robotwin":
        p.error("--dual-arm is specific to RoboTwin")
    if args.team and (not args.dual_arm or args.command != "run"):
        p.error("--team requires run robotwin --dual-arm")
    if args.cancel_at is None:
        args.cancel_at = "onset" if args.context == "steer" else "final"
    if args.context != "explicit" and args.provider != "codex":
        p.error("Only the Astra provider can reuse an ephemeral session")
    if args.anchor and (args.context != "steer" or args.scene != "robotwin"):
        p.error("--anchor requires RoboTwin and --context steer")
    if args.reuse_frame and not args.anchor:
        p.error("--reuse-frame requires --anchor")
    if hasattr(args, "anchor_age") and not args.reuse_frame:
        p.error("--anchor-age requires --context steer --anchor --reuse-frame")
    if getattr(args, "gentle", False) and args.scene != "robotwin":
        p.error("--gentle is specific to the destination task")
    if args.model == "astra":
        args.model = "gpt-6.3-astra"
    if args.provider == "codex" and args.model != "gpt-6.3-astra":
        p.error("The codex simulation adapter is pinned to gpt-6.3-astra")
    if not (
        0 < args.timeout <= 3600
        and 0 < args.idle <= 3600
        and 0 < args.max_views <= 50
        and 1 <= args.budget <= 60000
    ):
        p.error("Invalid time or observation budget")
    if not 0 <= args.seed < 2**32 or not 0 <= getattr(args, "port", 0) <= 65535:
        p.error("Seed or port out of range")
    if getattr(args, "carry", False) and args.scene != "dojo":
        p.error("--carry is specific to the undo task")
    if getattr(args, "natural", False) and not args.carry:
        p.error("--natural requires run dojo --carry")
    if getattr(args, "clear_release", False) and not args.natural:
        p.error("--clear-release requires run dojo --carry --natural")
    if getattr(args, "dojo_brief", False) and (
        args.scene != "dojo" or not args.natural or args.clear_release or args.brief
    ):
        p.error(
            "--dojo-brief requires run dojo --carry --natural without --clear-release or --brief"
        )
    if getattr(args, "brief", False) and args.scene != "robotwin":
        p.error("--brief is specific to the destination task")
    if getattr(args, "box", False) and (
        args.scene != "robotwin" or args.brief or args.dual_arm
    ):
        p.error("--box requires single-arm RoboTwin without --brief")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
