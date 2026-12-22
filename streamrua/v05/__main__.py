"""Execute one registered session, or inspect read-only evidence."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

from . import SCENES
from .catalog import DEMOS, check_audio
from .ledger import BASE, attempt, handoff_limit, limit
from .libero.handoff import KEY as HANDOFF


def main():
    p = argparse.ArgumentParser(prog="./run.sh", description=__doc__)
    sub = p.add_subparsers(required=True, dest="op")
    budget = sub.add_parser("budget")
    budget.add_argument("--demos", action="store_true", help="Only named demos")
    check = sub.add_parser("check", help="Verify speech locally, no simulation")
    check.add_argument("key", choices=(*DEMOS, HANDOFF))
    demo = sub.add_parser("demo", help="One attempt, including on failure")
    demo.add_argument("key", choices=(*DEMOS, HANDOFF))
    demo.add_argument("--model")
    demo.add_argument("--api-base", help="Chat Completions base, including /v1")
    case = demo.add_argument_group("LIBERO handoff only")
    case.add_argument("--commit", choices=("line", "turn"))
    case.add_argument(
        "--uncapped",
        action="store_true",
        help="One authorized handoff continuation without model request quotas",
    )
    case.add_argument("--monitor", choices=("active", "shadow", "off"))
    case.add_argument(
        "--jev",
        choices=("off", "shadow", "active"),
        help="Jev early queue authority and local vision. Speech interpretation always uses local Jev.",
    )
    case.add_argument(
        "--semantic",
        choices=("off", "shadow", "active"),
        help="Periodic visual supervision with the enabled providers, default active",
    )
    case.add_argument("--audio", choices=("speaker", "record"))
    case.add_argument(
        "--reply",
        choices=("luna", "off"),
        help="Independent text-only reply model, six calls by default. Default luna.",
    )
    case.add_argument(
        "--reply-gate",
        choices=("jev", "off"),
        help="Jev filters unsolicited waits and checks early contact drafts. Default jev.",
    )
    case.add_argument(
        "--luna-fast", action="store_true", help="Use priority only for Luna calls"
    )
    launch = sub.add_parser("run")
    launch.add_argument("scene", choices=SCENES)
    policy = launch.add_mutually_exclusive_group()
    policy.add_argument("--serial", action="store_true")
    policy.add_argument(
        "--breakfast",
        action="store_true",
        help="One continuous spoken LIBERO breakfast session",
    )
    policy.add_argument(
        "--flow",
        action="store_true",
        help="LIBERO only. Continuous RGB-D, NEXT and motion blending.",
    )
    verify = sub.add_parser("audit")
    verify.add_argument("scene", choices=SCENES)
    verify.add_argument("directory", type=Path)
    opts = p.parse_args()
    registry = Path(os.environ.get("V05_REGISTRY", BASE.parent / "runs"))
    if opts.op == "budget" and not opts.demos:
        for scene in SCENES:
            cap = limit(registry, scene)
            used = [
                str(i)
                for i in range(1, cap + 1)
                if (registry / scene / f"attempt-{i}").exists()
            ]
            print(f"{scene:<10} {len(used)}/{cap}", " ".join(used))
        from .ledger import CAP

        used = sorted((registry / "breakfast/libero").glob("attempt-*"))
        print(f"libero/breakfast {len(used)}/{CAP}")
    if opts.op == "budget":
        if opts.demos:
            print("Recording directory", registry / "showcase")
        for key in (*DEMOS, HANDOFF):
            parent = registry / "showcase"
            used = int((parent / key).exists())
            cap = 1
            if key == HANDOFF:
                used += sum(
                    p.is_dir() and p.name.removeprefix(key + "-").isdigit()
                    for p in parent.glob(key + "-*")
                )
                cap = max(used, handoff_limit(parent))
            print(f"showcase/{key:<9} {used}/{cap}")
        return
    if opts.op == "check":
        if opts.key == HANDOFF:
            from .libero.handoff.speech import check

            check()
            return
        check_audio(opts.key, decode=True)
        return
    if opts.op == "demo":
        if opts.key == HANDOFF:
            if opts.api_base or opts.model:
                p.error("handoff pins the planner and supervisor")
            from .libero.handoff.runtime import record

            directory = record(
                registry,
                commit=opts.commit or "line",
                monitor=opts.monitor or "active",
                audio=opts.audio or "speaker",
                luna_fast=opts.luna_fast,
                jev=opts.jev or "active",
                reply=opts.reply or "luna",
                reply_gate=opts.reply_gate or "jev",
                semantic=opts.semantic or "active",
                uncapped=opts.uncapped,
            )
            print("Recorded", directory)
            return
        if (
            opts.commit
            or opts.monitor
            or opts.audio
            or opts.luna_fast
            or opts.jev
            or opts.semantic
            or opts.reply
            or opts.reply_gate
            or opts.uncapped
        ):
            p.error(
                "--commit, --monitor, --jev, --semantic, --audio, --reply, --reply-gate, --luna-fast and --uncapped are exclusive to handoff"
            )
        from .showcase import record

        directory = record(registry, opts.key, api_base=opts.api_base, model=opts.model)
        print("Recorded", directory)
        return
    if opts.op == "run":
        from .session import run

        if opts.breakfast:
            if opts.scene != "libero":
                p.error("--breakfast is only available for LIBERO")
            from .libero.breakfast.runtime import record

            with attempt(
                registry / "breakfast",
                "libero",
                {"mode": "stream", "task": "breakfast"},
            ) as root:
                record(root)
            print("Recorded", root)
            return

        if opts.flow:
            if opts.scene != "libero":
                p.error("--flow is only available for the LIBERO moving tray")
            from .libero import flow

            with attempt(registry, "libero", {"mode": "stream", "flow": True}) as root:
                run(
                    root,
                    "libero",
                    flow,
                    mode="stream",
                    session_type=flow.FlowSession,
                    camera_type=flow.FlowCamera,
                )
            print("Recorded", root)
            return

        adapter = importlib.import_module(f"streamrua.v05.{opts.scene}.adapter")
        mode = "serial" if opts.serial else "stream"
        with attempt(registry, opts.scene, {"mode": mode}) as root:
            run(root, opts.scene, adapter, mode=mode)
        print("Recorded", root)
        return
    from .audit import verify_run

    ticket = json.loads((opts.directory / "ticket.json").read_text())
    if ticket["scene"] != opts.scene:
        p.error("The selected scene differs from the recording")
    if ticket["settings"].get("task") == HANDOFF:
        from .libero.handoff.audit import inspect_take

        result = inspect_take(opts.directory)
    elif ticket["settings"].get("showcase"):
        from .provenance import inspect_take

        result = inspect_take(opts.directory)
    elif opts.scene == "libero" and ticket["settings"].get("task") == "breakfast":
        from .libero.breakfast.audit import inspect_take

        result = inspect_take(opts.directory)
    else:
        score = importlib.import_module(f"streamrua.v05.{opts.scene}.score")
        result = verify_run(opts.directory, opts.scene, score.evaluate)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
