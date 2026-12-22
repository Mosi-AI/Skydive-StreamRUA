"""One explicit registration or read-only work on an existing episode."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ...bench.recorder import save
from ..ledger import BASE
from ..runtime import Limits, Synth
from .cases import CASES, PLANNER_EFFORTS, prepare


def outside(path, source=None):
    path = path.expanduser().resolve()
    if path.is_relative_to(BASE) or (source and path.is_relative_to(source)):
        raise ValueError("Keep outputs outside the checkout and sealed recording")
    return path


def main():
    p = argparse.ArgumentParser(prog="./run.sh release", description=__doc__)
    op = p.add_subparsers(dest="action", required=True)
    check = op.add_parser(
        "check", help="Offline audio preflight, no policy or simulation"
    )
    check.add_argument("case", choices=CASES, nargs="?")
    run = op.add_parser("run", help="One live trial. Uses models and records failures.")
    run.add_argument("case", choices=CASES)
    run.add_argument(
        "--duration", type=float, default=480, help="Wall seconds after prefill"
    )
    run.add_argument("--monitor", choices=("active", "shadow", "off"), default="active")
    run.add_argument(
        "--planner-effort",
        choices=PLANNER_EFFORTS,
        default="low",
        help="Astra reasoning setting for the whole trial, including final judgments",
    )
    run.add_argument(
        "--standard-luna", action="store_true", help="Disable priority service"
    )
    for field in ("planner", "reviews", "patrols", "repairs", "replies"):
        run.add_argument("--" + field, type=int, help="Optional experiment limit")
    audit = op.add_parser(
        "score", help="Verify the inventory and score without running a policy"
    )
    audit.add_argument("case", choices=CASES)
    audit.add_argument("root", type=Path)
    audit.add_argument(
        "--output", type=Path, help="New report file outside the recording"
    )
    render = op.add_parser("render", help="Replay only, no control or model calls")
    render.add_argument("case", choices=CASES)
    render.add_argument("root", type=Path)
    render.add_argument("--view", default="wide", help="Registered native camera name")
    render.add_argument(
        "--jobs", type=int, default=1, help="Independent offline camera workers"
    )
    render.add_argument("--output", type=Path, required=True)
    edit = op.add_parser(
        "edit", help="Full-length multicamera edit, PCM stems and caption files"
    )
    edit.add_argument("case", choices=CASES)
    edit.add_argument("root", type=Path)
    edit.add_argument("--masters", type=Path, required=True)
    edit.add_argument("--plan", type=Path, required=True)
    edit.add_argument("--report", type=Path, required=True)
    edit.add_argument("--output", type=Path, required=True)
    film = op.add_parser(
        "film", help="Conform a film from six independently scored edits"
    )
    film.add_argument("--plan", type=Path, required=True)
    film.add_argument("--library", type=Path, required=True)
    film.add_argument("--masters", type=Path, required=True)
    film.add_argument("--records", type=Path, required=True)
    film.add_argument("--output", type=Path, required=True)
    index = op.add_parser(
        "inventory", help="Index every sealed attempt and verify its independent report"
    )
    index.add_argument("--records", type=Path, required=True)
    index.add_argument("--reports", type=Path, required=True)
    index.add_argument("--output", type=Path, required=True)
    screen = op.add_parser(
        "screening", help="Build a stand-alone HTML viewer with relative video links"
    )
    screen.add_argument("--library", type=Path, required=True)
    screen.add_argument("--output", type=Path, required=True)
    screen.add_argument("--selection", type=Path, help="Optional list of scored takes in JSON")
    angles = op.add_parser(
        "angles", help="Synchronized browser cameras and silent preview"
    )
    angles.add_argument("--episode", type=Path, required=True)
    angles.add_argument("--masters", type=Path, required=True)
    angles.add_argument("--output", type=Path, required=True)
    angles.add_argument("--start", type=int, required=True, help="First preview frame")
    angles.add_argument(
        "--length", type=int, default=240, help="Preview length in frames"
    )
    args = p.parse_args()
    if args.action == "check":
        with TemporaryDirectory() as tmp, closing(Synth()) as synth:
            for case in (args.case,) if args.case else CASES:
                prepare(case, tmp, synth)
        return
    if args.action == "run":
        from .run import record

        registry = outside(Path(os.environ["V05_REGISTRY"]))
        limits = Limits(
            planner=args.planner,
            reviews=args.reviews,
            patrols=args.patrols,
            repairs=args.repairs,
            replies=args.replies,
        )
        root = record(
            registry,
            args.case,
            duration=args.duration,
            limits=limits,
            monitor=args.monitor,
            fast=not args.standard_luna,
            planner_effort=args.planner_effort,
        )
        print("Recorded. Independent scoring is separate.", root)
        return
    if args.action == "angles":
        from tools.v05.edition import angles

        angles(
            args.episode,
            args.masters,
            outside(args.output, args.episode.resolve()),
            args.start,
            args.length,
        )
        return
    if args.action == "film":
        from tools.v05.film import assemble

        assemble(
            args.plan,
            args.library,
            args.masters,
            args.records,
            outside(args.output, args.records.resolve()),
        )
        return
    if args.action == "inventory":
        from tools.v05.release_manifest import inventory

        records = args.records.resolve(strict=True)
        reports = args.reports.resolve(strict=True)
        inventory(records, reports, outside(outside(args.output, records), reports))
        return
    if args.action == "screening":
        from tools.v05.screening import publish

        publish(args.library, outside(args.output), args.selection)
        return
    root = args.root.resolve(strict=True)
    output = outside(args.output, root) if args.output else None
    if args.action == "render":
        from .media import render_view

        render_view(args.case, root, output, args.view, jobs=args.jobs)
        return
    if args.action == "edit":
        from tools.v05.edition import publish

        publish(args.case, root, args.plan, args.masters, output, args.report)
        return
    from .score import score

    report = score(args.case, root)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        save(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    if not report["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
