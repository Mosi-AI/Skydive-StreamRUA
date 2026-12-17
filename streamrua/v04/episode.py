"""Append-only episode directories, originals and independent post-run evidence."""

from __future__ import annotations

import importlib
import json
import tarfile
import traceback
from contextlib import ExitStack, closing
from pathlib import Path

from ..bench.client import Client
from ..bench.recorder import Writer, hashes, new_dir, save
from .session import Session


def read_rows(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(row) for row in f]


def load_backend(name):
    if name not in ("robotwin", "dojo"):
        raise ValueError("Unknown simulated environment")
    return importlib.import_module("." + name, __package__)


def archive(root):
    base = Path(__file__).resolve().parents[2]
    paths = {
        base / "run.sh",
        *(base / "tools").glob("*.sh"),
        *(base / "tools").glob("v04*.py"),
        *(base / "tools/v04").glob("*"),
        *(base / "streamrua").rglob("*.py"),
        *(base / "streamrua").rglob("*.html"),
        *(base / "streamrua/bench/manifests").glob("*.json"),
        *(base / "docs/v04/speech").rglob("*.wav"),
        *(base / "docs/v04/speech").glob("*.json"),
        *(base / "docs/v04/plain").glob("*/*.wav"),
        *(base / "docs/v04/plain").glob("manifest.json"),
        *(base / "docs/v04/dojo-brief").glob("*/*.wav"),
        *(base / "docs/v04/dojo-brief").glob("manifest.json"),
    }

    def scrub(info):
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    with tarfile.open(root / "source.tar.gz", "x:gz") as out:
        for path in sorted(paths):
            if path.is_file() and not path.is_symlink():
                out.add(
                    path, arcname=path.relative_to(base), recursive=False, filter=scrub
                )


def evaluate(root, config):
    events = read_rows(root / "events.jsonl")
    steps = read_rows(root / "steps.jsonl")
    result = {"passed": None}
    if config["command"] == "run":
        options = {"carry": config["carry"]} if config["scene"] == "dojo" else {}
        if config.get("pose6d"):
            options["pose6d"] = True
        if config.get("dual_arm"):
            if config["scene"] != "robotwin":
                raise ValueError("Invalid dual-arm recording")
            options["dual_arm"] = True
            if config.get("team"):
                options["team"] = True
        result = load_backend(config["scene"]).evaluate(
            steps, events, config["reverse"], **options
        )
    return result


def execute(args):
    root = new_dir(args.out, f"{args.scene}-{args.lang}-{args.mode}")
    print("Episode", root, flush=True)
    config = {k: v for k, v in vars(args).items() if k != "out"}
    save(root / "config.json", {**config, "schema": "v04.numeric.1"})
    archive(root)
    result = {"passed": False}
    session = None
    try:
        with ExitStack() as stack:
            options = {"dual_arm": True} if config.get("dual_arm") else {}
            if config.get("pose6d"):
                options["pose6d"] = True
            if config.get("team"):
                options["team"] = True
            env = stack.enter_context(
                closing(load_backend(args.scene).create(args.seed, root, **options))
            )
            if config.get("pose6d"):
                from .pose6 import types_for

                _, program = types_for(config, env.info)
                if getattr(env, "program", None) is not program:
                    raise ValueError(
                        "Simulator did not install the selected pose protocol"
                    )
            save(root / "environment.json", env.info)
            provider = (
                "v04-" + args.context if args.provider == "codex" else args.provider
            )
            if getattr(args, "keep_alive", False):
                provider = "v04-" + args.provider
            model = stack.enter_context(
                closing(Client(provider, args.model, args.device, root, args.timeout))
            )
            save(root / "model.json", model.meta)
            writer_factory = getattr(env, "writer", Writer)
            if writer_factory is not Writer and args.command == "live":
                raise ValueError("Live control requires the active camera writer")
            writer = stack.enter_context(closing(writer_factory(root)))
            session = Session(env, model, writer, args)
            try:
                session.run()
                writer.event("completed", step=env.step)
            except BaseException as exc:
                writer.event("abort", step=env.step, reason=str(exc))
                raise
        result = evaluate(root, config)
    except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 - preserve failed physics attempts
        result = {"passed": False, "error": f"{type(error).__name__}: {error}"}
        with (root / "failure.log").open("x") as f:
            traceback.print_exc(file=f)
        traceback.print_exc()
    finally:
        if session:
            for seq, parts in session.output.items():
                folder = root / f"q{seq:03d}"
                folder.mkdir(exist_ok=True)
                with (folder / "output.txt").open("x", encoding="utf8") as f:
                    f.write("".join(parts))
        save(root / "summary.json", result)
        hashes(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Episode", root)
    return int(result.get("passed") is False)
