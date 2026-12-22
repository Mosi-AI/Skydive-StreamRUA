"""Start exactly one conversation. All replays and audits are read-only."""

from __future__ import annotations

import importlib
import os
from contextlib import ExitStack, closing
from pathlib import Path

from ..bench.recorder import save
from . import png
from .catalog import DEMOS, check_audio
from .evidence import Log
from .hearing import Listener
from .ledger import attempt
from .model import MODEL, CameraThread, Inference
from .pipeline import Pipeline


def record(registry: Path, key: str, *, api_base=None, model=None):
    fixture = DEMOS[key]
    scene = fixture.scene
    adapter = importlib.import_module(f"streamrua.v05.{scene}.showcase")
    factory = CameraThread
    if api_base:
        from .chat import backend

        if not model:
            raise ValueError("--api-base requires an explicit --model")
        factory = backend(api_base)
    if scene == "dojo" and not os.getenv("STREAMRUA_V05_ISAAC_SOCKET"):
        raise RuntimeError("Set STREAMRUA_V05_ISAAC_SOCKET for your isolated worker")
    check_audio(key)
    options = {
        "mode": "stream",
        "task": key,
        "showcase": True,
        "model": model or MODEL,
        "provider": "chat" if api_base else "codex",
    }
    with attempt(registry, scene, options) as root, ExitStack() as stack:
        log = stack.enter_context(closing(Log(root)))
        mic = stack.enter_context(closing(Listener(root, factory=fixture.recognizer)))
        policy = stack.enter_context(
            closing(Inference(root, factory, model=model or MODEL))
        )
        env = stack.enter_context(closing(adapter.create(root, key)))
        view = stack.enter_context(closing(adapter.camera(root)))
        info = dict(env.info, task_id=key, demo=key)
        save(
            root / "meta.json",
            {
                "scene": scene,
                "mode": "stream",
                "info": info,
                "png": png.backend.__name__,
            },
        )
        Pipeline(
            root, scene, env, policy, mic, log, view, clips=fixture.clips, max_replies=9
        ).loop()
    return root
