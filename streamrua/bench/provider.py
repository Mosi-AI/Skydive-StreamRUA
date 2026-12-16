"""A single model owner. JSONL stdin handles cancellations even during decode."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path
from queue import Queue

_now = time.monotonic_ns


def provider(kind, model, device, work, timeout):
    if kind == "codex":
        from .astra import Astra

        return Astra(model=model, scratch=work, timeout=timeout)
    if kind in ("responses", "chat"):
        from .sse import SSE

        return SSE(model=model, api=kind, timeout=timeout)
    if kind != "hf":
        raise ValueError("Unknown model provider")
    if device != "cpu":
        from ..devices import allocate

        if not device.isdecimal():
            raise ValueError("Expected a physical GPU number or cpu")
        allowed = os.getenv("STREAMRUA_GPUS")
        if allowed and device not in allowed.split(","):
            raise ValueError("GPU is outside STREAMRUA_GPUS")
        os.environ["STREAMRUA_GPUS"] = device
        cards, _ = allocate(1)
        os.environ["CUDA_VISIBLE_DEVICES"] = cards[0]["uuid"]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from .hf import HF

    if device != "cpu":
        from ..devices import confirm_idle

        confirm_idle(1)
    engine = HF(
        model=model,
        device="cpu" if device == "cpu" else "cuda:0",
        threads=8 if device == "cpu" else 2,
    )
    if device != "cpu":
        engine.metadata["gpu"] = cards[0]["index"]
    return engine


def serve(engine, send):
    jobs = Queue()
    current = {}
    lock = threading.Lock()

    def commands():
        try:
            for row in sys.stdin:
                q = json.loads(row)
                with lock:
                    if q["op"] == "quit":
                        break
                    if q["op"] == "cancel":
                        if q["id"] in current:
                            current[q["id"]].set()
                        continue
                    cancelled = threading.Event()
                    current[q["id"]] = cancelled
                    jobs.put((q, cancelled))
        finally:
            with lock:
                for event in current.values():
                    event.set()
            jobs.put(None)

    reader = threading.Thread(target=commands, daemon=True)
    reader.start()
    send("ready", meta=engine.metadata)
    while (job := jobs.get()) is not None:
        q, cancel = job
        seq = q["id"]
        count = 0
        try:
            began = not cancel.is_set()
            if began:
                send("begin", id=seq)
                for delta in engine.stream(q["prompt"], Path(q["image"]), cancel):
                    if not isinstance(delta, str):
                        raise TypeError("Model deltas must be strings")
                    count += len(delta)
                    if count > 2048:
                        raise ValueError("Unbounded model program")
                    if delta:
                        send("delta", id=seq, text=delta)
            send(
                "finish",
                id=seq,
                cancelled=cancel.is_set(),
                turn=getattr(engine, "turn", {}) if began else {},
            )
        except Exception as exc:  # noqa: BLE001 - return model errors to the session owner
            send(
                "fault",
                id=seq,
                error=f"{type(exc).__name__}: {str(exc)[:500]}",
                cancelled=cancel.is_set(),
            )
        finally:
            with lock:
                current.pop(seq, None)
    reader.join(1)


def main():
    p = argparse.ArgumentParser()
    for key in ("model", "device", "provider", "work"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--timeout", type=float, required=True)
    args = p.parse_args()
    channel = sys.stdout

    def send(event, **data):
        print(
            json.dumps(dict(event=event, at=_now(), **data), allow_nan=False),
            file=channel,
            flush=True,
        )

    with redirect_stdout(sys.stderr):
        engine = provider(
            args.provider, args.model, args.device, args.work, args.timeout
        )
        try:
            serve(engine, send)
        finally:
            engine.close()


if __name__ == "__main__":
    main()
