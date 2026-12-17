"""Isolate dependencies and owned model resources from the physics loop."""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class Client:
    def __init__(self, provider, model, device, root, timeout, startup=600):
        binary = (
            os.environ.get(
                "STREAMRUA_BENCH_HF_PY", os.environ.get("STREAMRUA_MODEL_PY", "python3")
            )
            if provider == "hf"
            else "python3"
        )
        self.log = (root / "provider.log").open("xb")
        self.items = queue.Queue()
        self._sender = ThreadPoolExecutor(1, thread_name_prefix="dispatch")
        self.inflight = []
        env = os.environ.copy()
        # Simulation launchers can change the driver path and hide all cards.
        for var in ("CUDA_VISIBLE_DEVICES", "PYTHONPATH", "LD_LIBRARY_PATH"):
            prior = env.get("STREAMRUA_ORIGINAL_" + var)
            if prior is not None:
                if prior == "__unset__":
                    env.pop(var, None)
                else:
                    env[var] = prior
        env.update(PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1")
        try:
            self.process = subprocess.Popen(
                [
                    binary,
                    "-Bu",
                    "-m",
                    "streamrua.bench.provider",
                    "--provider",
                    provider,
                    "--model",
                    model,
                    "--device",
                    device,
                    "--work",
                    str(root),
                    "--timeout",
                    str(timeout),
                ],
                stdout=subprocess.PIPE,
                stdin=subprocess.PIPE,
                stderr=self.log,
                env=env,
                text=True,
                encoding="utf-8",
                bufsize=1,
                start_new_session=True,
                cwd=Path(__file__).resolve().parents[2],
            )
        except BaseException:
            self.log.close()
            raise
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            hello = self.items.get(timeout=startup)
            if hello["event"] != "ready":
                raise RuntimeError(
                    f"Failed to load {provider}/{model}. See {root}/provider.log"
                )
            self.meta = hello["meta"]
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            for row in self.process.stdout:
                evt = json.loads(row)
                evt["received"] = time.monotonic_ns()
                self.items.put(evt)
        finally:
            self.items.put({"event": "disconnect"})

    def submit(self, seq, prompt, path, *, resume_seq=None):
        def deliver():
            opts = {"resume_seq": resume_seq} if resume_seq is not None else {}
            self._write("infer", id=seq, prompt=prompt, image=path.result(), **opts)

        self.inflight.append(self._sender.submit(deliver))

    def send(self, op, **fields):
        # Serialize sends, including cancel, with the corresponding input image.
        self.inflight.append(self._sender.submit(self._write, op, **fields))

    def _write(self, op, **fields):
        self.process.stdin.write(json.dumps(dict(op=op, **fields)) + "\n")
        self.process.stdin.flush()

    def poll(self):
        while self.inflight and self.inflight[0].done():
            self.inflight.pop(0).result()
        while True:
            try:
                item = self.items.get_nowait()
            except queue.Empty:
                return
            if item["event"] == "disconnect":
                raise RuntimeError("Model worker exited, see provider.log")
            yield item

    def close(self):
        self._sender.shutdown(wait=True)
        try:
            if self.process.poll() is None:
                self._write("quit")
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        try:
            self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            # Only this child's private process group, including its app server.
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.process.pid, sig)
                    self.process.wait(timeout=3)
                    break
                except ProcessLookupError:
                    break
                except subprocess.TimeoutExpired:
                    continue
        self.reader.join(1)
        self.process.stdout.close()
        self.log.close()
