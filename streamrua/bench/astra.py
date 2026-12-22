"""Text and image deltas via the installed, authenticated Codex app server.

No token handling, chat history, project instructions or function invocations.
One ephemeral thread per observation. A turn is pinned to the requested model.
"""

from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import tempfile
import threading
import time
from pathlib import Path


class Astra:
    service_tier = None
    instructions = "You are a visual controller in a simulated robot environment. Output only the requested newline-separated command language. Never use tools. No explanation or markdown."

    def __init__(
        self, model="gpt-6.3-astra", *, timeout=90, scratch=None, effort="low", **kwargs
    ):
        self.model, self.timeout = model, timeout
        self._work = tempfile.TemporaryDirectory(dir=scratch)
        self._queue = queue.Queue()
        self._index = 0
        self.metadata = {"provider": "codex", "model": model, "effort": effort}
        self.turn = {}
        self.process = subprocess.Popen(
            [
                "codex",
                "app-server",
                "--stdio",
                "--disable",
                "shell_tool",
                "--disable",
                "apps",
                "--disable",
                "multi_agent",
                "--disable",
                "browser_use",
                "-c",
                'web_search="disabled"',
                "-c",
                "project_doc_max_bytes=0",
            ],
            cwd=self._work.name,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env={
                k: v
                for k, v in os.environ.items()
                if k
                not in (
                    "CODEX_THREAD_ID",
                    "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
                    "CODEX_TUI_SESSION_ID",
                )
            },
        )
        self.reader = threading.Thread(target=self._listen, daemon=True)
        self.reader.start()
        try:
            self._rpc(
                "initialize",
                {
                    "clientInfo": {
                        "name": "streamrua",
                        "title": "StreamRUA",
                        "version": "0.2.0",
                    }
                },
            )
            self._send({"method": "initialized"})
            listing = self._rpc("model/list", {"limit": 100})
            self.metadata["catalogued"] = any(
                v.get("model") == model or v.get("id") == model for v in listing["data"]
            )
            self._thread = self._start()
        except BaseException:
            self.close()
            raise

    def _listen(self):
        try:
            for data in self.process.stdout:
                self._queue.put(json.loads(data))
        finally:
            self._queue.put(None)

    def _send(self, obj):
        self.process.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def _next(self, timeout):
        item = self._queue.get(timeout=timeout)
        if item is None:
            raise RuntimeError("Codex app server disconnected")
        if "id" in item and "method" in item:
            self._send(
                {
                    "id": item["id"],
                    "error": {"code": -32601, "message": "No tools or approvals"},
                }
            )
            raise RuntimeError("Unexpected server request")
        return item

    def _rpc(self, method, params):
        self._index += 1
        self._send({"id": self._index, "method": method, "params": params})
        end = time.monotonic() + self.timeout
        while time.monotonic() < end:
            try:
                item = self._next(max(0.01, end - time.monotonic()))
            except queue.Empty:
                break
            if item.get("id") == self._index:
                if "error" in item:
                    raise RuntimeError(
                        f"Codex {method} failed: {item['error'].get('message', 'unknown')[:300]}"
                    )
                return item["result"]
        raise TimeoutError(f"Codex {method} timed out")

    def _start(self):
        config = {}
        if self.metadata["effort"] == "none":
            config["config"] = {"model_reasoning_effort": "none"}
        if self.service_tier:
            config["serviceTier"] = self.service_tier
        response = self._rpc(
            "thread/start",
            {
                "ephemeral": True,
                "model": self.model,
                "cwd": self._work.name,
                "sandbox": "read-only",
                "approvalPolicy": "never",
                "baseInstructions": self.instructions,
                **config,
            },
        )
        if response["model"] != self.model:
            raise RuntimeError("Codex model mismatch")
        if self.metadata["effort"] == "none" and response.get("reasoningEffort") != "none":
            raise RuntimeError("Codex did not accept reasoning effort none")
        if self.service_tier and response.get("serviceTier") != self.service_tier:
            raise RuntimeError("Codex did not accept the requested service tier")
        self.metadata.update(
            server_model=response["model"], model_provider=response["modelProvider"]
        )
        return response["thread"]["id"]

    def _inputs(self, prompt, image):
        data = base64.b64encode(image.read_bytes()).decode("ascii")
        return [
            {"type": "text", "text": prompt},
            {"type": "image", "url": "data:image/png;base64," + data},
        ]

    def stream(self, prompt: str, image: Path, cancel: threading.Event):
        thread = self._thread or self._start()
        self._thread = None
        packet = self._rpc(
            "turn/start",
            {
                "threadId": thread,
                "model": self.model,
                "effort": self.metadata["effort"],
                **({"serviceTier": self.service_tier} if self.service_tier else {}),
                "input": self._inputs(prompt, image),
            },
        )
        turn_id = packet["turn"]["id"]
        self.turn = {"thread": thread, "id": turn_id, "status": "running", "deltas": 0}
        deadline = time.monotonic() + self.timeout
        output = ""
        try:
            while not cancel.is_set():
                if time.monotonic() > deadline:
                    raise TimeoutError("Astra generation timed out")
                try:
                    item = self._next(0.05)
                except queue.Empty:
                    continue
                p = item.get("params", {})
                if p.get("threadId") != thread or p.get("turnId", turn_id) != turn_id:
                    continue
                method = item.get("method")
                if method == "item/agentMessage/delta":
                    delta = p["delta"]
                    output += delta
                    self.turn["deltas"] += 1
                    yield delta
                elif method == "item/completed" and p["item"]["type"] == "agentMessage":
                    if output != p["item"]["text"]:
                        raise RuntimeError(
                            "Astra stream did not match completed message"
                        )
                elif method == "item/started" and p["item"]["type"] not in (
                    "userMessage",
                    "agentMessage",
                    "reasoning",
                ):
                    raise RuntimeError("Astra attempted an unsupported action")
                elif method == "turn/completed" and p["turn"]["id"] == turn_id:
                    result = p["turn"]
                    self.turn["status"] = result["status"]
                    if result["status"] != "completed" or not output:
                        message = (result.get("error") or {}).get(
                            "message", "empty or cancelled turn"
                        )
                        raise RuntimeError(f"Astra request failed: {message[:300]}")
                    return
        finally:
            if self.turn["status"] == "running":
                self.turn["status"] = "interrupted"
                self._index += 1
                self._send(
                    {
                        "id": self._index,
                        "method": "turn/interrupt",
                        "params": {"threadId": thread, "turnId": turn_id},
                    }
                )

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.reader.join(timeout=1)
        self.process.stdout.close()
        self._work.cleanup()
