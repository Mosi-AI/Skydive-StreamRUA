"""Single-flight Fast-RUA API replica with the same decoder as native LIBERO.

The HTTP process is CPU-only. Each worker owns a private socket and a single
thread for the complete lifetime of its model and CUDA graph. It cannot see
a simulator or execute any Python received from the model.
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
from concurrent.futures import ThreadPoolExecutor
from time import monotonic_ns

from ..bench.weights import canonical
from .accelerated import finish_chat, preferences
from .tool_deltas import Arguments


def select(model_id, backend, tuning):
    aliases = {canonical(k): k for k in ("4b", "9b")}
    alias = aliases.get(canonical(model_id))
    if (
        not alias
        or backend != "transformers"
        or tuning.get("ngram")
        or tuning.get("fraction") is not None
        or tuning.get("capacity") != 1
        or len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1
    ):
        raise ValueError("Expected one native 4B or 9B Transformers replica")
    context = tuning.get("context", 16384 if alias == "9b" else 24576)
    if not 1024 <= context <= 24576:
        raise ValueError("Unsupported context capacity")
    mode = "eager"
    if tuning["graph"]:
        mode = "graph" if tuning["cold"] else "cached"
    return alias, context, mode


class TransformersAPI:
    def __init__(self, *, model_id, weights, backend, tuning):
        from .libero.policy import Engine

        alias, context, mode = select(model_id, backend, tuning)
        preferences()
        self.thread = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="native-model"
        )
        try:
            self.policy = self.thread.submit(Engine, alias, weights, mode).result()
            self.policy.context = context
            self.meta = {
                **self.policy.meta,
                "backend": backend,
                "tensor_parallel": 1,
                "context": context,
                "graph": mode != "eager",
                "prefix_cache": mode == "cached",
                "decoder": mode,
            }
        except BaseException:
            self.thread.shutdown()
            raise

    def close(self):
        self.thread.shutdown()
        self.policy = None

    async def warmup(self):
        """Use only a neutral prompt and, for the second run, a gray image."""
        from PIL import Image

        picture = io.BytesIO()
        Image.new("RGB", (448, 448), "#808080").save(picture, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(picture.getvalue()).decode()
        records = []
        for count in (0, 1):
            parts = [{"type": "image_url", "image_url": {"url": url}}] if count else []
            parts.append({"type": "text", "text": "Readiness check."})
            request = {
                "messages": [{"role": "user", "content": parts}],
                "tools": [],
                "limit": 4,
                "stream": False,
            }
            begin = monotonic_ns()
            output = await asyncio.get_running_loop().run_in_executor(
                self.thread, self.policy.reply, request, asyncio.Event(), lambda _: None
            )
            if not output["ids"] or output["report"].get("fallback"):
                raise RuntimeError("Native decoder warmup failed")
            records.append(
                {
                    "images": count,
                    "tokens": len(output["ids"]),
                    "elapsed_ms": round((monotonic_ns() - begin) / 1e6, 3),
                }
            )
        self.meta["warmup"] = records

    async def reply(self, request, stop, send):
        """Return whole tools by default. Argument previews never execute."""
        limit = request["limit"]
        if type(limit) is not int or not 1 <= limit <= 2048:
            raise ValueError("Invalid token budget")
        loop = asyncio.get_running_loop()
        messages = asyncio.Queue()
        observed = []
        emitted = ""
        preview = Arguments() if request.get("tool_deltas") else None

        def token(packet):
            nonlocal emitted
            if packet["kind"] != "token":
                raise ValueError("Unexpected native event")
            current = packet["token"]
            observed.append(current)
            if current in self.policy.stops or stop.is_set():
                return
            if request["tools"] and preview is None:
                return
            # A Unicode codepoint may span several byte-level tokens.
            text = self.policy.processor.tokenizer.decode(
                observed, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ).rstrip("\ufffd")
            if preview is not None:
                part = preview.update(text)
                if part:
                    loop.call_soon_threadsafe(
                        messages.put_nowait, {"kind": "argument", "part": part}
                    )
                return
            if not text.startswith(emitted):
                raise ValueError("Non-monotone token decoding")
            delta = text[len(emitted) :]
            if delta:
                loop.call_soon_threadsafe(
                    messages.put_nowait, {"kind": "delta", "content": delta}
                )
                emitted = text

        def decode():
            try:
                # The local Python-prefix channel must never reach a chat client.
                return self.policy.reply(
                    {
                        "messages": request["messages"],
                        "tools": request["tools"],
                        "limit": limit,
                        "stream": False,
                    },
                    stop,
                    token,
                )
            finally:
                loop.call_soon_threadsafe(messages.put_nowait, None)

        future = loop.run_in_executor(self.thread, decode)
        try:
            while (delta := await messages.get()) is not None:
                if not stop.is_set():
                    await send(delta)
        except BaseException:
            stop.set()
            raise
        finally:
            # A later request must never overlap this replica's mutable cache.
            output = await asyncio.shield(future)
        if output["ids"] != observed:
            raise ValueError("Observer disagrees with final native token sequence")
        if output["report"].get("fallback"):
            raise RuntimeError("CUDA graph disabled in model worker")
        finish = "stop" if output["complete"] else "length"
        if preview and preview.emitted and not output["complete"] and not stop.is_set():
            raise ValueError("Incomplete streamed tool call")
        return await finish_chat(
            request,
            output["raw"],
            emitted,
            output["complete"] and not stop.is_set(),
            finish,
            output["report"]["prompt_tokens"],
            len(observed),
            stop,
            send,
        )
