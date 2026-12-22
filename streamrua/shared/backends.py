"""Reusable providers for one simulation. No conversations survive an episode."""

from __future__ import annotations

import time

from ..bench.astra import Astra


class Conversation(Astra):
    """Bounded reuse of a single ephemeral, tool-free inference thread.

    A cancelled turn has no trusted completion. Drop its thread and restore the
    next prompt from explicit history. Never carry a cancelled draft forward.
    """

    max_turns = 6
    max_prefix_tokens = None

    def __init__(self, *, reuse, steer=False, **kwargs):
        self.reuse = reuse
        self._seq = None
        self._rounds = 0
        super().__init__(**kwargs)
        self.metadata.update(
            context="steer" if steer else "session" if reuse else "explicit",
            max_turns_per_thread=self.max_turns if reuse else 1,
        )
        if self.max_prefix_tokens is not None:
            self.metadata["max_prefix_tokens"] = self.max_prefix_tokens

    def prepare_request(self, seq, resume_seq):
        # An edit can overtake a completion already delivered to the client.
        # In that case the client sent a full history. Drop the worker's stale
        # thread, even when the cancel packet arrived after the last delta.
        if resume_seq is not None:
            if not (
                self.reuse
                and self._thread
                and self._rounds
                and self._seq == resume_seq == seq - 1
            ):
                raise RuntimeError("No matching completed conversation")
        elif self._seq is not None:
            self._thread = None
            self._rounds = 0
        self._seq = seq
        self._resuming = resume_seq is not None

    def _inputs(self, prompt, image):
        if image is not None:
            return super()._inputs(prompt, image)
        if not self._resuming or self.metadata["context"] != "steer":
            raise ValueError("Text-only steering requires a resumed camera observation")
        return [{"type": "text", "text": prompt}]

    def _next(self, timeout):
        item = super()._next(timeout)
        if item.get("method") == "thread/tokenUsage/updated":
            data = item.get("params") or {}
            if (
                self.turn.get("id")
                and data.get("turnId") == self.turn["id"]
                and data.get("threadId") == self.turn.get("thread")
            ):
                last = (data.get("tokenUsage") or {}).get("last") or {}
                self.turn["usage"] = {
                    key: last[key]
                    for key in (
                        "inputTokens",
                        "cachedInputTokens",
                        "outputTokens",
                        "reasoningOutputTokens",
                        "totalTokens",
                    )
                    if type(last.get(key)) is int and last[key] >= 0
                }
        return item

    def stream(self, prompt, image, cancel):
        before = time.monotonic_ns()
        self.turn = {}
        try:
            yield from super().stream(prompt, image, cancel)
        finally:
            self.turn["image_sent"] = image is not None
            self.turn["elapsed_ns"] = time.monotonic_ns() - before
            self.turn["previous_turns"] = self._rounds
            size = self.turn.get("usage", {}).get("totalTokens")
            fits = self.max_prefix_tokens is None or (
                type(size) is int and 0 < size <= self.max_prefix_tokens
            )
            resume = (
                self.reuse
                and self.turn.get("status") == "completed"
                and not cancel.is_set()
                and self._rounds + 1 < self.max_turns
                and fits
            )
            self.turn["resume"] = resume
            self._thread = self.turn["thread"] if resume else None
            self._rounds = self._rounds + 1 if resume else 0
