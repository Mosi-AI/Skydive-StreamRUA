"""Overlap SAM3 text segmentation with generation of the rest of a Python cell.

This adapter cannot observe the simulator, call robot tools, inspect future
utterances or execute code. It only sees already captured RGB arrays and an
append-only prefix from the current model query. The original DepthScene
still decides if and when to segment, measure and return a result.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from threading import Lock
from time import monotonic_ns as now

OPEN = "<tool_call>\n<function=python>\n<parameter=code>\n"


def literal_prompt(raw):
    """Recognize a complete, direct text measurement line. Never evaluate an AST."""
    start = raw.find(OPEN)
    if (
        start < 0
        or len(raw) > 4096
        or raw.find("<tool_call>") != start
        or "<think>" in raw[:start]
        or not raw.endswith("\n")
    ):
        return None
    source = raw[start + len(OPEN) :]
    if (
        "robot.measure(" not in source
        or any(ch in source for ch in (";", "\\", "\r", "</", "<parameter", "<tool"))
        or "robot.measure(" not in source.split("\n")[-2]
    ):
        return None
    try:
        body = ast.parse(source).body
    except (ValueError, RecursionError, SyntaxError):
        return None
    if not body or body[-1].lineno != source.count("\n"):
        return None
    for statement in body:
        if (
            not isinstance(statement, (ast.Assign, ast.Expr))
            or statement.lineno != statement.end_lineno
            or isinstance(statement, ast.Assign)
            and (
                len(statement.targets) != 1
                or not isinstance(statement.targets[0], ast.Name)
                or statement.targets[0].id in {"robot", "print"}
            )
        ):
            return None
        call = statement.value
        if not isinstance(call, ast.Call) or call.keywords or len(call.args) != 1:
            return None
        target = call.args[0]
        if isinstance(call.func, ast.Name) and call.func.id == "print":
            if isinstance(target, ast.Name) or (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "robot"
                and target.attr == "task"
            ):
                if statement is body[-1]:
                    return None
                continue
            if (
                not isinstance(target, ast.Call)
                or target.keywords
                or len(target.args) != 1
            ):
                return None
            call = target
            target = call.args[0]
        if not (
            isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "robot"
            and call.func.attr == "measure"
            and isinstance(target, ast.Constant)
            and isinstance(target.value, str)
            and 0 < len(target.value) <= 96
            and target.value.strip() == target.value
            and target.value.isprintable()
        ):
            return None
    return target.value


def rgb_key(image):
    return (sha256(image.tobytes()).hexdigest(), tuple(image.shape), str(image.dtype))


class Anticipation:
    """A single-use cache in front of one thread-safe native SAM3 client.

    DepthScene can request its two cameras concurrently. Entries are only
    consumed by an authorized measurement in the same turn, query and step.
    """

    def __init__(self, client, event, *, score, masks):
        self.client = client
        self.event = event
        self.options = {"min_score": score, "max_masks": masks}
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sam-ahead")
        self.entries = {}
        self.scope = None
        self.lock = Lock()

    def __getattr__(self, name):
        return getattr(self.client, name)

    def offer(self, raw, owner, seq, step, tokens, images):
        text = literal_prompt(raw)
        if not text or not images or len(images) > 2:
            return
        prompt = dict(self.options, text=text)
        source = {
            "owner": owner,
            "seq": seq,
            "step": step,
            "tokens": tokens,
            "line": raw.split("\n")[-2],
            "prefix_chars": len(raw),
            "prefix_sha256": sha256(raw.encode()).hexdigest(),
            "prompt": prompt,
        }
        for cam, image in images.items():
            digest = rgb_key(image)
            key = owner, seq, step, digest, text
            with self.lock:
                if len(self.entries) >= 4 or key in self.entries:
                    continue
                meta = dict(source, cam=cam, rgb_sha256=digest[0])
                self.event({"kind": "mask_submit", **meta})
                future = self.pool.submit(self._compute, image.copy(), prompt)
                self.entries[key] = (future, meta)

    def _compute(self, image, prompt):
        start = now()
        value = self.client.segment(image, **prompt)
        return start, now(), value

    @contextmanager
    def measure(self, owner, seq, step, index):
        with self.lock:
            self.scope = (owner, seq, step, index)
        try:
            yield
        finally:
            with self.lock:
                self.scope = None

    def segment(self, image, **prompt):
        text = prompt.get("text")
        item = None
        if isinstance(text, str) and prompt == dict(self.options, text=text):
            digest = rgb_key(image)
            with self.lock:
                if self.scope:
                    owner, seq, step, index = self.scope
                    item = self.entries.pop((owner, seq, step, digest, text), None)
        if item:
            future, meta = item
            waiting = now()
            try:
                start, end, result = future.result()
            except Exception as exc:  # noqa: BLE001 - retry through the native path
                self.event(
                    {
                        "kind": "mask_miss",
                        **meta,
                        "index": index,
                        "reason": type(exc).__name__,
                    }
                )
            else:
                self.event(
                    {
                        "kind": "mask_used",
                        **meta,
                        "index": index,
                        "wait_ns": now() - waiting,
                        "started_ns": start,
                        "finished_ns": end,
                        "found": len(result),
                    }
                )
                return result
        return self.client.segment(image, **prompt)

    def discard(self, reason):
        with self.lock:
            pending, self.entries = self.entries, {}
            self.scope = None
        for future, meta in pending.values():
            cancelled = future.cancel()
            self.event(
                {
                    "kind": "mask_discard",
                    **meta,
                    "reason": reason,
                    "cancelled_before_start": cancelled,
                }
            )

    def stop(self):
        self.discard("close")
        self.pool.shutdown(wait=True, cancel_futures=True)
