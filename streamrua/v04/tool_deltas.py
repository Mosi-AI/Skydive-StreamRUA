"""Optional SSE argument previews for the first native Python tool call.

A draft is display-only. Its JSON string stays open until the complete model
reply has been parsed as a declared tool call. No Python code is evaluated.
"""

from __future__ import annotations

import json
import re
from uuid import uuid4

from ..bench.api_payload import InvalidRequest

_HEADER = re.compile(r"\s*<tool_call>\s*<function=python>\s*<parameter=code>")
_CLOSE = "</parameter>"
OPTION = "X-StreamRUA-Tool-Deltas"


def requested(headers, spec, streaming, *, legacy=False):
    value = headers.get(OPTION)
    if value is None or value == "0":
        return False
    if (
        value != "1"
        or legacy
        or not streaming
        or not any(t["function"]["name"] == "python" for t in spec["tools"])
    ):
        raise InvalidRequest("Expected a streaming native Python tool request")
    return True


class Arguments:
    """Convert cumulative Qwen text to stable JSON fragments.

    For alternate serializations, preambles, or finish tools the existing
    whole-envelope path remains in effect. Hold back an ambiguous newline
    and any trailing prefix of the closing XML tag across token boundaries.
    """

    def __init__(self):
        self.emitted = ""

    def update(self, raw):
        match = _HEADER.match(raw)
        if match is None:
            if self.emitted:
                raise ValueError("Changed tool envelope")
            return ""
        body = raw[match.end() :].removeprefix("\n").rstrip("\ufffd")
        code, closed, _ = body.partition(_CLOSE)
        if not closed:
            marker = code.rfind("<")
            if marker >= 0 and _CLOSE.startswith(code[marker:]):
                code = code[:marker]
        code = code.removesuffix("\n")
        if not code and not self.emitted:
            return ""
        fragment = json.dumps({"code": code}, ensure_ascii=False)[:-2]
        if not fragment.startswith(self.emitted):
            raise ValueError("Unstable tool arguments")
        part = fragment[len(self.emitted) :]
        self.emitted = fragment
        return part


class ToolStream:
    """Track the one in-progress SSE call and match it to the worker's result."""

    def __init__(self):
        self.ident = "call_" + uuid4().hex
        self.prefix = ""

    def delta(self, part):
        if not isinstance(part, str) or not part:
            raise InvalidRequest("Invalid argument delta", 502)
        item = {"index": 0, "function": {"arguments": part}}
        if not self.prefix:
            item.update(id=self.ident, type="function")
            item["function"]["name"] = "python"
        self.prefix += part
        return {"tool_calls": [item]}

    def finish(self, message, reason):
        calls = message.get("tool_calls") or []
        complete = [dict(call, index=i) for i, call in enumerate(calls)]
        if self.prefix:
            fn = calls[0]["function"] if calls else None
            if (
                reason != "tool_calls"
                or message.get("content")
                or not fn
                or fn["name"] != "python"
                or not fn["arguments"].startswith(self.prefix)
            ):
                raise InvalidRequest("Unconfirmed tool arguments", 502)
            tail = fn["arguments"][len(self.prefix) :]
            if not tail:
                raise InvalidRequest("Missing tool terminator", 502)
            complete[0] = {"index": 0, "function": {"arguments": tail}}
        return {"tool_calls": complete} if complete else None
