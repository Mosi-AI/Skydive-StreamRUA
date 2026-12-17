"""Offline Chat Completions payloads for the accelerated loopback gateway.

Only inert content and validated inline camera images cross into the model
worker. Tools describe an output protocol. This service never executes them.
"""

from __future__ import annotations

import base64
import json
import re

from ..bench import MAX_COMPLETION_TOKENS
from ..bench.api_payload import InvalidRequest, _image, _number, _object, parse_chat
from .libero.transport import _checked_call

MAX_BYTES = 16 << 20
_NAMES = {"python": {"code"}, "finish": {"status", "summary"}}
_OPTIONS = {
    "model",
    "messages",
    "tools",
    "tool_choice",
    "stream",
    "stream_options",
    "temperature",
    "n",
    "store",
    "max_tokens",
    "max_completion_tokens",
}


def revision(headers):
    """Versioning is optional. Accept only a complete monotonic revision key."""
    if hasattr(headers, "getall") and any(
        len(headers.getall(k, [])) > 1
        for k in ("X-StreamRUA-Session", "X-StreamRUA-Version", "X-StreamRUA-Tool-Deltas")
    ):
        raise InvalidRequest("Ambiguous StreamRUA headers")
    sid = headers.get("X-StreamRUA-Session")
    ver = headers.get("X-StreamRUA-Version")
    if sid is None and ver is None:
        return None, None
    if not re.fullmatch(r"[\w.-]{1,64}", sid or "", re.ASCII) or not re.fullmatch(
        r"[1-9][0-9]{0,12}", ver or ""
    ):
        raise InvalidRequest("Expected a session and a positive revision number")
    return sid, int(ver)


def _schema(tools):
    if not isinstance(tools, list) or len(tools) > len(_NAMES):
        raise InvalidRequest("Unsupported tool set")
    seen = set()
    for tool in tools:
        if set(tool) != {"type", "function"} or tool["type"] != "function":
            raise InvalidRequest("Expected a function declaration")
        fn = tool["function"]
        name = fn["name"]
        if name not in _NAMES or name in seen:
            raise InvalidRequest(
                "Only the native python and finish tools are supported"
            )
        params = fn["parameters"]
        props = params["properties"]
        if (
            not isinstance(fn.get("description", ""), str)
            or params["type"] != "object"
            or set(props) != _NAMES[name]
            or set(params["required"]) != _NAMES[name]
            or any(info["type"] != "string" for info in props.values())
        ):
            raise InvalidRequest("Expected the native string parameter schema")
        seen.add(name)
    return seen


def _history(messages, names):
    if not isinstance(messages, list) or not 1 <= len(messages) <= 64:
        raise InvalidRequest("Expected 1 to 64 messages")
    budget, pictures = 0, 0
    pending, ids = set(), set()
    for i, message in enumerate(messages):
        role = message["role"]
        if role not in ("system", "user", "assistant", "tool") or (
            role == "system" and i
        ):
            raise InvalidRequest("Unexpected message role")
        keys = {"role", "content"}
        if role == "tool":
            keys.add("tool_call_id")
            pending.remove(message["tool_call_id"])
        elif pending:
            raise InvalidRequest("Incomplete tool history")
        if role == "assistant":
            keys.add("tool_calls")
            calls = message.get("tool_calls", [])
            if not isinstance(calls, list) or len(calls) > 8:
                raise InvalidRequest("Unexpected tool history")
            for call in calls:
                fn, ident = call["function"], call["id"]
                if (
                    call["type"] != "function"
                    or fn["name"] not in names
                    or not re.fullmatch(r"[\w.-]{1,96}", ident, re.ASCII)
                    or ident in ids
                    or not isinstance(fn["arguments"], str)
                ):
                    raise InvalidRequest("Invalid call history")
                budget += len(fn["arguments"])
                _checked_call(
                    fn["name"], json.loads(fn["arguments"], object_pairs_hook=_object)
                )
                pending.add(ident)
                ids.add(ident)
        if set(message) - keys:
            raise InvalidRequest("Unexpected message field")
        content = message.get("content")
        if isinstance(content, str):
            budget += len(content)
        elif role == "assistant" and pending and content is None:
            continue
        elif (
            role in ("user", "tool")
            and isinstance(content, list)
            and 1 <= len(content) <= 24
        ):
            for part in content:
                if (
                    set(part) == {"type", "text"}
                    and part["type"] == "text"
                    and isinstance(part["text"], str)
                ):
                    budget += len(part["text"])
                elif (
                    set(part) == {"type", "image_url"}
                    and part["type"] == "image_url"
                    and set(part["image_url"]) == {"url"}
                ):
                    pictures += 1
                    if pictures > 10:
                        raise InvalidRequest("At most 10 camera images", 413)
                    _image(part["image_url"]["url"])
                else:
                    raise InvalidRequest("Expected text or an inline camera image")
        else:
            raise InvalidRequest("Invalid message content")
    if pending or messages[-1]["role"] not in ("user", "tool"):
        raise InvalidRequest("Expected a user or tool turn")
    if not budget or budget > 100_000:
        raise InvalidRequest("Expected 1 to 100000 characters", 413)


def parse_legacy(body, model):
    """Reproduce the v0.3 single-image HF template, including image-first order.

    The historical client puts text first on the wire. Its resident HF service
    always tokenizes the image before the prompt, regardless of wire order.
    """
    original = parse_chat(body, model)
    mime = "png" if original.image.startswith(b"\x89PNG") else "jpeg"
    encoded = base64.b64encode(original.image).decode("ascii")
    content = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/{mime};base64,{encoded}"},
        },
        {"type": "text", "text": original.prompt},
    ]
    return (
        {
            "messages": [{"role": "user", "content": content}],
            "limit": original.max_tokens or MAX_COMPLETION_TOKENS,
            "tools": [],
        },
        original.stream,
        False,
    )


def parse(body, model):
    if len(body) > MAX_BYTES:
        raise InvalidRequest("Request too large", 413)
    try:
        doc = json.loads(
            body.decode("utf-8"),
            object_pairs_hook=_object,
            parse_int=_number,
            parse_float=_number,
            parse_constant=_number,
        )
        if not isinstance(doc, dict) or set(doc) - _OPTIONS:
            raise InvalidRequest("Unknown completion parameter")
        if doc["model"] != model:
            raise InvalidRequest("Unknown model", 404)
        temp, count = doc.get("temperature", 0), doc.get("n", 1)
        if (
            type(count) is not int
            or count != 1
            or type(temp) is bool
            or temp != 0
            or doc.get("store", False) is not False
            or doc.get("tool_choice", "auto") != "auto"
        ):
            raise InvalidRequest("Expected one deterministic, non-stored completion")
        streaming = doc.get("stream", False)
        opts = doc.get("stream_options", {})
        if (
            type(streaming) is not bool
            or not isinstance(opts, dict)
            or set(opts) - {"include_usage"}
            or type(opts.get("include_usage", False)) is not bool
            or (opts and not streaming)
        ):
            raise InvalidRequest("Invalid streaming options")
        limit = doc.get("max_tokens", doc.get("max_completion_tokens", 512))
        if (
            type(limit) is not int
            or not 1 <= limit <= 2048
            or {"max_tokens", "max_completion_tokens"} <= doc.keys()
        ):
            raise InvalidRequest("Expected one token limit between 1 and 2048")
        tools = doc.get("tools", [])
        _history(doc["messages"], _schema(tools))
        # Re-serialize only whitelisted data. Reject invalid Unicode surrogates
        # and non-JSON numeric extensions before distributing a revision.
        req = {"messages": doc["messages"], "limit": limit, "tools": tools}
        json.dumps(req, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return req, streaming, opts.get("include_usage", False)
    except InvalidRequest:
        raise
    except (
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        RecursionError,
        AttributeError,
    ):
        raise InvalidRequest("Malformed completion request") from None
