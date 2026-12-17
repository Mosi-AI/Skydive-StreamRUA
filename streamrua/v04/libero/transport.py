"""Transport Fast-RUA tool calls to the official LIBERO harness.

This module does not import a simulator, run Python, choose an object or
synthesize a motion. The only language it understands is the model's tool
envelope. The upstream kernel owns the contents of each complete cell.
"""

from __future__ import annotations

import json
import re
from uuid import uuid4

_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNCTION = re.compile(r"<function=(\w+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=(\w+)>(.*?)</parameter>\s*", re.DOTALL)
_ENDINGS = ("<|im_end|>", "<|endoftext|>")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate argument {key}")
        result[key] = value
    return result


def _unpack(body):
    """Decode a Qwen XML call, or a complete JSON call from a chat template."""
    if body.startswith("{"):
        data = json.loads(body, object_pairs_hook=_unique)
        if not isinstance(data, dict) or set(data) != {"name", "arguments"}:
            raise ValueError("Expected a function name and arguments")
        return data["name"], data["arguments"]
    fn = _FUNCTION.fullmatch(body)
    if not fn:
        raise ValueError("Malformed function tag")
    text = fn[2]
    pairs = []
    while text:
        param = _PARAMETER.match(text)
        if not param or "<parameter=" in param[2]:
            raise ValueError("Malformed parameter")
        # Qwen places a newline on either side of a string. Preserve all
        # indentation, embedded quotes, comparisons and literal ampersands.
        pairs.append((param[1], param[2].removeprefix("\n").removesuffix("\n")))
        text = text[param.end() :]
    return fn[1], _unique(pairs)


def _checked_call(name, args):
    if not isinstance(args, dict) or not all(
        isinstance(value, str) and value.strip() for value in args.values()
    ):
        raise ValueError("Expected nonempty string arguments")
    program = name == "python" and set(args) == {"code"}
    finish = (
        name == "finish"
        and set(args) == {"status", "summary"}
        and args["status"] in {"stuck", "no_budget", "keep_partial"}
    )
    if not (program or finish):
        raise ValueError("Unsupported LIBERO tool or arguments")
    return {
        "type": "function",
        "id": "call_" + uuid4().hex,
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False, allow_nan=False),
        },
    }


def decode_reply(raw, *, complete=True):
    """Return a chat message. Never infer an action from prose or a partial turn."""
    text = raw
    for stop in _ENDINGS:
        text = text.removesuffix(stop)
    message = {"role": "assistant", "content": text}
    if not complete:
        return message
    marker = text.find("<tool_call>")
    if marker < 0:
        return message
    prefix, rest = text[:marker], text[marker:]
    if "</tool_call>" in prefix or "<think>" in prefix:
        raise ValueError("Unexpected markup before tool call")
    calls = []
    while rest:
        match = _CALL.match(rest)
        if not match or "<tool_call>" in match[1]:
            raise ValueError("Unclosed or nested tool call")
        calls.append(_checked_call(*_unpack(match[1])))
        rest = rest[match.end() :].lstrip()
    if any(c["function"]["name"] == "finish" for c in calls[:-1]):
        raise ValueError("Call after finish")
    return dict(message, content=prefix.rstrip(), tool_calls=calls)


def chat_inputs(messages):
    """Unpack the local gateway's inline images in their exact wire order."""
    import base64
    from copy import deepcopy
    from io import BytesIO

    from PIL import Image

    result = deepcopy(messages)
    images = []
    for msg in result:
        parts = msg.get("content") or ""
        msg["content"] = parts
        if isinstance(parts, list):
            for i, part in enumerate(parts):
                if part["type"] == "text":
                    continue
                if part["type"] != "image_url":
                    raise ValueError("Unexpected content part")
                prefix, sep, payload = part["image_url"]["url"].partition(",")
                if not sep or prefix not in (
                    "data:image/jpeg;base64",
                    "data:image/png;base64",
                ):
                    raise ValueError("Expected an inline camera image")
                with Image.open(
                    BytesIO(base64.b64decode(payload, validate=True))
                ) as picture:
                    images.append(picture.convert("RGB"))
                parts[i] = {"type": "image"}
        for call in msg.get("tool_calls") or []:
            function = call["function"]
            if isinstance(function["arguments"], str):
                function["arguments"] = json.loads(
                    function["arguments"], object_pairs_hook=_unique
                )
    return result, images


def motion_prefix(raw):
    """Return only a complete source prefix of a Qwen Python tool argument.

    Stop at the first standalone top-level goto, with a received newline.
    Never complete a partial statement. Defer suites, continuations, multiple
    actions per line and unconventional envelopes to the atomic decoder.
    """
    import ast

    opener = "<tool_call>\n<function=python>\n<parameter=code>\n"
    start = raw.find(opener)
    if start < 0 or raw.find("<tool_call>") != start or "<think>" in raw[:start]:
        return None
    source = raw[start + len(opener) :]
    if len(source) > 4096 or "robot.goto(" not in source:
        return None

    def preview_only(node):
        return (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "goto"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "robot"
            and any(
                k.arg == "dry_run"
                and isinstance(k.value, ast.Constant)
                and k.value.value is True
                for k in node.keywords
            )
        )

    prefix = ""
    for line in source.splitlines(keepends=True):
        if not line.endswith("\n") or any(
            marker in line for marker in (";", "\\", "<parameter", "</", "<tool", "\r")
        ):
            return None
        prefix += line
        if "robot.goto(" not in line:
            continue
        try:
            tree = ast.parse(prefix)
        except (SyntaxError, ValueError, RecursionError):
            return None
        if not tree.body or any(
            not isinstance(stmt, (ast.Assign, ast.Expr))
            or stmt.lineno != stmt.end_lineno
            for stmt in tree.body
        ):
            return None
        call = tree.body[-1].value
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "print"
            and len(call.args) == 1
            and not call.keywords
        ):
            call = call.args[0]
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "goto"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "robot"
        ):
            return None
        if preview_only(call):
            continue
        for expr in ast.walk(tree):
            if isinstance(
                expr, (ast.Lambda, ast.NamedExpr, ast.ListComp, ast.GeneratorExp)
            ):
                return None
            if isinstance(expr, ast.Call) and expr is not call:
                if (
                    preview_only(expr)
                    or isinstance(expr.func, ast.Name)
                    and expr.func.id == "print"
                ):
                    continue
                if not (
                    isinstance(expr.func, ast.Attribute)
                    and isinstance(expr.func.value, ast.Name)
                    and expr.func.value.id == "robot"
                    and expr.func.attr
                    in {"find", "measure", "to_world", "state", "to_pixel"}
                ):
                    return None
        return prefix.removesuffix("\n")
    return None
