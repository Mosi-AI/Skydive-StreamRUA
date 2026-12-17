"""Offline validation for one image and one user turn in Chat Completions."""

from __future__ import annotations

import base64
import json
import re
import warnings
from dataclasses import dataclass
from decimal import Decimal
from io import BytesIO
from threading import Lock

from . import MAX_COMPLETION_TOKENS

MAX_BODY = 8 << 20
_MAX_PROMPT = 8192
_STRUCTURE = re.compile(r'[][{},:"]')
_PIL_LOCK = Lock()
_FIELDS = {
    "model",
    "messages",
    "stream",
    "temperature",
    "n",
    "store",
    "max_tokens",
    "max_completion_tokens",
}
_IMAGES = {
    "data:image/png;base64": (
        "PNG",
        b"\x89PNG\r\n\x1a\n",
        b"\0\0\0\0IEND\xaeB\x60\x82",
    ),
    "data:image/jpeg;base64": ("JPEG", b"\xff\xd8\xff", b"\xff\xd9"),
}


@dataclass(frozen=True, slots=True, repr=False)
class ChatRequest:
    prompt: str
    image: bytes
    stream: bool
    max_tokens: int | None


class InvalidRequest(ValueError):
    def __init__(self, message: str = "Invalid chat request", status: int = 400):
        super().__init__(message)
        self.status = status


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _number(token):
    # Avoid unbounded integer conversion and rounding a nonzero temperature to zero.
    if len(token) > 32:
        raise ValueError
    return Decimal(token) if "." in token or "e" in token.lower() else int(token)


def _json(body):
    try:
        # Bound array width and nesting before allocating the tree. Ask the
        # JSON decoder to skip whole strings, including escaped punctuation.
        text = body.decode("utf-8")
        decoder = json.JSONDecoder()
        pos = 0
        for _ in range(96):
            token = _STRUCTURE.search(text, pos)
            if token is None:
                break
            pos = (
                decoder.raw_decode(text, token.start())[1]
                if token[0] == '"'
                else token.end()
            )
        else:
            raise ValueError
        return json.loads(
            text,
            object_pairs_hook=_object,
            parse_int=_number,
            parse_float=_number,
            parse_constant=_number,
        )
    except (ValueError, ArithmeticError, RecursionError):
        raise InvalidRequest("Invalid JSON") from None


def _image(url):
    from PIL import Image

    if not isinstance(url, str):
        raise InvalidRequest("Invalid image URL")
    header, _, payload = url.partition(",")
    if header not in _IMAGES or not payload:
        raise InvalidRequest("Expected inline PNG or JPEG")
    kind, start, end = _IMAGES[header]
    try:
        raw = base64.b64decode(payload, validate=True)
        if not raw.startswith(start) or not raw.endswith(end):
            raise ValueError
        if base64.b64encode(raw).decode("ascii") != payload:
            raise ValueError
        # On Python 3.10 concurrent warning scopes can restore each other's filters.
        with _PIL_LOCK, warnings.catch_warnings():
            warnings.filterwarnings("error", module=r"^PIL\.")
            with Image.open(BytesIO(raw), formats=(kind,)) as image:
                if image.format != kind or getattr(image, "n_frames", 1) != 1:
                    raise ValueError
                small, large = sorted(image.size)
                if large > 2048:
                    raise InvalidRequest("Image too large", 413)
                if small < 1 or large > small * 8:
                    raise InvalidRequest("Invalid image dimensions")
                image.verify()
            # verify() consumes the file and does not decode the pixel stream.
            with Image.open(BytesIO(raw), formats=(kind,)) as image:
                image.load()
    except InvalidRequest:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise InvalidRequest("Image too large", 413) from None
    except Exception:  # noqa: BLE001 - Pillow plugins can raise different errors containing input data.
        raise InvalidRequest("Invalid image") from None
    return raw


def _content(messages):
    if not isinstance(messages, list) or len(messages) != 1:
        raise InvalidRequest("Expected one user message")
    message = messages[0]
    if (
        not isinstance(message, dict)
        or message.keys() != {"role", "content"}
        or message["role"] != "user"
    ):
        raise InvalidRequest("Expected one user message")
    parts = message["content"]
    if (
        not isinstance(parts, list)
        or len(parts) != 2
        or not all(isinstance(p, dict) for p in parts)
    ):
        raise InvalidRequest("Expected text and image")
    text, image = parts
    if text.get("type") == "image_url":
        text, image = image, text
    if text.keys() != {"type", "text"} or text["type"] != "text":
        raise InvalidRequest("Expected one text part")
    prompt = text["text"]
    if not isinstance(prompt, str):
        raise InvalidRequest("Invalid prompt")
    if len(prompt) > _MAX_PROMPT:
        raise InvalidRequest("Prompt too long", 413)
    if not prompt.strip() or re.search(r"[\x00\ud800-\udfff]", prompt):
        raise InvalidRequest("Invalid prompt")
    if image.keys() != {"type", "image_url"} or image["type"] != "image_url":
        raise InvalidRequest("Expected one image part")
    ref = image["image_url"]
    if not isinstance(ref, dict) or ref.keys() - {"url", "detail"}:
        raise InvalidRequest("Invalid image fields")
    if ref.get("detail", "auto") not in ("auto", "low", "high"):
        raise InvalidRequest("Invalid image detail")
    return prompt, _image(ref.get("url"))


def parse_chat(body: bytes, model: str) -> ChatRequest:
    """Validate a UTF-8 Chat Completions body without contacting a URL or running a model."""
    if not isinstance(body, bytes):
        raise InvalidRequest("Expected request bytes")
    if len(body) > MAX_BODY:
        raise InvalidRequest("Request too large", 413)
    data = _json(body)
    if not isinstance(data, dict) or data.keys() - _FIELDS:
        raise InvalidRequest("Unsupported request fields")
    if not isinstance(data.get("model"), str) or not data["model"]:
        raise InvalidRequest("Expected a model ID")
    if data["model"] != model:
        raise InvalidRequest("Model not found", 404)
    stream, n, temperature = (
        data.get("stream", False),
        data.get("n", 1),
        data.get("temperature", 0),
    )
    if type(stream) is not bool or data.get("store", False) is not False:
        raise InvalidRequest("Invalid stream or store option")
    if (
        type(n) is not int
        or n != 1
        or type(temperature) not in (int, Decimal)
        or temperature != 0
    ):
        raise InvalidRequest("Unsupported generation options")
    limits = [data[k] for k in ("max_tokens", "max_completion_tokens") if k in data]
    if limits and (
        len(limits) != 1
        or type(limits[0]) is not int
        or not 1 <= limits[0] <= MAX_COMPLETION_TOKENS
    ):
        raise InvalidRequest("Invalid token limit")
    prompt, image = _content(data.get("messages"))
    return ChatRequest(prompt, image, stream, limits[0] if limits else None)
