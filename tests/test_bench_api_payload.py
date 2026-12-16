"""Offline contract tests for the single-turn Chat Completions parser."""

import base64
import json
import unittest
import warnings
import zlib
from dataclasses import FrozenInstanceError
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from streamrua.bench.api_payload import (
    MAX_BODY,
    ChatRequest,
    InvalidRequest,
    parse_chat,
)
from streamrua.bench.sse import SSE

MODEL = "test-model"
PROMPT = '  观察图像 "A" \\ B\n' + "[]{}:," * 64


def picture(kind="PNG", size=(16, 12)):
    data = BytesIO()
    with Image.new("RGB", size, "green") as im:
        im.save(data, kind)
    return data.getvalue()


PNG = picture()
JPEG = picture("JPEG")


def url(raw=PNG, mime="png"):
    return f"data:image/{mime};base64," + base64.b64encode(raw).decode("ascii")


def message(prompt=PROMPT, ref=None):
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": url()} if ref is None else ref},
        ],
    }


def body(**options):
    return json.dumps(
        {"model": MODEL, "messages": [message()], **options}, ensure_ascii=False
    ).encode()


class ChatPayloadTest(unittest.TestCase):
    def reject(self, payload, status=400):
        with self.assertRaises(InvalidRequest) as caught:
            parse_chat(payload, MODEL)
        exc = caught.exception
        self.assertIsInstance(exc, ValueError)
        self.assertEqual(exc.status, status)
        self.assertRegex(str(exc), r"^[A-Za-z ]{1,48}$")
        self.assertNotIn("canary", str(exc))
        return str(exc)

    def test_sse_body_and_immutable_result(self):
        # Exercise the actual encoder without a client, credentials or a network connection.
        stub = SimpleNamespace(api="chat", model=MODEL)
        image = SimpleNamespace(read_bytes=lambda: PNG)
        result = parse_chat(SSE._body(stub, PROMPT, image), MODEL)
        self.assertIsInstance(result, ChatRequest)
        self.assertEqual(result.prompt, PROMPT)
        self.assertEqual(result.image, PNG)
        self.assertIs(result.stream, True)
        self.assertIsNone(result.max_tokens)
        with self.assertRaises(FrozenInstanceError):
            result.prompt = "changed"
        self.assertNotIn(PROMPT, repr(result))

    def test_sdk_order_detail_and_limits(self):
        for detail in ("auto", "low", "high"):
            msg = message(ref={"url": url(JPEG, "jpeg"), "detail": detail})
            msg["content"].reverse()
            for key, limit in (
                ("max_tokens", 1),
                ("max_tokens", 257),
                ("max_completion_tokens", 512),
            ):
                for temperature in (0, 0.0):
                    with self.subTest(detail=detail, key=key, temperature=temperature):
                        payload = body(
                            messages=[msg],
                            n=1,
                            temperature=temperature,
                            store=False,
                            **{key: limit},
                        )
                        request = parse_chat(payload, MODEL)
                        self.assertEqual(request.prompt, PROMPT)
                        self.assertEqual(request.image, JPEG)
                        self.assertIs(request.stream, False)
                        self.assertEqual(request.max_tokens, limit)

    def test_exact_model_and_safe_errors(self):
        self.assertEqual(InvalidRequest().status, 400)
        for wrong in ("TEST-model", MODEL + " ", "canary"):
            self.assertEqual(self.reject(body(model=wrong), 404), "Model not found")
        for bad in (None, 1, [], ""):
            self.reject(body(model=bad))
        self.reject(b'{"messages":[]}')
        self.reject(body(canary="canary"))

    def test_body_size_boundary(self):
        self.assertEqual(MAX_BODY, 8 << 20)
        exact = body(stream=False).ljust(MAX_BODY)
        self.assertIs(parse_chat(exact, MODEL).stream, False)
        self.reject(exact + b" ", 413)

    def test_json_encoding_numbers_and_duplicates(self):
        example = body()
        for bad in (
            None,
            b"",
            b"\xff",
            b"[]",
            b"null",
            b"{}{}",
            b'{"canary":',
            example.decode().encode("utf-16"),
            example.replace(b'"model":', b'"model":"canary","model":'),
            example.replace(b'"url":', rb'"u\u0072l":"canary","url":'),
            example.replace(b'"text":', b'"text":"canary","text":'),
        ):
            self.reject(bad)
        for number in (b"NaN", b"Infinity", b"-Infinity", b"1e-999", b"9" * 10000):
            self.reject(example[:-1] + b',"temperature":' + number + b"}")

    def test_structure_budget_precedes_json_allocation(self):
        with patch(
            "streamrua.bench.api_payload.json.loads", side_effect=AssertionError
        ):
            self.reject(b"[" * 4096 + b"]" * 4096)
            self.reject(b"[0" + b",0" * 10000 + b"]")

    def test_strict_options(self):
        for key, values in {
            "stream": (1, 0, None, "false"),
            "store": (0, None, True),
            "temperature": (False, None, "0", 0.1, -1),
            "n": (True, 0, 2, 1.0, "1", None),
            "max_tokens": (0, -1, 513, 1.0, True, "2", None),
            "max_completion_tokens": (False, 0, 513, None),
            "tools": ([],),
            "tool_choice": ("none",),
            "stream_options": ({"include_usage": True},),
            "stop": ([],),
        }.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    self.reject(body(**{key: value}))
        self.reject(body(max_tokens=1, max_completion_tokens=1))

    def test_one_user_and_two_exact_parts(self):
        msg = message()
        text, photo = msg["content"]
        for messages in (None, [], msg, [None], [msg, msg], [{"role": "user"}]):
            self.reject(body(messages=messages))
        for extra in (
            {"role": "system"},
            {"role": "tool"},
            {"tool_calls": []},
            {"name": "canary"},
        ):
            self.reject(body(messages=[{**msg, **extra}]))
        for parts in (
            "",
            None,
            [text],
            [text, text],
            [photo, photo],
            [photo, text, text],
            [None, photo],
            [{**text, "extra": 0}, photo],
            [text, {**photo, "detail": "high"}],
            [{"type": "input_text", "text": "canary"}, photo],
            [text, {"type": "image_url"}],
        ):
            self.reject(body(messages=[{**msg, "content": parts}]))

    def test_prompt_preservation_and_bounds(self):
        valid = "图" * 8192
        self.assertEqual(
            parse_chat(body(messages=[message(valid)]), MODEL).prompt, valid
        )
        self.reject(body(messages=[message(valid + "图")]), 413)
        for prompt in ("", "  \t\n", "\x00", [], False, None):
            self.reject(body(messages=[message(prompt)]))
        self.reject(body(messages=[message("canary")]).replace(b"canary", rb"\ud800"))

    def test_url_fields_base64_and_format(self):
        for ref in (
            url(),
            {},
            {"url": None},
            {"url": url(), "detail": "full"},
            {"url": url(), "detail": []},
            {"url": url(), "extra": "canary"},
        ):
            self.reject(body(messages=[message(ref=ref)]))
        for value in (
            "https://canary.invalid/photo",
            "file:///canary",
            "data:image/png;base64,",
            "data:image/png,canary",
            url() + "\n",
            url() + "=",
            url() + "图",
            url(b"canary"),
            url(JPEG),
            url(PNG, "jpeg"),
            url(PNG, "gif"),
            url(PNG[:-1]),
            url(JPEG[:-1], "jpeg"),
        ):
            self.reject(body(messages=[message(ref={"url": value})]))

    def test_crc_and_pixel_decode_are_both_required(self):
        pos = PNG.index(b"IDAT")
        end = pos + 4 + int.from_bytes(PNG[pos - 4 : pos], "big")
        damaged = bytearray(PNG)
        damaged[end] ^= 1
        self.reject(body(messages=[message(ref={"url": url(damaged)})]))
        damaged[pos + 4] ^= 255
        damaged[end : end + 4] = zlib.crc32(damaged[pos:end]).to_bytes(4, "big")
        with Image.open(BytesIO(damaged)) as im:
            im.verify()
        self.reject(body(messages=[message(ref={"url": url(damaged)})]))

    def test_dimensions_checked_before_decode(self):
        for size in ((2049, 512), (512, 2049)):
            payload = body(messages=[message(ref={"url": url(picture(size=size))})])
            with patch.object(Image.Image, "load", side_effect=AssertionError):
                self.reject(payload, 413)
        for size in ((17, 2), (2, 17)):
            self.reject(body(messages=[message(ref={"url": url(picture(size=size))})]))
        edge = picture(size=(2048, 256))
        self.assertEqual(
            parse_chat(body(messages=[message(ref={"url": url(edge)})]), MODEL).image,
            edge,
        )

    def test_animated_png(self):
        data = BytesIO()
        with (
            Image.new("RGB", (8, 8), "green") as first,
            Image.new("RGB", (8, 8), "red") as second,
        ):
            first.save(data, "PNG", save_all=True, append_images=[second])
        self.reject(body(messages=[message(ref={"url": url(data.getvalue())})]))

    def test_pillow_pixel_warning_is_a_fixed_error(self):
        for limit in (120, 80):
            with (
                warnings.catch_warnings(record=True) as caught,
                patch.object(Image, "MAX_IMAGE_PIXELS", limit),
            ):
                warnings.simplefilter("always")
                self.assertEqual(self.reject(body(), 413), "Image too large")
                self.assertFalse(caught)


if __name__ == "__main__":
    unittest.main()
