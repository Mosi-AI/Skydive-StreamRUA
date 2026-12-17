"""Feed token boundaries and supersessions without executing any tool."""

import json

import pytest

from streamrua.bench.api_payload import InvalidRequest
from streamrua.v04.libero.transport import decode_reply
from streamrua.v04.tool_deltas import OPTION, Arguments, ToolStream, requested


def render(code, *, surround="\n"):
    return (
        "<tool_call>\n<function=python>\n<parameter=code>"
        + surround
        + code
        + surround
        + "</parameter>\n</function>\n</tool_call>"
    )


@pytest.mark.parametrize("surround", ["\n", ""])
@pytest.mark.parametrize(
    "code",
    [
        "a = 3\nif a < 4:\n    print(a)",
        'print("牛奶和\\n橙汁 🍊")',
        "x = 'a </par b < c'\nprint(x)\n",
        "# </param\nprint(1)",
        "print('\\\\', '\\t')",
        "print(1)\r\nprint(2)",
    ],
)
def test_no_preview_is_closed_before_exact_verified_result(surround, code):
    text = render(code, surround=surround)
    parsed = decode_reply(text)
    args = parsed["tool_calls"][0]["function"]["arguments"]
    for stride in (1, 2, 5, 23, len(text)):
        stream, worker = ToolStream(), Arguments()
        output = ""
        for n in range(0, len(text), stride):
            part = worker.update(text[: n + stride])
            if not part:
                continue
            (call,) = stream.delta(part)["tool_calls"]
            assert call["index"] == 0
            if not output:
                assert call["id"] == stream.ident
                assert call["function"]["name"] == "python"
            else:
                assert "id" not in call and "name" not in call["function"]
            output += call["function"]["arguments"]
            assert args.startswith(output)
            with pytest.raises(json.JSONDecodeError):
                json.loads(output)
        assert output
        (tail,) = stream.finish(parsed, "tool_calls")["tool_calls"]
        assert output + tail["function"]["arguments"] == args


def test_no_fabricated_word_when_multibyte_token_is_split():
    out = Arguments()
    part = render("倒").split("倒")[0]
    assert out.update(part + "\ufffd") == ""
    assert out.update(part + "倒") == '{"code": "倒'
    assert out.update(part + "倒\ufffd") == ""
    assert out.update(part + "倒水") == "水"
    with pytest.raises(ValueError):
        out.update(part + "改口")


def test_subsequent_complete_calls_are_returned_in_order():
    a, b = render("print(1)"), render("print(2)")
    stream = ToolStream()
    stream.delta(Arguments().update(a + b))
    reply = decode_reply(a + b)
    first, second = stream.finish(reply, "tool_calls")["tool_calls"]
    assert first == {"index": 0, "function": {"arguments": '"}'}}
    assert second == dict(reply["tool_calls"][1], index=1)


def test_reject_incomplete_or_changed_arguments():
    stream = ToolStream()
    stream.delta(Arguments().update(render("print(1)")))
    for message, reason in (
        (decode_reply(render("print(2)")), "tool_calls"),
        (decode_reply(render("print(1)")), "length"),
        (decode_reply("not a call"), "stop"),
        (decode_reply("preamble " + render("print(1)")), "tool_calls"),
    ):
        with pytest.raises(InvalidRequest, match="Unconfirmed"):
            stream.finish(message, reason)
    with pytest.raises(InvalidRequest):
        stream.delta("")


def test_whole_envelope_fallback_is_unchanged():
    for text in (
        "preamble " + render("print(1)"),
        '<tool_call>{"name":"python","arguments":{"code":"x"}}</tool_call>',
        '<tool_call>{"name":"finish","arguments":{"status":"stuck","summary":"occluded"}}</tool_call>',
    ):
        assert not Arguments().update(text)
        message = decode_reply(text)
        result = ToolStream().finish(message, "tool_calls")
        assert result == {"tool_calls": [dict(message["tool_calls"][0], index=0)]}
    assert ToolStream().finish({"content": "ok"}, "stop") is None


def test_arguments_header_is_explicit_and_narrow():
    spec = {"tools": [{"function": {"name": "python"}}]}
    assert requested({OPTION: "1"}, spec, True)
    assert not requested({}, spec, True)
    assert not requested({OPTION: "0"}, spec, True)
    for headers, body, streaming, legacy in (
        ({OPTION: "1"}, spec, False, False),
        ({OPTION: "1"}, {"tools": []}, True, False),
        ({OPTION: "1"}, spec, True, True),
        ({OPTION: "auto"}, spec, True, False),
    ):
        with pytest.raises(InvalidRequest):
            requested(headers, body, streaming, legacy=legacy)


def test_cancel_fence_survives_capacity_and_rejected_submissions():
    from streamrua.v04.pool import Replica, Router

    replica = Replica(1)
    replica.accepting = True
    sent = []
    replica.write = sent.append
    router = Router([replica], sessions=2)
    assert not router.interrupt("one", 3)
    first = router.submit({}, "two", 4)
    with pytest.raises(InvalidRequest, match="busy"):
        router.submit({}, "three", 1)
    with pytest.raises(InvalidRequest, match="Stale"):
        router.submit({}, "one", 2)
    assert not first.cancelled
    assert router.interrupt("two", 5)
    assert first.cancelled
    assert not router.interrupt("two", 5)
    assert sent.count({"seq": 1, "cancel": True}) == 1
    with pytest.raises(InvalidRequest, match="Stale"):
        router.submit({}, "two", 5)
    second = router.submit({}, "two", 6)
    assert second.replica is replica
    assert not second.cancelled
    with pytest.raises(InvalidRequest):
        router.interrupt("two", 4)
    assert not second.cancelled


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_live_argument_boundary_before_termination(finish):
    import asyncio
    from types import SimpleNamespace

    from streamrua.v04.accelerated import Native

    pieces = [
        "<tool_call>\n<function=python>\n<parameter=code>\n",
        "print(",
        "'中文')\n</pa",
        "rameter>\n</function>\n</tool_call>",
        "<|im_end|>",
    ]

    async def run():
        model = Native.__new__(Native)
        model.backend = "test"
        model.eos = [len(pieces)]
        model.prepare = lambda _: {"images": [], "prompt": "test"}
        model.decode = lambda ids: "".join(pieces[i - 1] for i in ids)
        delivered = []

        async def generate(*_):
            for i in range(1, len(pieces) + 1):
                if i == 3:
                    assert delivered[0] == {
                        "kind": "argument",
                        "part": '{"code": "print(',
                    }
                yield {
                    "n": i,
                    "token_ids": list(range(1, i + 1)),
                    "finish": finish if i == len(pieces) else None,
                    "prompt_tokens": 3,
                }

        model.engine = SimpleNamespace(stream=generate)

        async def send(message):
            delivered.append(message)

        req = {
            "api": True,
            "seq": 1,
            "limit": 20,
            "tool_deltas": True,
            "tools": [{"function": {"name": "python"}}],
        }
        task = model.reply(req, asyncio.Event(), send)
        if finish == "stop":
            reply = await task
            assert reply["reason"] == "tool_calls"
            full = reply["message"]["tool_calls"][0]["function"]["arguments"]
            assert "".join(m["part"] for m in delivered) + '"}' == full
        else:
            with pytest.raises(ValueError, match="Incomplete"):
                await task
            assert all(p["kind"] == "argument" for p in delivered)

    asyncio.run(run())
