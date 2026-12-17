"""Loopback HTTP and cancellation tests with a deliberately delayed worker.

Run with the gateway's Python 3.11 environment. No simulator or CUDA required.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import unittest

from streamrua.v04.gateway import application
from streamrua.v04.libero.transport import decode_reply
from streamrua.v04.pool import Replica, Router
from streamrua.v04.steering import Duplex, confirmed
from streamrua.v04.tool_deltas import OPTION, Arguments

CHAT = "/v1/chat/completions"
INTERRUPT = "/v1/streamrua/interrupt"
CALL = "<tool_call>\n<function=python>\n<parameter=code>\nprint('牛奶')\n</parameter>\n</function>\n</tool_call>"
BODY = {
    "model": "4b",
    "stream": True,
    "stream_options": {"include_usage": True},
    "messages": [{"role": "user", "content": "Observe"}],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "python",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            },
        }
    ],
}


def headers(version=1, sid="A", *, deltas=True):
    return {
        "X-StreamRUA-Session": sid,
        "X-StreamRUA-Version": str(version),
        **({OPTION: "1"} if deltas else {}),
    }


class Delayed(Replica):
    def __init__(self):
        super().__init__(1)
        self.accepting = True
        self.messages = []

    def write(self, data):
        self.messages.append(data)

    def feed(self, seq, msg):
        self.jobs[seq].queue.put_nowait(msg)

    def preview(self, seq):
        self.feed(seq, {"kind": "argument", "part": Arguments().update(CALL[:53])})

    def finish(self, seq, *, raw=CALL):
        self.feed(
            seq,
            {
                "kind": "result",
                "reason": "tool_calls",
                "message": decode_reply(raw),
                "usage": {"total_tokens": 7, "completion_tokens": 5},
                "cancelled": False,
            },
        )
        self.jobs.pop(seq)


async def packets(response):
    data = await asyncio.wait_for(response.text(), 2)
    lines = [line[6:] for line in data.splitlines() if line.startswith("data: ")]
    return [json.loads(r) if r != "[DONE]" else r for r in lines]


@unittest.skipUnless(
    sys.version_info >= (3, 11) and importlib.util.find_spec("aiohttp"),
    "Use the gateway environment",
)
class Gateway(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from aiohttp.test_utils import TestClient, TestServer

        self.a, self.b = Delayed(), Delayed()
        self.router = Router([self.a, self.b], sessions=4)
        self.client = TestClient(TestServer(application(self.router, "4b", timeout=3)))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    async def test_duplex_client_cancels_and_reassembles_next_reply(self):
        async def wait_for_job(replica, seq):
            async with asyncio.timeout(2):
                while seq not in replica.jobs:
                    await asyncio.sleep(0.001)

        with Duplex(port=self.client.port, timeout=3) as link:
            old = link.stream(1, BODY)
            first = asyncio.create_task(asyncio.to_thread(next, old))
            await wait_for_job(self.a, 1)
            self.a.preview(1)
            self.assertEqual((await first)["status"], 200)
            await asyncio.to_thread(next, old)  # role
            fragment = await asyncio.to_thread(next, old)
            self.assertIn("tool_calls", fragment["packet"]["choices"][0]["delta"])
            ack = await asyncio.to_thread(link.interrupt, 1)
            self.assertTrue(ack["cancelled"])
            self.assertGreater(ack["ack_ns"], ack["sent_ns"])
            tail = await asyncio.to_thread(list, old)
            self.assertEqual(tail[-1]["packet"]["error"]["code"], 409)
            self.assertEqual(len(link.idle), 2)
            second = asyncio.create_task(asyncio.to_thread(list, link.stream(2, BODY)))
            await wait_for_job(self.b, 2)
            self.b.preview(2)
            self.b.finish(2)
            result = await second
            self.assertEqual(result[0]["replica"], "1")
            self.assertEqual(len(link.idle), 2)
            self.assertEqual(
                confirmed(result)[0]["function"],
                decode_reply(CALL)["tool_calls"][0]["function"],
            )
            stale = await asyncio.to_thread(list, link.stream(1, BODY))
            self.assertEqual(stale[0]["status"], 409)
        with self.assertRaises(ValueError):
            await asyncio.to_thread(link.interrupt, 2)

    async def test_streaming_fragments_and_default_behavior(self):
        for seq, enabled in ((1, True), (2, False)):
            response = await self.client.post(
                CHAT, json=BODY, headers=headers(seq, deltas=enabled)
            )
            self.assertEqual(response.status, 200)
            self.assertIs(self.a.messages[-1].get("tool_deltas", False), enabled)
            if enabled:
                self.a.preview(seq)
            self.a.finish(seq)
            trail = await packets(response)
            self.assertEqual(trail[-1], "[DONE]")
            self.assertEqual(trail[-2]["usage"]["total_tokens"], 7)
            self.assertEqual(trail[-3]["choices"][0]["finish_reason"], "tool_calls")
            parts = [v["choices"][0]["delta"]["tool_calls"][0] for v in trail[1:-3]]
            self.assertEqual(len(parts), 2 if enabled else 1)
            self.assertEqual(parts[0]["function"]["name"], "python")
            self.assertEqual(
                json.loads("".join(p["function"]["arguments"] for p in parts)),
                {"code": "print('牛奶')"},
            )

    async def test_vad_wakes_old_reader_rejects_late_uploads_and_accepts_newer(self):
        old = await self.client.post(CHAT, json=BODY, headers=headers())
        self.a.preview(1)
        await asyncio.wait_for(old.content.readuntil(b"\n\n"), 2)
        part = await asyncio.wait_for(old.content.readuntil(b"\n\n"), 2)
        self.assertIn(b'"arguments"', part)
        for expected in (True, False):
            answer = await self.client.post(INTERRUPT, headers=headers())
            self.assertEqual(await answer.json(), {"cancelled": expected, "through": 1})
        self.assertEqual(self.a.messages.count({"seq": 1, "cancel": True}), 1)
        self.assertEqual((await packets(old))[-1]["error"]["code"], 409)
        retry = await self.client.post(CHAT, json=BODY, headers=headers())
        self.assertEqual(retry.status, 409)
        fresh = await self.client.post(CHAT, json=BODY, headers=headers(2))
        self.assertEqual(fresh.headers["X-StreamRUA-Replica"], "1")
        self.assertEqual(
            (await self.client.post(INTERRUPT, headers=headers())).status, 409
        )
        self.b.finish(2)
        self.assertEqual((await packets(fresh))[-1], "[DONE]")

    async def test_interrupt_before_admission_is_local_to_the_session(self):
        self.assertEqual(
            (await self.client.post(INTERRUPT, headers=headers(3))).status, 200
        )
        self.assertEqual(
            (await self.client.post(CHAT, json=BODY, headers=headers(2))).status, 409
        )
        response = await self.client.post(CHAT, json=BODY, headers=headers(2, "B"))
        self.assertEqual(response.status, 200)
        self.a.finish(1)
        self.assertEqual((await packets(response))[-1], "[DONE]")

    async def test_unconfirmed_text_terminates_without_done(self):
        response = await self.client.post(CHAT, json=BODY, headers=headers())
        self.a.preview(1)
        self.a.finish(1, raw=CALL.replace("print", "xyz"))
        trail = await packets(response)
        self.assertEqual(trail[-1]["error"]["code"], 502)
        self.assertNotIn("[DONE]", trail)

    async def test_interrupt_requires_unambiguous_headers_without_body(self):
        for options in (
            {},
            {"headers": headers(), "data": b"x"},
            {"headers": [*headers().items(), ("X-StreamRUA-Version", "2")]},
        ):
            response = await self.client.post(INTERRUPT, **options)
            self.assertEqual(response.status, 400)
        reply = await self.client.post(
            INTERRUPT, headers=headers() | {"Origin": "http://localhost"}
        )
        self.assertEqual(reply.status, 403)
        self.assertFalse(self.router.recent)
