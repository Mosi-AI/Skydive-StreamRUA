"""Loopback-only HTTP checks with an in-memory microphone sink."""

from __future__ import annotations

import http.client
import json
import queue
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from streamrua.bench.live import Live


class Speech:
    def __init__(self):
        self.events = []
        self.fail = None

    def start(self, uid, expected):
        if self.fail == "start":
            raise ValueError("private ASR details")
        self.events.append(("start", uid, expected))

    def feed(self, uid, index, data):
        if self.fail == "feed":
            raise RuntimeError("private ASR details")
        self.events.append(("feed", uid, index, data))

    def cancel(self, uid):
        self.events.append(("cancel", uid))
        if self.fail == "cancel":
            raise RuntimeError("private ASR details")


class LiveVoiceTest(unittest.TestCase):
    def setUp(self):
        self.speech = Speech()
        self.state = {
            "version": 3,
            "owner": 2,
            "locked": False,
            "status": "moving",
            "voice": True,
            "listening": False,
            "subtitle": "",
        }
        self.session = SimpleNamespace(
            speech=self.speech,
            incoming=queue.Queue(1),
            live_state=lambda status: {
                **self.state,
                "status": status or self.state["status"],
            },
        )
        self.live = Live(0, self.session)
        self.addCleanup(self.live.close)
        self.host, self.port = self.live.server.server_address
        self.origin = f"http://{self.host}:{self.port}"

    def request(
        self, path, data=None, headers=None, *, extra=(), prefix=None, short=False
    ):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=3)
        try:
            route = (self.live.prefix if prefix is None else prefix) + path
            conn.putrequest("GET" if data is None else "POST", route)
            fields = {"Origin": self.origin, "X-StreamRUA": self.live.prefix}
            if data is not None:
                binary = isinstance(data, bytes)
                if not binary:
                    data = json.dumps(data).encode()
                fields["Content-Type"] = (
                    "application/octet-stream" if binary else "application/json"
                )
                fields["Content-Length"] = str(len(data) + 2 * short)
            for key, value in [*{**fields, **(headers or {})}.items(), *extra]:
                if value is not None:
                    conn.putheader(key, value)
            conn.endheaders(data)
            if short:
                conn.sock.shutdown(1)
            response = conn.getresponse()
            body = response.read()
            self.assertNotIn(b"private ASR details", body)
            self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
            return response.status, body, response.headers
        finally:
            conn.close()

    def start(self, version=3):
        status, body, _ = self.request("voice/start", {"version": version})
        self.assertEqual(status, 201)
        uid = json.loads(body)["uid"]
        self.assertIsInstance(uid, str)
        self.assertTrue(uid)
        return uid

    def pcm(self, uid, index, data, **kwargs):
        return self.request(
            "voice/pcm", data, {"X-Utterance": uid, "X-Chunk": str(index)}, **kwargs
        )[0]

    def cancel(self, uid):
        return self.request("voice/cancel", b"", {"X-Utterance": uid})[0]

    def test_press_upload_and_release_during_approach(self):
        uid = self.start()
        self.assertEqual(self.speech.events, [("start", uid, 3)])
        self.assertEqual(self.pcm(uid, 0, b"\x00\x80\xff\x7f"), 204)
        self.state.update(listening=True, subtitle="换成红色 <script>")
        self.live.update()
        status, body, headers = self.request("state")
        self.assertEqual(status, 200)
        self.assertNotIn(uid.encode(), body)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertTrue(json.loads(body)["listening"])
        self.assertEqual(json.loads(body)["subtitle"], self.state["subtitle"])
        self.assertEqual(self.pcm(uid, 1, b"\x01\x00"), 204)
        self.assertEqual(self.pcm(uid, 2, b""), 204)
        self.assertEqual(self.pcm(uid, 2, b""), 409)
        self.assertEqual(
            self.speech.events[1:],
            [
                ("feed", uid, 0, b"\x00\x80\xff\x7f"),
                ("feed", uid, 1, b"\x01\x00"),
                ("feed", uid, 2, b""),
            ],
        )
        self.assertTrue(self.session.incoming.empty())

    def test_speech_is_opt_in_even_if_snapshot_claims_voice(self):
        self.state.update(listening=True, subtitle="private")
        del self.session.speech
        self.live.update()
        state = json.loads(self.request("state")[1])
        self.assertFalse(state["voice"] or state["listening"] or state["subtitle"])
        self.assertIn("microphone=()", self.request("")[2]["Permissions-Policy"])
        self.assertEqual(self.request("voice/pcm.js")[0], 404)
        self.assertEqual(self.request("voice/start", {"version": 3})[0], 404)
        self.assertEqual(self.pcm("ignored", 0, b"\0\0"), 404)
        self.assertEqual(self.cancel("ignored"), 404)
        self.assertEqual(self.request("input", {"text": "move", "version": 3})[0], 202)
        self.assertEqual(self.session.incoming.get()[:2], ("move", "web"))
        self.assertFalse(self.speech.events)

    def test_same_origin_single_headers_private_route_and_bounded_body(self):
        opts = {"version": 3}
        for headers in [
            {"X-StreamRUA": None},
            {"X-StreamRUA": "other"},
            {"Origin": "null"},
            {"Origin": "https://example.invalid"},
            {"Transfer-Encoding": "chunked"},
            {"Content-Encoding": "gzip"},
            {"Content-Type": "text/plain"},
            {"Content-Length": "-1"},
            {"Content-Length": None},
            {"Content-Length": "9999999"},
            {"X-Utterance": "browser-chosen"},
        ]:
            with self.subTest(headers=headers):
                self.assertGreaterEqual(
                    self.request("voice/start", opts, headers)[0], 400
                )
        for key in ["Host", "Content-Length", "Content-Type", "X-StreamRUA", "Origin"]:
            with self.subTest(duplicate=key):
                self.assertGreaterEqual(
                    self.request("voice/start", opts, extra=[(key, "bad")])[0], 400
                )
        self.assertGreaterEqual(self.request("voice/start", opts, prefix="/")[0], 400)
        self.assertEqual(
            self.request("voice/pcm.js")[2].get_content_type(), "text/javascript"
        )
        self.assertIn("microphone=(self)", self.request("")[2]["Permissions-Policy"])
        self.assertFalse(self.speech.events)

    def test_start_is_checked_against_locked_finished_and_version(self):
        for version in (None, "3", 3.0, True, -1, 2, 4):
            with self.subTest(version=version):
                self.assertGreaterEqual(
                    self.request("voice/start", {"version": version})[0], 400
                )
        self.assertEqual(
            self.request("voice/start", {"version": 3, "uid": "x"})[0], 400
        )
        for fields in (
            {"locked": True},
            {"listening": True},
            {"status": "finished"},
        ):
            previous = self.state.copy()
            self.state.update(fields)
            self.live.update()
            self.assertEqual(self.request("voice/start", {"version": 3})[0], 409)
            self.state = previous
        self.assertFalse(self.speech.events)

    def test_simultaneous_press_only_one_owner_and_stale_cancel_is_harmless(self):
        with ThreadPoolExecutor(2) as pool:
            replies = list(
                pool.map(
                    lambda _: self.request("voice/start", {"version": 3}), range(2)
                )
            )
        self.assertEqual(sorted(r[0] for r in replies), [201, 409])
        uid = json.loads(next(r[1] for r in replies if r[0] == 201))["uid"]
        self.assertEqual(self.cancel(uid), 204)
        new = self.start()
        self.assertNotEqual(uid, new)
        self.assertEqual(self.cancel(uid), 409)
        self.assertEqual(self.pcm(uid, 0, b"\1\0"), 409)
        self.assertEqual(self.pcm(new, 0, b"\1\0"), 204)
        self.assertEqual(self.cancel(new), 204)
        self.assertNotIn(("cancel", uid), self.speech.events[2:])
        self.assertNotIn(("feed", new, 1, b""), self.speech.events)

    def test_bad_audio_never_commits_and_new_recordings_work(self):
        for index, data, options in [
            (0, b"", {}),
            (0, b"x", {}),
            (0, b"\0" * 32002, {}),
            (1, b"xx", {}),
            (-1, b"xx", {}),
            ("0.0", b"xx", {}),
            (0, b"xx", {"short": True}),
            (0, b"xx", {"extra": [("X-Chunk", "0")]}),
        ]:
            with self.subTest(index=index, size=len(data), options=options):
                uid = self.start()
                self.assertGreaterEqual(self.pcm(uid, index, data, **options), 400)
                self.assertEqual(self.speech.events[-1], ("cancel", uid))
                self.assertEqual(self.pcm(uid, 0, b""), 409)
        self.assertFalse(any(e[0] == "feed" for e in self.speech.events))
        uid = self.start()
        self.assertEqual(self.pcm(uid, 0, b"xx"), 204)
        self.assertEqual(self.pcm(uid, 0, b"xx"), 409)
        self.assertEqual(self.speech.events[-1], ("cancel", uid))

    def test_initial_version_zero_and_total_pcm_budget(self):
        self.state.update(version=0, owner=0, status="ready")
        self.live.update()
        uid = self.start(0)
        self.assertEqual(self.speech.events[-1], ("start", uid, 0))
        for index in range(30):
            self.assertEqual(self.pcm(uid, index, b"\0" * 32000), 204)
        self.assertEqual(self.pcm(uid, 30, b"\0\0"), 409)
        self.assertEqual(self.speech.events[-1], ("cancel", uid))
        self.assertEqual(self.pcm(uid, 31, b""), 409)
        self.assertEqual(self.cancel(self.start(0)), 204)

    def test_disabling_speech_hides_transcript_before_the_next_update(self):
        uid = self.start()
        self.state.update(listening=True, subtitle="unpublished")
        self.live.update()
        self.session.speech = None
        state = json.loads(self.request("state")[1])
        self.assertFalse(state["voice"] or state["listening"] or state["subtitle"])
        self.assertEqual(self.request("voice/pcm.js")[0], 404)
        self.assertEqual(self.pcm(uid, 0, b"xx"), 404)
        self.live.close()
        self.assertEqual(self.speech.events[-1], ("cancel", uid))

    def test_cancel_on_lock_revision_and_stop(self):
        for update in ({"locked": True}, {"version": 4}):
            uid = self.start()
            self.state.update(update)
            self.live.update()
            self.assertEqual(self.pcm(uid, 0, b"\0\0"), 409)
            self.assertEqual(self.speech.events[-1], ("cancel", uid))
            self.state.update(locked=False, version=3)
            self.live.update()
        uid = self.start()
        self.assertEqual(self.request("input", {"text": "/stop", "version": 3})[0], 202)
        self.assertEqual(self.speech.events[-1], ("cancel", uid))
        self.assertEqual(self.request("voice/start", {"version": 3})[0], 409)

    def test_finished_and_abandoned_upload(self):
        self.live.mic.IDLE_SECONDS = 0.05
        uid = self.start()
        deadline = time.monotonic() + 2
        while self.speech.events[-1][0] != "cancel" and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.speech.events[-1], ("cancel", uid))
        uid = self.start()
        self.live.finish()
        self.assertEqual(self.speech.events[-1], ("cancel", uid))
        self.assertEqual(self.request("voice/start", {"version": 3})[0], 409)

    def test_close_cancels_in_progress_without_submitting(self):
        uid = self.start()
        self.assertEqual(self.pcm(uid, 0, b"\1\0"), 204)
        self.live.close()
        self.assertEqual(self.speech.events[-1], ("cancel", uid))

    def test_errors_are_redacted_and_do_not_wedge_ownership(self):
        self.speech.fail = "start"
        self.assertEqual(self.request("voice/start", {"version": 3})[0], 409)
        self.speech.fail = "feed"
        uid = self.start()
        self.assertEqual(self.pcm(uid, 0, b"xx"), 409)
        self.assertEqual(self.speech.events[-1], ("cancel", uid))
        self.speech.fail = "cancel"
        self.assertEqual(self.cancel(self.start()), 409)
        self.speech.fail = None
        uid = self.start()
        self.assertEqual(self.pcm(uid, 0, b"\1\0"), 204)
        self.assertEqual(self.pcm(uid, 1, b""), 204)
