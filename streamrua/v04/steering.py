"""Duplex loopback client for the v0.4 Chat Completions extension.

An in-flight completion never shares its socket with an interruption. Each
session has a fresh ID. No output, including a complete reply, is executed.
"""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager

from .audit import check, parse
from .libero.transport import _checked_call

now = time.monotonic_ns


class Duplex:
    """Keep idle HTTP/1.1 sockets across turns, never retry an uncertain POST."""

    def __init__(self, port=8124, *, timeout=150):
        self.port = port
        self.timeout = timeout
        self.sid = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.idle = []
        self.closed = False
        self.key = os.getenv("STREAMRUA_SERVE_KEY")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        with self.lock:
            self.closed = True
            for conn in self.idle:
                conn.close()
            self.idle.clear()

    @contextmanager
    def _request(self, path, version, body=None):
        check(type(version) is int and version > 0, "Invalid revision")
        headers = {
            "X-StreamRUA-Session": self.sid,
            "X-StreamRUA-Version": str(version),
        }
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        if body is not None:
            headers.update(
                {"Content-Type": "application/json", "X-StreamRUA-Tool-Deltas": "1"}
            )
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        with self.lock:
            check(not self.closed, "Closed session")
            conn = (
                self.idle.pop()
                if self.idle
                else http.client.HTTPConnection(
                    "127.0.0.1", self.port, timeout=self.timeout
                )
            )
        try:
            conn.request("POST", path, body, headers)
            with conn.getresponse() as response:
                yield response
                if response.isclosed() and not response.will_close:
                    with self.lock:
                        if not self.closed and len(self.idle) < 3:
                            self.idle.append(conn)
                            conn = None
        finally:
            if conn:
                conn.close()

    def interrupt(self, version):
        """Fence every version through this one, including uploads in transit."""
        sent = now()
        with self._request("/v1/streamrua/interrupt", version) as response:
            result = parse(response.read())
            ended = now()
            check(
                response.status == 200
                and result.get("through") == version
                and type(result.get("cancelled")) is bool,
                f"Interruption failed ({response.status})",
            )
            return dict(result, sent_ns=sent, ack_ns=ended)

    def stream(self, version, body):
        """Yield timestamped HTTP metadata and SSE packets including errors."""
        check(body.get("stream") is True, "Streaming required")
        with self._request("/v1/chat/completions", version, body) as response:
            yield {
                "ns": now(),
                "replica": response.getheader("X-StreamRUA-Replica"),
                "status": response.status,
            }
            if response.status != 200:
                yield {"ns": now(), "packet": parse(response.read())}
                return
            check(
                response.headers.get_content_type() == "text/event-stream",
                "Expected SSE response",
            )
            for line in response:
                if not line.strip():
                    continue
                stamp = now()
                check(line.startswith(b"data: "), "Unexpected SSE field")
                data = line[6:].strip()
                packet = "[DONE]" if data == b"[DONE]" else parse(data)
                yield {"ns": stamp, "packet": packet}


def arguments(packet):
    if isinstance(packet, dict):
        for choice in packet.get("choices", []):
            yield from choice["delta"].get("tool_calls", [])


def confirmed(events):
    """Reassemble a completed native tool reply, rejecting partial drafts.

    Requires stream_options.include_usage. The owner must also check that
    this revision is still current before using the reply.
    """
    try:
        return _confirmed(events)
    except (AttributeError, TypeError, IndexError, KeyError) as exc:
        raise ValueError("Invalid native tool stream") from exc


def _confirmed(events):
    check(events and events[0]["status"] == 200, "Missing completion response")
    packets = [e["packet"] for e in events[1:]]
    check(
        len(packets) >= 5
        and packets[-1] == "[DONE]"
        and all(isinstance(p, dict) and "error" not in p for p in packets[:-1]),
        "Cancelled or incomplete stream",
    )
    check(
        packets[-2].get("choices") == []
        and packets[-2]["usage"]["completion_tokens"] > 0,
        "Missing usage",
    )
    check(
        len({p["id"] for p in packets[:-1]}) == 1
        and all(
            len(p["choices"]) == 1 and p["choices"][0]["index"] == 0
            for p in packets[:-2]
        ),
        "Inconsistent completion",
    )
    choices = [p["choices"][0] for p in packets[:-2]]
    check(
        choices[0]["delta"] == {"role": "assistant"}
        and choices[-1]["finish_reason"] == "tool_calls"
        and choices[-1]["delta"] == {}
        and all(c["finish_reason"] is None for c in choices[:-1]),
        "Tool call was not confirmed",
    )
    calls = []
    for choice in choices[1:-1]:
        delta = choice["delta"]
        check(set(delta) == {"tool_calls"} and delta["tool_calls"], "Mixed response")
        for item in delta["tool_calls"]:
            i = item["index"]
            check(type(i) is int and 0 <= i <= len(calls), "Unexpected call index")
            fn = item["function"]
            if i == len(calls):
                check(
                    i < 8
                    and set(item) == {"index", "id", "type", "function"}
                    and set(fn) == {"name", "arguments"}
                    and item["type"] == "function"
                    and isinstance(item["id"], str)
                    and item["id"]
                    and all(c["id"] != item["id"] for c in calls),
                    "Duplicate or invalid ID",
                )
                calls.append(
                    {
                        "id": item["id"],
                        "type": "function",
                        "function": {"name": fn["name"], "arguments": ""},
                    }
                )
            else:
                check(
                    set(item) == {"index", "function"} and set(fn) == {"arguments"},
                    "Repeated call header",
                )
            calls[i]["function"]["arguments"] += fn["arguments"]
    check(calls, "Missing tool arguments")
    for item in calls:
        fn = item["function"]
        _checked_call(fn["name"], parse(fn["arguments"]))
    return calls
