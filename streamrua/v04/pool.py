"""Loopback inference scheduling. Each replica owns disjoint, idle devices."""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import socket
import sys
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field

from ..bench.api_payload import InvalidRequest
from .libero.services import ROOT, _close_process_group, child_env


def groups(cards, tp):
    """Preserve the caller's ordinal order. There is no automatic fallback."""
    n = len(cards)
    if (
        n not in (1, 2, 4)
        or tp not in (1, 2, 4)
        or n % tp
        or len({card["uuid"] for card in cards}) != n
    ):
        raise ValueError(
            "Use 1, 2 or 4 devices split into equal tensor-parallel groups"
        )
    return [cards[i : i + tp] for i in range(0, n, tp)]


@dataclass
class Job:
    seq: int
    replica: Replica
    sid: str | None
    version: int | None
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(2060))
    cancelled: bool = False
    finished: bool = False

    def cancel(self):
        if not self.cancelled:
            self.cancelled = True
            self.replica.abort(self)
            # Wake a pending reader even when the engine is still prefilling.
            self.queue.put_nowait({"kind": "superseded"})

    async def next(self):
        packet = await self.queue.get()
        if self.cancelled:
            raise InvalidRequest("Superseded request", 409)
        if packet["kind"] == "error":
            raise InvalidRequest("Inference failed", 502)
        return packet


class Replica:
    """One persistent local worker, multiplexed by request ID."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.jobs = {}
        self.proc = self.reader = self.writer = self.pump = None
        self.accepting = False
        self.meta = {}

    def write(self, data):
        payload = json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        self.writer.write(payload.encode("utf-8") + b"\n")

    async def connect(self, group, options):
        env = child_env(",".join(c["uuid"] for c in group))
        if os.getenv("NCCL_P2P_DISABLE") == "1":
            env["NCCL_P2P_DISABLE"] = "1"
        parent, peer = socket.socketpair()
        try:
            # Popen and the reaper share a single synchronous process owner.
            import subprocess

            executable = sys.executable
            if options["backend"] == "transformers":
                # The lightweight HTTP environment has no GPU or model packages.
                executable = os.environ["STREAMRUA_MODEL_PY"]
            self.proc = subprocess.Popen(  # noqa: ASYNC220 - before accepting any client, hold the process handle for cleanup
                [
                    executable,
                    "-Bu",
                    "-m",
                    "streamrua.v04.accelerated",
                    str(peer.fileno()),
                ],
                pass_fds=(peer.fileno(),),
                env=env,
                cwd=ROOT,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
            peer.close()
            self.reader, self.writer = await asyncio.open_connection(
                sock=parent, limit=4 << 20
            )
            self.write(dict(options, api=True, parallel=self.capacity))
            packet = json.loads(await asyncio.wait_for(self.reader.readline(), 900))
            if packet.pop("kind") != "ready":
                raise RuntimeError("Failed to start inference worker")
            self.meta = packet
            self.accepting = True
            self.pump = asyncio.create_task(self.read())
        except BaseException:
            peer.close()
            if not self.writer:
                parent.close()
            await self.close()
            raise

    def start(self, job, request):
        if not self.accepting:
            raise InvalidRequest("Engine unavailable", 503)
        self.write(dict(request, seq=job.seq))
        self.jobs[job.seq] = job

    def abort(self, job):
        if job.seq in self.jobs and self.accepting:
            self.write({"seq": job.seq, "cancel": True})

    async def read(self):
        try:
            while line := await self.reader.readline():
                packet = json.loads(line)
                job = self.jobs[packet["seq"]]
                if packet["kind"] in ("error", "result"):
                    self.jobs.pop(job.seq)
                elif packet["kind"] not in ("delta", "argument"):
                    raise ValueError("Invalid worker protocol")
                if not job.cancelled:
                    job.queue.put_nowait(packet)
        finally:
            self.accepting = False
            for job in self.jobs.values():
                if not job.cancelled:
                    job.queue.put_nowait({"kind": "error"})
            self.jobs.clear()

    async def close(self):
        self.accepting = False
        if self.writer:
            self.writer.close()
        if self.proc:
            # An interrupted loader cannot drain the socket before it is
            # ready. Release its GPU now, even if interrupted during warm-up.
            await asyncio.to_thread(
                _close_process_group, self.proc, 20 if self.pump else 0
            )
            self.proc = None
        if self.pump:
            self.pump.cancel()
            with suppress(
                asyncio.CancelledError, ConnectionError, ValueError, KeyError
            ):
                await self.pump


@dataclass(frozen=True)
class Fence:
    """Cancellation may arrive while the preceding upload is still parsing."""

    version: int
    previous: Job | None

    @property
    def finished(self):
        return self.previous is None or self.previous.finished


class Router:
    """Admit work atomically on the HTTP event loop, ahead of GPU dispatch.

    A session never resumes model text implicitly. The client must send the
    complete history. A version header is an opt-in cancellation fence.
    """

    def __init__(self, replicas, *, sessions=1024):
        self.replicas = replicas
        self.serial = itertools.count(1)
        self.recent = OrderedDict()
        self.sessions = sessions

    def _victim(self, sid):
        if sid and sid not in self.recent and len(self.recent) >= self.sessions:
            victim = next((k for k, v in self.recent.items() if v.finished), None)
            if not victim:
                raise InvalidRequest("Session capacity reached", 429)
            return victim
        return None

    def _remember(self, sid, record, victim):
        if sid:
            if victim is not None:
                self.recent.pop(victim)
            self.recent[sid] = record
            self.recent.move_to_end(sid)

    def interrupt(self, sid, version):
        """Fence this revision on speech onset, before a final transcript exists."""
        if sid is None or version is None:
            raise InvalidRequest("A session and revision are required")
        current = self.recent.get(sid)
        if current and current.version > version:
            raise InvalidRequest("Stale interruption", 409)
        victim = self._victim(sid)
        job = current.previous if isinstance(current, Fence) else current
        active = bool(job and not job.finished and not job.cancelled)
        if active:
            job.cancel()
        self._remember(sid, Fence(version, job), victim)
        return active

    def submit(self, request, sid=None, version=None):
        current = self.recent.get(sid) if sid else None
        if current and current.version >= version:
            raise InvalidRequest("Stale revision", 409)
        prior = current.previous if isinstance(current, Fence) else current
        victim = self._victim(sid)

        def count(r):
            return len(r.jobs)

        candidates = [
            r
            for r in self.replicas
            if r.accepting
            and (
                count(r) < r.capacity
                or (prior and prior.seq in r.jobs and count(r) < r.capacity + 1)
            )
        ]
        if not candidates:
            raise InvalidRequest("All replicas busy", 429)
        # Prefer a free replica when replacing an active decode. Among equally
        # idle replicas prefer the previous one for its prefix and image cache.
        replica = min(
            candidates, key=lambda r: (count(r), bool(prior and prior.replica is not r))
        )
        job = Job(next(self.serial), replica, sid, version)
        if prior and not prior.finished:
            prior.cancel()
        replica.start(job, request)
        self._remember(sid, job, victim)
        return job

    def release(self, job):
        job.finished = True
        if job.seq in job.replica.jobs:
            job.cancel()
        # Keep just the watermark and replica affinity, never an abandoned output.
        while not job.queue.empty():
            job.queue.get_nowait()
