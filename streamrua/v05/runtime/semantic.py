"""Periodic, independent execution checks for a live controller.

The sampling clock does not depend on an anomaly detector. Only the control
thread combines observations, invalidates a suffix or requests replanning.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, replace
from statistics import median
from time import monotonic_ns as now

from .freshness import MAX_AGE_STEPS, recent
from .monitor import MAX_AGE_NS

PERIOD_NS = 1_500_000_000
BOUNDARY_NS = 650_000_000
LUNA_PERIOD_NS = 24_000_000_000
MIN_SCORE = 0.75
ANOMALIES = ("CONFLICT", "DEVIATION")


class SemanticWatch:
    """At most one background review in flight, no queue of old observations."""

    def __init__(self, mode, local=None):
        if mode not in ("off", "shadow", "active"):
            raise ValueError("Invalid watch mode")
        self.mode, self.local = mode, local
        self.previous_step = -1
        self.last_key = None
        self.next_local = self.next_luna = 0
        self.periodic = self.remote = 0
        self.deferred_since = None
        self.remote_times = deque(maxlen=5)
        self.outstanding = self.suspicion = None
        self.retired = {}
        self.expires = 0
        self.pixels = deque(maxlen=MAX_AGE_STEPS + 1)

    def remember(self, step, pixel):
        self.pixels.append((step, pixel))

    def retire(self, s, reason="owner_changed"):
        """Free the other observer while a stale call drains on its own worker."""
        if not self.outstanding:
            return
        provider, number = self.outstanding
        worker = self.local if provider == "jev" else s.monitor
        if getattr(worker, "job", None) is not None:
            worker.cancel.set()
        self.retired[self.outstanding] = reason
        self.outstanding = None
        s.event(
            "semantic_retired",
            provider=provider,
            window_id=number,
            reason=reason,
            current=asdict(s.owner()),
        )

    @staticmethod
    def eligible(s):
        incident = s.supervision.incident
        return bool(
            s.last
            and s.version
            and not (s.paused or s.waiting or s.listening or s.confirmed or s.frozen)
            and not (s.supervision.inspecting or s.supervision.proof)
            and (not incident or incident.phase == "acting")
            and (s.driving or s.pending or s.terminal not in ("END", "VERIFY"))
        )

    def _can_act(self, s, provider):
        return self.mode == s.mode == "active" and (
            provider == "luna" or s.arbiter and s.arbiter.mode == "active"
        )

    def _stale(self, s, stamp):
        if self.suspicion:
            _, report = self.suspicion
            if (
                report.window.key != s.owner()
                or stamp - report.window.first.picture.ns > MAX_AGE_NS
            ):
                self.suspicion = None

    def _patrol(self, s, stamp):
        """Spend a periodic review where the same owner can still use it.

        This estimate schedules a request only. Never slow the arm, carry a
        vote across a boundary or defer a request to corroborate a concern.
        """
        if not s.driving:
            return not s.pending and s.owner() != self.last_key
        if self.local is None:
            return True
        if self.deferred_since is None:
            self.deferred_since = stamp
        if stamp - self.deferred_since >= MAX_AGE_NS:
            return True
        expected_ns = median(self.remote_times) if self.remote_times else PERIOD_NS
        return s.env.remaining() * s.scale() * 1e9 >= expected_ns

    def schedule(self, s):
        stamp = now()
        self._stale(s, stamp)
        if self.outstanding and stamp > self.expires:
            self.retire(s, "expired")
        if self.mode == "off" or not self.eligible(s) or len(s.views) < 2 or self.outstanding:
            return
        a, b = (v.picture for v in s.views)
        if a.step <= self.previous_step or not recent(a, s.env.step, stamp):
            return
        change = s.owner() != self.last_key
        follow = self.suspicion
        if follow and (
            not self.local
            or not s.monitor
            or getattr(self.local, "source", "jev") == getattr(s.monitor, "source", "luna")
            or not self._can_act(s, "jev")
        ):
            # A second read by the same witness is not a second source.
            follow = None
        if follow and a.ns <= follow[1].received:
            return
        # Do not compete with a foreground review or a new spoken edit.
        if s.monitor and s.monitor.job is not None and not s.monitor.cancel.is_set():
            return
        if s.arbiter and s.arbiter.job is not None:
            return
        available = (
            self.remote < s.patrol_limit
            and s.supervision.can_review("semantic")
            and a.ns > s.reviewed_ns
        )
        fast = self.local and (not follow or follow[0] == "luna" and self._can_act(s, "jev"))
        # Leave one extra remote check for an unsolicited local concern.
        due = self.periodic < max(1, s.patrol_limit - 1) and stamp >= self.next_luna
        if available and (follow and not fast or not follow and due and self._patrol(s, stamp)):
            provider = "luna"
            trigger = "confirm" if follow else "periodic"
        elif fast and (
            follow
            or stamp >= self.next_local
            or (change and stamp >= self.next_local - PERIOD_NS + BOUNDARY_NS)
        ):
            provider = "jev"
            trigger = "confirm" if follow else "boundary" if change else "periodic"
        else:
            # If the remote quota is spent, continue local observation.
            if not (follow and self.local and not available and stamp >= self.next_local):
                return
            provider, trigger = "jev", "periodic"

        pixels = dict(self.pixels)
        window = replace(
            s.supervision._window(stage="semantic"),
            trigger=trigger,
            hand_pixels=(pixels.get(a.step), pixels.get(b.step)),
        )
        if provider == "luna":
            if not s.supervision._offer(window):
                return
            self.remote += 1
            if not follow:
                self.periodic += 1
                self.deferred_since = None
                self.next_luna = stamp + LUNA_PERIOD_NS
            number = s.monitor.count
        else:
            if not self.local.offer(window):
                return
            number = self.local.count
        self.last_key = window.key
        self.next_local = stamp + PERIOD_NS
        self.outstanding = (provider, number)
        self.expires = a.ns + MAX_AGE_NS
        self.previous_step = b.step
        s.event(
            "semantic_request",
            provider=provider,
            window_id=number,
            trigger=trigger,
            key=asdict(window.key),
            exposures=[a.step, b.step],
            mode=self.mode,
            target=s.target,
            submitted_ns=stamp,
            physical=asdict(window.physical),
        )

    def poll(self, s):
        if not self.local:
            return
        report = self.local.poll()
        if not report:
            return
        stamp = now()
        reason = report.reject_reason(s.owner(), -1, stamp)
        if not reason and not self.eligible(s):
            reason = "interlocked"
        if not reason and not recent(s.camera.frame, s.env.step, stamp):
            reason = "camera_stale"
        self.receive(s, "jev", report, reason)

    def receive(self, s, provider, report, reason):
        """Corroborate a continuing problem before authorizing arbitration."""
        w = report.window
        retired = self.retired.pop((provider, report.number), None)
        if retired:
            reason = retired
        elif self.outstanding != (provider, report.number):
            reason = "unexpected_window"
        else:
            self.outstanding = None
            # Latency is still measurable when the action has changed.
            if provider == "luna" and not report.error and report.received > report.sent:
                self.remote_times.append(report.received - report.sent)
        if (
            not reason
            and (provider == "jev" or report.scores)
            and dict(report.scores).get(report.verdict, 0) < MIN_SCORE
        ):
            reason = "low_confidence"
        self._stale(s, now())
        enabled = bool(self._can_act(s, provider))
        s.event(
            "semantic_observation",
            provider=provider,
            mode=self.mode,
            window_id=report.number,
            key=asdict(w.key),
            current=asdict(s.owner()),
            exposures=[w.first.picture.step, w.last.picture.step],
            sent_ns=report.sent,
            received_ns=report.received,
            verdict=report.verdict,
            scores=dict(report.scores),
            drop=reason,
            error=report.error,
            enabled=enabled,
        )
        if not enabled or retired:
            return
        if reason or report.verdict not in ANOMALIES:
            self.suspicion = None
            incident = s.supervision.incident
            if (
                not reason
                and report.verdict == "CONSISTENT"
                and incident
                and incident.kind == "semantic"
                and incident.phase == "acting"
                and incident.seq == w.key.seq
            ):
                s.supervision._finish("execution_checked")
            return

        prior = self.suspicion
        consecutive = bool(
            prior
            and prior[1].window.key == w.key
            and prior[1].verdict == report.verdict
            and prior[1].received < w.first.picture.ns
            and prior[1].window.last.picture.step < w.first.picture.step
            and prior[0] != provider
            and getattr(self.local, "source", "jev") != getattr(s.monitor, "source", "luna")
        )
        last = w.last.picture
        source = "local_vision" if provider == "jev" else "vision"
        reading = s.supervision._sample(
            "semantic",
            last.step,
            last.ns,
            restart=not consecutive,
            **{source: dict(report.scores).get(report.verdict, 1.0)},
        )
        self.suspicion = (provider, report)
        if not consecutive or not reading or reading.streak < 2:
            return
        self.suspicion = None
        luna = report if provider == "luna" else prior[1]
        s.supervision.arbitrate(
            "semantic",
            reading,
            report=luna,
            verdict=report.verdict,
            windows=[[prior[0], prior[1].number], [provider, report.number]],
        )
