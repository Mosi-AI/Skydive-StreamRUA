"""Evidence and recovery. All methods run at the control owner, never on a model worker."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from time import monotonic_ns as now

from .freshness import recent
from .monitor import Window
from .parallel import approach_conflict, displacement, near_change, surface_changes
from .risk import Incident, Risk

RECAPTURE_NS = 6_000_000_000
PLAN_NS = 15_000_000_000


@dataclass(frozen=True)
class FinalCheck:
    """Astra alone may confirm the result of this particular measured state."""

    seq: int
    window: Window
    sent: int


class Supervision:
    """Short-lived evidence belongs to an action. A repair belongs to an incident."""

    def __init__(self, session):
        self.s = session
        self.risk = Risk()
        self.serial = 0
        self.incident = self.proof = None
        self.checked_grasp = self.followup = None
        self.inspecting = False
        self.end_since = None
        self.caution = self.change = None
        self.reviewed_step = -1
        self.review_times = deque(maxlen=64)
        self.unresolved = None
        self.doubt = None
        self.revisit = False
        self.slip_doubt = False
        self.ruling = self.final_after = None
        self.waiting_pair = False
        self.final_checks = 0
        self.deferred_fault = None

    def boundary(self, *, sampled=False):
        s = self.s
        self.risk.reset(s.owner())
        self.change = self.followup = None
        self.departure = None
        self.proof = None
        self.ruling = self.final_after = None
        self.waiting_pair = False
        self.inspecting = False
        self.end_since = None
        self.doubt = None
        self.revisit = False
        self.slip_doubt = False
        i = self.incident
        if (
            sampled
            and i
            and i.phase == "planning"
            and i.request_key
            and i.request_key != s.owner()
            and i.version == s.version
            and not s.paused
        ):
            # A semantic hold lets a previously authorized motion finish.
            # A reply to its moving frame no longer owns the stationary hand.
            s._cancel(s.current, "recovery observation superseded")
            s._drop_staged("recovery observation superseded")
            s.invalid = True
            self.retry("recovery observation superseded")

    def supersede(self):
        self.final_checks = 0
        self.deferred_fault = None
        if self.incident:
            # A queued repair is authorized only for this incident. Unlike
            # normal transit it cannot be inherited by the next task.
            self.s._cancel(self.s.current, "superseded recovery")
            self.s._discard("superseded recovery")
            self.s.invalid = True
            self._finish("superseded")
        self.caution = self.checked_grasp = self.unresolved = None
        self.s.draft.clear()

    def _finish(self, status):
        i, s = self.incident, self.s
        s.event(
            "incident_end",
            incident_id=i.number,
            status=status,
            kind=i.kind,
            attempts=i.attempts,
            seq=i.seq,
            elapsed_ms=(now() - i.opened_ns) / 1e6,
        )
        self.incident = None
        s.repair_seq = None

    def _sample(self, kind, step, ns, *, restart=False, **evidence):
        s = self.s
        if self.risk.owner != s.owner():
            self.risk.reset(s.owner())
        if restart:
            self.risk.traces.pop(kind, None)
        reading = self.risk.update(s.owner(), kind, step, ns, **evidence)
        if reading is not None:
            s.event(
                "risk",
                key=asdict(s.owner()),
                kind=kind,
                sources=evidence,
                restart=restart,
                reading=asdict(reading),
                mode=s.mode,
            )
        return reading

    def arbitrate(self, kind, sample, *, change=None, report=None, **evidence):
        """Only corroborated, current observations may challenge an executing plan."""
        s = self.s
        key, hand = s.owner(), s.hand.state
        if (
            self.risk.owner != key
            or self.risk.traces.get(kind) is not sample
            or not sample
            or sample.streak < 2
            or not self.risk.corroborated(kind)
            or sample.level != "protect"
            or s.paused
            or s.listening
            or s.waiting
            or s.confirmed
            or s.frozen
            or (report and report.window.key != key)
        ):
            return
        if s.mode == "active":
            # This interlock schedules a fresh decision. It never judges
            # whether the motion or transition is semantically correct.
            s.event(
                "anomaly_arbitration",
                kind=kind,
                key=asdict(key),
                target=s.target,
                choice="HOLD",
                scope="queue" if kind == "semantic" else "controller",
                streak=sample.streak,
                sources=sorted(self.risk.support[kind]),
                line=s.last.line if s.last else None,
                physical=asdict(hand),
            )
        s.event(
            "intervention",
            key=asdict(key),
            mode=s.mode,
            kind=kind,
            level=sample.level,
            **evidence,
        )
        if s.mode == "active":
            if kind == "departure":
                s.displaced_from = evidence["origin"]
                s.displaced_baseline = s.baseline
            self._begin(kind, change=change, report=report)

    def _begin(self, kind, *, change=None, report=None):
        s, i = self.s, self.incident
        if i and i.kind != kind:
            self._finish("superseded_by_evidence")
            i = None
        if i is None:
            self.serial += 1
            i = self.incident = Incident(self.serial, s.version, kind, now())
            s.event(
                "incident",
                incident_id=i.number,
                kind=kind,
                key=asdict(s.owner()),
                window_id=report.number if report else None,
                change=change,
            )
        i.phase, i.after, i.deadline_ns = "observe", s.env.step, now() + RECAPTURE_NS
        i.change, i.started, i.seq = change, False, None
        i.window = report.number if report else None
        i.review_attempted = bool(report)
        i.verdict = report.verdict if report and not report.error else "UNKNOWN"
        if change and not i.attempts and not report:
            s.event(
                "freeze",
                key=asdict(s.owner()),
                incident_id=i.number,
                exposures=[v.picture.step for v in s.views],
                change=change,
            )
        s._cancel(s.current, kind)
        s._drop_staged(kind)
        s.draft.clear()
        if kind == "semantic":
            # A semantic challenge temporarily withholds the queue. Preserve
            # already accepted lines for Astra. Never replay a started line.
            s._transition()
        else:
            s._stop(kind)
        s.invalid, s.frozen, s.waiting = True, True, False
        s.terminal, s.quiet = "OBSERVE", 0
        s.repair_seq = self.caution = None
        s.event(
            "recapture",
            incident_id=i.number,
            kind=kind,
            after=i.after,
            window_id=i.window,
            verdict=i.verdict,
        )

    def retry(self, reason):
        s, i = self.s, self.incident
        if i.attempts >= s.repair_limit:
            self._fail(reason)
        s.draft.clear()
        s.waiting, s.frozen, s.repair_seq = False, True, None
        i.phase, i.seq, i.after = "observe", None, s.env.step
        i.request_key = None
        i.deadline_ns = now() + RECAPTURE_NS
        s.event(
            "recapture",
            incident_id=i.number,
            after=i.after,
            kind=i.kind,
            window_id=i.window,
            verdict=i.verdict,
            reason=reason,
        )

    def _fail(self, reason):
        s = self.s
        if self.incident:
            self._finish("unresolved")
        self.unresolved = reason
        s.event("unresolved", reason=reason, key=asdict(s.owner()))
        s._cancel(s.current, "unresolved")
        s._stop("unresolved")
        s.frozen = True
        raise RuntimeError("Unresolved evidence: " + reason)

    def decline(self, reason):
        """HOLD cannot certify a result. A live session can await a new instruction."""
        s = self.s
        if not s.persistent:
            self._fail(reason)
        if self.incident:
            self._finish("unresolved")
        self.unresolved = reason
        s.waiting, s.invalid, s.terminal = False, True, "HOLD"
        s._halt(reason)

    def loss(self):
        """Encoder safety remains mandatory even with the reviewer disabled."""
        s = self.s
        p = s.hand.state
        if s.speaker:
            s.speaker.cancel()
        s.event(
            "grip_interlock", kind=p.contact, physical=asdict(p), key=asdict(s.owner())
        )
        if s.paused or s.listening or s.confirmed:
            # Speech retains priority. Do not start a recovery under a pending edit.
            s._cancel(s.current, "grip interlock")
            s._stop("grip interlock")
            s.invalid, s.frozen = True, True
            if s.listening and not (s.paused or s.confirmed):
                # A question will not replace the task. A brief dropout can
                # clear before its transcript arrives, so retain the event.
                self.deferred_fault = p.contact
            return
        self._begin(p.contact)

    def _window(self, change=None, stage=""):
        s = self.s
        return s.window_type(
            s.owner(),
            tuple(s.memory.utterances),
            s.last.line if s.last else "",
            *s.views,
            s.hand.state,
            s.target,
            change=change,
            stage=stage,
            recheck=stage == "result" and self.revisit,
            history=tuple(
                f"v{x.version}/{x.seq}/{x.index} {x.line}" for x in s.memory.begun[-5:]
            ),
            upcoming=tuple(x.line for x in list(s.pending)[:2]),
            outcomes=tuple(s.outcomes)[-4:],
        )

    def can_review(self, purpose):
        s = self.s
        observer = s.monitor
        if s.mode == "off" or observer is None or observer.job is not None:
            return False
        # The host and the worker may have different optional budgets.
        limit = s.review_limit
        worker_limit = getattr(observer, "limit", math.inf)
        if purpose != "result":
            limit -= s.limits.reserve_reviews
            worker_limit -= getattr(observer, "reserve", 0)
        return observer.count < min(limit, worker_limit)

    def _offer(self, window):
        return self.can_review(window.purpose) and self.s.monitor.offer(window)

    def _deadline(self):
        """Estimate the time left until a protected line, including queued travel."""
        s = self.s
        if not s.driving:
            return 0.0
        seconds = s.env.remaining()
        last = s.last.move
        for cmd in s.pending:
            if s.sensitive(cmd):
                break
            seconds += s.env.duration(last, cmd.move)
            last = cmd.move
        return seconds * s.scale()

    def _approach(self, exposure):
        s = self.s
        changes = surface_changes(s.baseline, exposure)
        if len(changes) > 1:
            # The loss of support for a planned contact can be clear even
            # when the new object location cannot be identified. Never pick
            # among possible destinations on the planner's behalf.
            origins = {
                pair[0]
                for pair in changes
                if approach_conflict(pair, s.last if s.driving else None, s.pending)
                == 1
            }
            if len(origins) == 1:
                origin = next(iter(origins))
                prior = self.risk.traces.get("departure")
                consecutive = bool(
                    prior
                    and len(s.views) == 2
                    and prior.step == s.views[0].picture.step
                    and self.departure == origin
                )
                self.departure = origin
                if s.mode == "active":
                    self.caution = origin
                sample = self._sample(
                    "departure",
                    exposure.picture.step,
                    exposure.picture.ns,
                    restart=not consecutive,
                    depth=1.0,
                    path=1.0,
                )
                if consecutive:
                    self.arbitrate("departure", sample, origin=origin)
                return
        change = changes[0] if len(changes) == 1 else None
        conflict = approach_conflict(change, s.last if s.driving else None, s.pending)
        if not conflict:
            # Occlusion is an abstention. A negative vote needs an actual
            # observation at the original position or an unrelated path.
            origin = self.caution or (self.change and self.change[0])
            if origin:
                located = displacement(s.baseline, exposure, origin=origin)
                returned = located and math.dist(*located) <= 18
                if returned or (conflict == 0 and math.dist(change[0], origin) <= 8):
                    self._sample(
                        "shift",
                        exposure.picture.step,
                        exposure.picture.ns,
                        depth=0.0 if returned else None,
                        path=conflict,
                    )
                    self.caution = self.change = None
            return
        restart = bool(self.change and not near_change(self.change, change))
        self.change = change
        sample = self._sample(
            "shift",
            exposure.picture.step,
            exposure.picture.ns,
            restart=restart,
            depth=1.0,
            path=conflict,
        )
        if not sample:
            return
        if s.mode == "active":
            self.caution = change[0]
        if sample.streak < 2 or len(s.views) < 2:
            return
        first = displacement(s.baseline, s.views[0])
        if not near_change(first, change):
            return
        remaining = self._deadline()
        times = sorted(self.review_times)
        p95 = times[math.ceil(0.95 * len(times)) - 1] if times else None
        self.arbitrate(
            "shift",
            sample,
            change=change,
            deadline_s=remaining,
            observed_p95_s=p95,
            late=p95 is not None and remaining < p95 + 1 / s.hz,
        )
        if s.mode == "shadow" and sample.streak == 2:
            self._offer(self._window(change))

    def _separation(self, frame):
        s = self.s
        guard = s.hand.separation
        if not guard or s.driving or frame.step <= guard.after:
            return
        v = guard.observe(frame, s.owner())
        s.event(
            "finger_clearance",
            key=asdict(s.owner()),
            exposure=frame.step,
            reading=asdict(v) if v else None,
            corroborated=guard.confirmed,
        )
        if not v:
            return
        if v.clear and (not guard.suspect or guard.confirmed):
            s.hand.separation = None
            s.event(
                "separated", exposure=v.step, margin_mm=v.margin, key=asdict(s.owner())
            )
            return
        # The physical interlock applies even when visual challenges are
        # disabled. Without intervention authority, wait for actual clearance.
        if not v.tight or s.waiting or s.frozen or s.mode != "active":
            return
        reading = self._sample(
            "separation", v.step, v.ns, restart=not guard.confirmed, depth=1.0, grip=1.0
        )
        if guard.confirmed:
            self.arbitrate("separation", reading, margin_mm=v.margin)

    def observe(self):
        s = self.s
        if not s.version or s.paused:
            return
        frame = s.camera.frame
        if (
            frame is None
            or frame.step <= s.seen_step
            or frame.step < s.since
            or not recent(frame, s.env.step, now())
        ):
            return
        s.seen_step = frame.step
        view = s._exposure()
        if s.views:
            if view.picture.ns <= s.views[-1].picture.ns:
                return
            if not recent(s.views[-1].picture, s.env.step, now()):
                # After a camera gap, collect an entirely new pair.
                s.views.clear()
        s.views.append(view)
        if s.displaced_from and s.displaced_baseline and len(s.views) == 2:
            # A displacement blocks the old low contact point, not future
            # use of this part of the workspace after new depth observations.
            a, b = (
                displacement(s.displaced_baseline, v, origin=s.displaced_from)
                for v in s.views
            )
            if near_change(a, b) and max(math.dist(*a), math.dist(*b)) <= 18:
                s.event(
                    "surface_restored",
                    xy=s.displaced_from,
                    exposures=[v.picture.step for v in s.views],
                )
                s.displaced_from = None
                s.displaced_baseline = ()
        if s.listening or s.confirmed:
            return
        self._separation(frame)
        i, hand = self.incident, s.hand.state
        if i and i.phase == "observe":
            if len(s.views) == 2 and s.views[0].picture.step > i.after:
                self._recapture()
            return
        if s.frozen or s.waiting or s.mode == "off":
            return
        if (
            s.hand.depth
            and hand.contact == "free"
            and s.baseline
            and (s.driving or s.pending)
        ):
            self._approach(view)
            return
        if len(s.views) < 2 or s.views[0].picture.ns <= s.reviewed_ns or not hand.grasp:
            return
        returning = any(
            p.transition(s.target) == "prior_load" for p in hand.parts().values()
        )
        # Intact grip is monitored continuously by encoders. Spend visual
        # windows on returns, anomalies and their independent follow-ups.
        weakening = s.views[0].gap_change(view) > 3
        inspect = (returning and self.checked_grasp != hand.grasp.action) or weakening
        if self.followup is not None:
            if s.views[0].picture.step <= self.followup:
                return
            inspect = True
        if (
            hand.contact in ("contact", "carrying")
            and inspect
            and self._offer(self._window(stage="grip"))
        ):
            self.checked_grasp = hand.grasp.action
            self.followup = None

    def _recapture(self):
        s, i = self.s, self.incident
        if s.hand.state.contact == "unknown":
            return
        if i.kind == "separation" and s.hand.separation:
            guard = s.hand.separation
            if not (guard.last and guard.last.tight and guard.confirmed):
                return
        if i.kind == "shift":
            a, b = (displacement(s.baseline, v, origin=i.change[0]) for v in s.views)
            if not near_change(a, b):
                return
            if not near_change(i.change, b):
                s.event(
                    "relocated",
                    incident_id=i.number,
                    previous=i.change,
                    current=b,
                    exposures=[v.picture.step for v in s.views],
                )
                i.change = b
            s.displaced_from = b[0] if math.dist(*b) >= 24 else None
            s.displaced_baseline = s.baseline if s.displaced_from else ()
            review = not i.review_attempted and math.dist(*b) >= 24
            # If an old review is still draining, give the two fresh depth
            # observations directly to Astra, as when review capacity is spent.
            if review and self._offer(self._window(b)):
                i.review_attempted = True
                i.phase = "review"
                i.deadline_ns = now() + RECAPTURE_NS
                # Plan concurrently under a local interlock. No provisional
                # header or line may reach the control queue before review.
                if s.requests < s.max_replies - 1 and i.attempts < s.repair_limit - 1:
                    self._dispatch("candidate")
                return
            reason = "recheck"
        else:
            reason = "recover"
        self._dispatch(reason)

    def _dispatch(self, reason):
        s, i = self.s, self.incident
        if i.attempts >= s.repair_limit or s.requests >= s.max_replies:
            self._fail("recovery budget exhausted")
        i.attempts += 1
        if reason != "candidate":
            i.phase, i.deadline_ns = "planning", now() + PLAN_NS
        s._request(reason)
        i.seq = s.current.seq
        i.request_key = s.owner()
        steps = [v.picture.step for v in s.views]
        s.event(
            "recovery_request",
            incident_id=i.number,
            seq=i.seq,
            kind=i.kind,
            attempt=i.attempts,
            purpose=reason,
            constraint="physical",
            window_id=i.window,
            verdict=i.verdict,
            exposures=steps,
            after=i.after,
            key=asdict(s.owner()),
        )
        if reason == "recheck":
            s.event(
                "recheck",
                seq=i.seq,
                incident_id=i.number,
                window_id=i.window,
                exposures=steps,
                xy=i.change[1],
                constraint="physical",
            )
        if reason in ("recheck", "recover"):
            s._feedback("recapture", incident_id=i.number, observations=steps)

    def _shift_report(self, report):
        s, i = self.s, self.incident
        if not i or i.kind != "shift" or i.phase != "review":
            return
        i.window, i.verdict = report.number, report.verdict
        # No visual vote is necessary to authorize an Astra correction. An
        # explicit disagreement warrants new evidence. An abstention does not.
        latest = (
            displacement(s.baseline, s.views[-1], origin=i.change[0])
            if s.views
            else None
        )
        if (
            report.verdict == "ALIGNED"
            or not near_change(report.window.change, latest)
            or not near_change(i.change, latest)
        ):
            s._cancel(s.current, "disputed approach")
            s.draft.clear()
            s.invalid = True
            self._begin("shift", change=i.change, report=report)
            return
        s.displaced_from = latest[0] if math.dist(*latest) >= 24 else None
        s.displaced_baseline = s.baseline if s.displaced_from else ()
        if not i.seq:
            self._dispatch("repair")
        i.phase, i.deadline_ns = "planning", now() + PLAN_NS
        s.repairs += 1
        s.repair_seq = i.seq
        s.event(
            "repair",
            window_id=i.window,
            seq=i.seq,
            incident_id=i.number,
            attempt=i.attempts,
            constraint="physical",
            change=latest,
        )
        s.release_draft()

    def _grip_report(self, report):
        s = self.s
        a, b = report.window.first, report.window.last
        weakening = min(1.0, max(0.0, a.gap_change(b) / 8))
        reading = self._sample(
            "slip",
            b.picture.step,
            b.picture.ns,
            restart=not self.slip_doubt,
            grip=weakening,
            vision=float(report.verdict == "SLIP"),
        )
        self.slip_doubt = report.verdict == "SLIP" and bool(reading)
        if not self.slip_doubt:
            return
        if reading.streak < 2:
            self.followup = s.env.step
            return
        self.arbitrate("slip", reading, report=report)

    def _reinspect(self, report):
        """A result review is advisory. It cannot interrupt or authorize a plan.

        One doubt may buy another independent view. Even repeated reports by
        the same model go only to the regular final decision, never to an
        anomaly arbitration. The new pair must postdate the last report.
        """
        s = self.s
        negative = not report.error and report.verdict == report.window.verdicts[1]
        if negative:
            self.doubt = report
        else:
            self.doubt = None
        if self.revisit or not negative:
            self.final_after = s.env.step
        self.revisit = True
        s.views.clear()
        s.since = s.env.step + 1
        s.event(
            "reinspect",
            window_id=report.number,
            verdict=report.verdict,
            after=s.env.step,
            key=asdict(s.owner()),
        )

    def review(self):
        s = self.s
        if not s.monitor:
            return
        report = s.monitor.poll()
        if not report:
            return
        w, stamp = report.window, now()
        reason = report.reject_reason(
            s.owner(), s.reviewed_ns, stamp, previous_step=self.reviewed_step
        )
        if reason in ("", "unavailable") and (s.listening or s.paused or s.waiting):
            reason = "interlocked"
        if reason in ("", "unavailable") and (w.purpose == "result") != self.inspecting:
            reason = "phase_changed"
        if (
            s.mode == "active"
            and reason in ("", "unavailable")
            and w.purpose == "approach"
            and not (
                self.incident
                and self.incident.phase == "review"
                and self.incident.kind == "shift"
            )
        ):
            reason = "phase_changed"
        if (
            w.purpose == "semantic"
            and not reason
            and (not s.watch or not s.watch.eligible(s))
        ):
            reason = "interlocked"
        if not reason and not recent(s.camera.frame, s.env.step, stamp):
            reason = "camera_stale"
        if not reason:
            s.reviewed_ns = w.last.picture.ns
            self.reviewed_step = w.last.picture.step
            self.review_times.append((report.received - report.sent) / 1e9)
        s.event(
            "review",
            window_id=report.number,
            key=asdict(w.key),
            current=asdict(s.owner()),
            verdict=report.verdict,
            drop=reason,
            mode=s.mode,
            purpose=w.purpose,
            sent_ns=report.sent,
            received_ns=report.received,
            error=report.error,
            exposures=[w.first.picture.step, w.last.picture.step],
        )
        if w.purpose == "semantic":
            if s.watch:
                s.watch.receive(s, "luna", report, reason)
            return
        if reason in ("expired", "camera_stale", "interlocked") and not s.paused:
            # Retire this request without treating its result as evidence. A
            # progress question must not leave a still-current review wedged.
            i = self.incident
            if w.purpose == "result" and self.inspecting:
                self.inspecting = False
                self.doubt = None
                s.views.clear()
                s.since = s.env.step + 1
            elif w.purpose == "approach" and i and i.phase == "review":
                s._cancel(s.current, reason)
                s.invalid = True
                self.retry(reason)
            return
        if reason not in ("", "unavailable") or s.listening or s.paused or s.waiting:
            return
        if w.purpose == "result":
            self.inspecting = False
            if s.mode == "active":
                self._reinspect(report)
            else:
                self.revisit = True
        elif w.purpose == "approach":
            if s.mode == "active":
                self._shift_report(report)
        elif not reason and report.verdict != "UNKNOWN":
            self._grip_report(report)
        else:
            self.followup = None
            self.slip_doubt = False

    def ready(self, *, fresh=True):
        """Only stability and freshness. The task may end with a held item."""
        s = self.s
        return bool(
            not s.driving
            and not s.pending
            and len(s.views) == 2
            and s.hand.settled(s.views)
            and s.views[0].picture.step < s.views[1].picture.step
            and s.views[0].picture.ns < s.views[1].picture.ns
            and (not fresh or s.views[0].picture.ns > s.reviewed_ns)
            and recent(s.views[0].picture, s.env.step, now())
            and recent(s.camera.frame, s.env.step, now())
        )

    def _bind_result(self, after):
        s = self.s
        window = self._window(stage="result")
        if not self.ready() or not (
            after
            < window.first.picture.step
            < window.last.picture.step
            == s.current.picture.step
        ):
            self._fail("final decision lacks fresh measurements")
        self.final_checks += 1
        self.ruling = FinalCheck(s.current.seq, window, s.current.created)
        s.quiet, s.frozen = 0, True
        s.event(
            "astra_final_request",
            advisory=self.doubt.number if self.doubt else None,
            seq=s.current.seq,
            after=after,
            key=asdict(window.key),
            target=s.target,
            physical=asdict(window.physical),
            exposures=[window.first.picture.step, window.last.picture.step],
        )

    def _matches_result(self, check):
        """Check actual control ownership and measurements independently of RGB age."""
        s = self.s
        return bool(
            check
            and s.current
            and check.seq == s.current.seq
            and s.current.version == s.version
            and not (
                s.current.cancel.is_set()
                or s.invalid
                or s.paused
                or s.listening
                or s.waiting
                or s.confirmed
                or s.driving
                or s.pending
            )
            and check.window.key == s.owner()
            and check.window.target == s.target
            and check.window.physical.consistent(s.hand.state)
        )

    def current_result(self, check):
        return (
            self._matches_result(check)
            and now() - check.sent <= PLAN_NS
            and self.ready(fresh=False)
        )

    def _keep_ready(self, check):
        """A camera conversion gap is not evidence of motion.

        Carry no permission to act or complete through the gap. Revalidate
        every sample against the original binding and deadline. A real
        physical change invalidates KEEP immediately.
        """
        s = self.s
        if not self._matches_result(check):
            if self.ruling:
                self._fail("stale or incomplete final decision")
            self._fail("physical state changed before completion")
        if now() - check.sent > PLAN_NS:
            self._fail("final observation timed out")
        if not self.ready(fresh=False):
            if not self.waiting_pair:
                s.event(
                    "final_camera_wait",
                    seq=check.seq,
                    exposures=[v.picture.step for v in s.views],
                )
            self.waiting_pair = True
            s.quiet = 0
            return False
        if self.waiting_pair:
            s.event(
                "final_camera_ready",
                seq=check.seq,
                exposures=[v.picture.step for v in s.views],
            )
        self.waiting_pair = False
        return True

    def decide(self, line):
        """Consume an entire single-word answer, never a streaming prefix."""
        s, check = self.s, self.ruling
        if (
            not check
            or not s.current
            or not s.current.ended
            or s.current.text.strip() != line
        ):
            self._fail("stale or incomplete final decision")
        if line == "KEEP":
            if not self._keep_ready(check):
                return
        elif not self.current_result(check):
            self._fail("stale or incomplete final decision")
        self.ruling = None
        if line == "HOLD":
            self.decline("Astra declined to confirm the result")
            return
        if line == "OBSERVE":
            s.frozen = False
            s.terminal = "VERIFY"
            self.final_after = s.env.step
            s.views.clear()
            s.since = s.env.step + 1
            return
        if line != "KEEP":
            self._fail("invalid final decision")
        self.proof = check
        s.frozen = False
        s.verified_seq = s.last.seq if s.last else None
        s.terminal = "END"
        s.event(
            "result_confirmed",
            authority="astra",
            seq=check.seq,
            key=asdict(s.owner()),
            target=s.target,
            physical=asdict(s.hand.state),
        )
        if self.incident:
            self._finish("verified")

    def after_tick(self):
        """Complete only after verification on the running clock, never in a blocking epilogue."""
        s, i = self.s, self.incident
        if s.paused or s.listening or s.confirmed:
            return
        if s.hand.separation:
            s.quiet = 0
            if s.driving or s.waiting or s.frozen:
                s.hand.separation.started = now()
            elif now() - s.hand.separation.started > RECAPTURE_NS:
                self._fail("finger clearance remains unconfirmed")
        if i and i.phase in ("observe", "review", "planning") and now() > i.deadline_ns:
            if i.phase == "review":
                # Never wait for a reviewer to release a protected proposal.
                # Discard speculation and let Astra inspect a newer pair.
                s.monitor.cancel.set()
                s._cancel(s.current, "approach review timeout")
                s.invalid = True
                self.retry("approach review timeout")
                return
            self._fail("fresh evidence or a validated correction did not arrive")
        if self.ruling and now() - self.ruling.sent > PLAN_NS:
            self._fail("Astra final decision timed out")
        if self.ruling and self.waiting_pair:
            self.decide(s.current.text.strip())
            return
        if self.proof:
            if self._keep_ready(self.proof):
                s.quiet = s.settle
            return
        if s.frozen:
            s.quiet = 0
            return
        verifying = s.terminal == "VERIFY"
        if verifying and (
            s.waiting
            or s.driving
            or s.pending
            or s.invalid
            or s.env.step - s.after < s.settle
        ):
            return
        if (not verifying and s.quiet < s.settle) or self.unresolved:
            return
        if self.end_since is None:
            self.end_since = now()
        elapsed = now() - self.end_since
        if elapsed > RECAPTURE_NS + PLAN_NS:
            self._fail("final inspection unavailable")
        # Independent review is optional. It cannot veto adjudication, stall
        # the owner indefinitely or hold up an already confirmed result.
        available = (
            s.mode == "active"
            and self.can_review("result")
            and self.final_after is None
            and not self.final_checks
            and elapsed <= RECAPTURE_NS
        )
        s.quiet = s.settle - 1
        if self.inspecting and elapsed <= RECAPTURE_NS:
            return
        if self.inspecting:
            self.inspecting = False
            s.monitor.cancel.set()
            self.final_after = s.env.step
            s.views.clear()
            s.since = s.env.step + 1
            return
        if available:
            if self.ready():
                self.inspecting = self._offer(self._window(stage="result"))
            if self.inspecting:
                return
        if s.mode == "shadow" and s.monitor and not self.revisit and self.ready():
            self._offer(self._window(stage="result"))
            self.revisit = True
        after = self.final_after if self.final_after is not None else s.after
        if self.ready() and s.views[0].picture.step > after:
            if s.requests >= s.max_replies or self.final_checks >= s.repair_limit + 1:
                self._fail("Astra final decision budget exhausted")
            s._request("confirm")
            self._bind_result(after)
        elif elapsed > RECAPTURE_NS * 2:
            self._fail("no fresh physical evidence for final decision")

    def accept(self, cmd):
        s, i = self.s, self.incident
        if not i or i.phase != "planning" or i.seq != cmd.seq or i.version != s.version:
            raise ValueError("No current correction authority")
        if i.kind == "shift":
            if not s.views or not recent(s.camera.frame, s.env.step, now()):
                raise ValueError("No current depth evidence for revised approach")
            latest = displacement(s.baseline, s.views[-1], origin=i.change[0])
            if not near_change(latest, i.change):
                raise ValueError("Revised approach is stale")
        why = s._blocked(cmd)
        if why:
            raise ValueError(why)
        if s.current.kind == "recheck":
            s.event("recheck_confirmed", seq=i.seq, xy=i.change[1])
        if s.hand.depth and s.views:
            s.baseline = s.views[-1].surfaces
        i.phase = "queued"
        s.frozen = False
        s.event("correction_accepted", incident_id=i.number, seq=i.seq, kind=i.kind)

    def executed(self, cmd):
        s, i = self.s, self.incident
        if not i or i.phase != "queued" or i.seq != cmd.seq or i.started:
            return
        i.started = True
        i.phase = "acting"
        if i.kind == "semantic" and s.watch:
            s.watch.next_local = 0
        s.event(
            "correction_tick",
            incident_id=i.number,
            seq=i.seq,
            kind=i.kind,
            index=cmd.index,
        )
        if s.repair_seq == cmd.seq:
            s.event(
                "repair_start",
                seq=i.seq,
                incident_id=i.number,
                attempt=i.attempts,
                control_step=s.env.step,
            )
            s.repair_seq = None
        s._feedback(
            "correction_started", incident_id=i.number, seq=cmd.seq, index=cmd.index
        )

    def progress(self):
        i, s = self.incident, self.s
        p = s.hand.state
        if not i or i.phase != "acting" or i.kind == "semantic":
            return
        if i.kind == "separation":
            if not s.hand.separation and p.contact == "free":
                self._finish("withdrawn")
            return
        # Only report restoration of physical contact. The object label is
        # an intent-derived hypothesis and cannot certify a task result.
        if p.contact == "carrying" and p.grasp and p.grasp.action[1] >= i.seq:
            self._finish("grip_restored")
