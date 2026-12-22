"""Single-writer execution loop. Models see immutable observations and actual history."""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from dataclasses import asdict

from ..pipeline import Pipeline
from ..protocol import Action, Memory
from ..session import now
from .config import DEFAULT_TIMEOUTS, UNLIMITED
from .freshness import recent
from .jev import MAX_AGE_NS as INTENT_NS
from .jev import QUEUE_AGE_NS, Context
from .monitor import Exposure, Owner, Window
from .physical import MultiHand, PhysicalMemory
from .recovery import RECAPTURE_NS, Supervision


class History(Memory):
    """Bounded public checkpoints for a fresh model thread after eviction.

    Retain the first user request and recent versions plus the provenance of
    every live load and last release. No score, scene metadata or future input.
    """

    def __init__(self):
        super().__init__(retain=32)
        self.checkpoints = {}

    @staticmethod
    def origins(physical):
        return {
            load.action[0]
            for part in physical.parts().values()
            for load in (part.grasp, part.last_release)
            if load
        }

    def remember(self, version, text, physical):
        self.hear(version, text)
        self.checkpoints[version] = {"version": version, "speech": text}
        pinned = {1, *self.origins(physical)}
        for key in tuple(self.checkpoints):
            if key <= version - 64 and key not in pinned:
                del self.checkpoints[key]

    def executed(self, command, outcome):
        entry = self.checkpoints.get(command.version)
        if entry:
            entry.setdefault("first_outcome", outcome)
            entry["last_outcome"] = outcome

    def recall(self, physical):
        earliest = self.first_version
        old = [number for number in self.checkpoints if number < earliest]
        select = {1, *old[-4:], *self.origins(physical)}
        return tuple(self.checkpoints[n].copy() for n in old if n in select)


class _Stopped(Exception):
    """Cross-thread stop requests are executed only by the physics owner."""


class Runtime(Pipeline):
    """Live robot control. Borrow workers, sensors and recording sinks from the caller.

    A user may interrupt at any time. With persistent=True a confirmed task
    leaves the hand under control and the microphone open for the next turn.
    """

    window_type = Window

    def __init__(
        self,
        root,
        scene,
        env,
        model,
        mic,
        log,
        camera,
        *,
        arbiter,
        hand=None,
        speaker=None,
        dialogue=None,
        monitor=None,
        watch=None,
        mode="active",
        commit="line",
        limits=UNLIMITED,
        timeouts=DEFAULT_TIMEOUTS,
        persistent=True,
    ):
        if commit not in ("line", "turn") or mode not in ("active", "shadow", "off"):
            raise ValueError("Invalid execution mode")
        if dialogue and not speaker:
            raise ValueError("Dialogue needs an audio sink")
        super().__init__(root, scene, env, model, mic, log, camera)
        self.memory = History()
        self.outcomes = deque(maxlen=12)
        self.limits, self.timeouts = limits, timeouts
        self.max_replies = limits.allowance("planner")
        self.repair_limit = limits.allowance("repairs")
        self.review_limit = limits.allowance("reviews")
        self.patrol_limit = limits.allowance("patrols")
        if dialogue and limits.replies is not None:
            dialogue.limit = min(dialogue.limit, limits.replies)
        self.persistent = persistent
        self._stop_requested = threading.Event()
        self._progress_ns = self._intent_ns = self._input_ns = None
        self._progress_hand = None
        self._idle = False
        self.watch, self.dialogue = watch, dialogue
        self.heard = []
        self.resolving = None
        self._waiting_turns = deque()
        self.speaker = speaker
        self.monitor = monitor if mode != "off" else None
        self.mode, self.commit = mode, commit
        self.turn_id = self.epoch = self.requests = self.repairs = 0
        self.episode = str(now())
        self.target = ""
        self.repair_seq = None
        self.frozen = False
        self.arbiter, self.context = arbiter, None
        self.edit = self.locked_suffix = None
        self.wait_key = self.notified = None
        self.vision_wait = None
        self.last_spoken = self.wait_started = 0
        if hand is None:
            hand = MultiHand() if hasattr(env, "read_hands") else PhysicalMemory()
        self.hand = hand
        self.targets = {}
        self.since = self.reviewed_ns = self.seen_step = -1
        self.views = deque(maxlen=2)
        self.baseline = ()
        self.displaced_from = None
        self.displaced_baseline = ()
        self.staged, self.draft = [], []
        self.supervision = Supervision(self)
        self.supervision.boundary()

    def _more_speech(self):
        # Future user input is unknown. It cannot be a condition for success.
        return False

    def _state(self):
        return {
            "physical": asdict(self.hand.state),
            "terminal": getattr(self.env, "terminated", lambda: False)(),
        }

    def _ready(self):
        """Wait for live input on the regular control clock."""

    def _before_control(self):
        """Optional environment event source, never part of a model request."""

    def _after_control(self, done):
        # An END is adjudicated from new observations by Supervision.
        # OBSERVE and NEXT continue through the shared stream scheduler.
        pass

    def stop(self):
        """Out-of-band operator stop, including during prefill or a model call."""
        self._stop_requested.set()

    def _check_running(self):
        if self._stop_requested.is_set():
            raise _Stopped
        stamp, request = now(), self.current
        if (
            request
            and not request.ended
            and not request.cancel.is_set()
            and stamp - request.created > self.timeouts.request * 1e9
        ):
            raise TimeoutError("Planner response timeout")
        if self.resolving and self._intent_ns and stamp - self._intent_ns > INTENT_NS:
            raise TimeoutError("Intent response timeout")
        if (
            self.listening
            and self._input_ns
            and stamp - self._input_ns > self.timeouts.speech * 1e9
        ):
            raise TimeoutError("Unfinished speech input")
        if self._idle or self.paused or not self.version:
            self._progress_ns = None
            return
        # Dispatches, plan churn and camera ticks are not physical progress.
        current, prior = self.hand.state, self._progress_hand
        if self._progress_ns is None or prior is None or current.progressed(prior):
            self._progress_hand, self._progress_ns = current, stamp
        elif stamp - self._progress_ns > self.timeouts.progress * 1e9:
            raise TimeoutError("No measured physical progress")

    def _settled(self):
        if (
            self._idle
            or not super()._settled()
            or not self.supervision.current_result(self.supervision.proof)
        ):
            return False
        if not self.persistent:
            return True
        self.event("task_settled")
        self._idle = True
        self._conclusion(drain=False)
        return False

    def _exposure(self):
        # Bind proprioception to this read, even if rendering is asynchronous.
        return Exposure.read(
            self.camera, self.env, hand=self.hand.state, depth=self.hand.depth
        )

    def _feedback(self, reason, **facts):
        if self.dialogue:
            self.dialogue.offer(self, reason, facts)

    def owner(self):
        cmd = self.last
        return Owner(
            self.episode,
            self.version,
            self.epoch,
            cmd.version if cmd else 0,
            cmd.seq if cmd else 0,
            cmd.index if cmd else -1,
            "motion" if self.driving else "hold",
            self.hand.state.transition(self.target),
        )

    def _execution(self, status):
        a = self.last
        # The last commanded line can differ significantly from what the
        # device achieved, especially under contact. Retain endpoint readings
        # for interrupted and completed segments, including the holding side.
        measured = []
        for name, part in self.hand.state.parts().items():
            xyz = ",".join(f"{v:.1f}" for v in part.tcp_mm)
            side = f"{name} " if name else ""
            measured.append(
                f"{side}TCP({xyz}) gap {part.gap_mm:.1f} mm grip {part.contact}"
            )
        record = (
            f"v{a.version}/{a.seq}/{a.index} {status} at tick {self.env.step}: "
            f"sent {a.line}, measured {' | '.join(measured)}"
        )
        self.outcomes.append(record)
        self.memory.executed(a, record)
        self.event(
            "execution_outcome",
            seq=a.seq,
            index=a.index,
            owner=a.version,
            status=status,
            physical=asdict(self.hand.state),
        )

    def _record(self, hold, begin, end):
        before = self.hand.state
        command = None if hold else self.last
        after = self.hand.update(
            self.env,
            command,
            self.targets.get(command.version, "") if command else "",
            getattr(self.camera, "frame", None),
            now(),
        )
        super()._record(hold, begin, end)
        if not hold and not self.driving:
            self._execution(
                "failed" if getattr(self.env, "failed", lambda: False)() else "ended"
            )
        if self.watch and after.grasp and hasattr(self.env, "hand_pixel"):
            self.watch.remember(after.step, self.env.hand_pixel(after.tcp_mm))
        if before.grasp and after.contact == "withdraw" and self.hand.separation:
            self.event(
                "release_check",
                physical=asdict(after),
                reference=getattr(self.camera.frame, "step", None),
                held_width=self.hand.held_width,
            )
        if after.custody() != before.custody():
            self.event(
                "contact",
                previous=before.contact,
                physical=asdict(after),
                transition=after.transition(self.target),
            )
            if after.contact == "contact":
                self.displaced_from = None
                self.displaced_baseline = ()

    def _transition(self, *, sampled=False):
        self.epoch += 1
        # A cancellation between ticks cannot take ownership of the preceding exposure.
        self.since = self.env.step if sampled else self.env.step + 1
        self.views.clear()
        self.supervision.boundary(sampled=sampled)
        if self.monitor:
            self.monitor.pending = None
            if getattr(self.monitor, "job", None) is not None:
                # Every camera pair belongs to the previous control epoch.
                # A cancellation may take a network round trip to drain.
                self.monitor.cancel.set()
        if self.watch:
            self.watch.retire(self)

    def _stop(self, why):
        self.vision_wait = None
        moving = self.driving
        super()._stop(why)
        if moving:
            self._execution("interrupted")
        else:
            self.memory.status = (
                "No motion in progress. Holding the last control target and drive."
            )
        self._transition()

    def inputs(self):
        for p in self.mic.poll():
            if p.kind == "speech" and p.version == self.turn_id + 1:
                # Microphone ownership changes immediately. A finalized turn
                # still needs a decision, e.g. a stop followed by a question.
                self.listening, self.onset = p.version, None
                self._input_ns = p.ns
            if p.version != self.listening or p.version != self.turn_id + 1:
                raise RuntimeError("Out-of-order speech input")
            if p.kind == "speech":
                self.event("speech", turn_id=p.version, clip=p.version, start_ns=p.ns)
            elif p.kind == "partial":
                self.event("partial", turn_id=p.version, text=p.text, ready_ns=p.ns)
            elif p.kind == "onset":
                if self.dialogue:
                    self.dialogue.cancel()
                if self.speaker:
                    self.speaker.cancel()
                self.onset = p.ns
                self.quiet = 0
                # Listening alone interlocks queued grip changes and GUARD.
                self.event("onset", turn_id=p.version, onset_ns=p.ns)
                if self.dialogue:
                    self.dialogue.listen(self)
            elif p.kind == "final" and p.onset == self.onset:
                self._final(p)
            else:
                raise ValueError("Missing onset or unknown ASR event")

    def _final(self, packet):
        """Interlock speech until Jev interprets the transcript. No ASR heuristics."""
        self.turn_id = packet.version
        if self.resolving is not None:
            self._waiting_turns.append(packet)
            self.event("intent_buffered", turn_id=packet.version, final_ns=packet.ns)
            return
        self._interpret(packet)

    def _interpret(self, packet):
        # Submit only once the preceding decision is known. Re-snapshot
        # measured contact here and do not expose a later turn as history.
        self.heard.append(packet.text)
        del self.heard[:-12]
        self._intent_ns = now()
        if not self.arbiter:
            self.supervision._fail("no intent interpreter")
        snapshot = Context(
            packet.version,
            self.owner(),
            now(),
            packet.text,
            self.target,
            self.memory.utterances[-1] if self.memory.utterances else "",
            tuple(
                f"v{a.version}/{a.seq}/{a.index} {a.line}"
                for a in self.memory.begun[-4:]
            ),
            self.hand.state,
            bool(self.driving or self.pending),
            self.paused,
            tuple(a.line for a in list(self.pending)[:3]),
            tuple(self.heard[-7:-1]),
            tuple(self.outcomes)[-4:],
        )
        self.resolving = packet
        self.event(
            "arbitration_request",
            turn_id=snapshot.turn,
            key=asdict(snapshot.key),
            submitted_ns=snapshot.ns,
            mode=self.arbiter.mode,
            evidence=snapshot.prompt(),
            physical=asdict(snapshot.hand),
            utterance=packet.text,
            prior_goal=snapshot.prior_goal,
            protocol="intent",
        )
        self.arbiter.offer(snapshot)

    def _arbitrate(self):
        if not self.arbiter:
            return
        answer = self.arbiter.poll()
        if answer is None:
            return
        snap = answer.context
        current = self.owner()
        packet = self.resolving
        live = bool(
            packet
            and packet.version == snap.turn
            and packet.text == snap.text
        )
        newer = live and self.listening > snap.turn
        reason = (
            answer.reject_reason(current, snap.turn, now())
            if live
            else "owner_changed"
        )
        # A language decision remains associated with its speech turn while
        # the arm moves. Only the original owner can inherit a queue permission.
        late = now() - snap.ns > QUEUE_AGE_NS
        planning = bool(
            not reason
            and answer.intent == "task"
            and (getattr(answer, "plan_only", False) or late or newer)
        )
        applied = (
            not (reason or planning)
            and self.arbiter.mode == "active"
            and current == snap.key
        )
        self.event(
            "arbitration",
            key=asdict(snap.key),
            current=asdict(current),
            turn_id=snap.turn,
            choice=answer.choice,
            scores=dict(answer.scores),
            label=answer.label,
            reference=answer.reference,
            boundary_scores=[dict(d) for d in answer.boundary_scores],
            scope=answer.scope,
            scope_scores=dict(answer.scope_scores),
            route=getattr(answer, "route", ""),
            route_scores=dict(getattr(answer, "route_scores", ())),
            plan_only=planning,
            queue_expired=late,
            confidence=answer.confidence,
            mode=self.arbiter.mode,
            submitted_ns=snap.ns,
            sent_ns=answer.sent,
            received_ns=answer.received,
            drop=reason,
            error=answer.error,
            applied=applied,
            intent=answer.intent if not reason else "unresolved",
        )
        if not live:
            return
        self.resolving = None
        self._intent_ns = None
        if not newer:
            self.listening = 0
            self._input_ns = None
        kind = answer.intent if not reason else "unresolved"
        if kind != "progress":
            self.supervision.supersede()
            if self.terminal in ("VERIFY", "HOLD"):
                self.terminal = None
            if kind == "task":
                self.target = answer.target
            self._progress_ns = None
            self._idle = False
            self.version += 1
            self.memory.remember(self.version, packet.text, self.hand.state)
            self.replies = 0
            self._transition()
            self._drop_staged("speech")
            self.frozen = False
            self.repair_seq = None
            self.context = answer if not (reason or planning) else None
            self.edit = answer.choice if applied else None
            self.locked_suffix = None
        hand = self.hand.state
        self.event(
            "final",
            turn_id=snap.turn,
            intent=kind,
            text=packet.text,
            final_ns=packet.ns,
            onset_ns=packet.onset,
            physical=asdict(hand),
            transition=hand.transition(self.target),
            target=self.target,
        )
        was_paused = self.paused
        if kind == "task":
            if planning:
                # No inherited permission or candidate object identity. A new,
                # independently checked plan is required from the visual planner.
                self._stop("fresh plan requested without queue authority")
            self.baseline = ()
            live = {c.version for c in self.pending}
            if self.last:
                live.add(self.last.version)
            self.targets = {v: t for v, t in self.targets.items() if v in live}
            self.targets[self.version] = self.target
            self.paused = False
            if was_paused:
                self.event("resumed", turn_id=snap.turn, physical=asdict(hand))
            if self.driving and self.hand.blocked(self.last):
                self._stop("current motion violates physical constraints")
            if answer.choice == "REPLACE" or not applied:
                self.locked_suffix = self.version
            self.waiting = True
            self.confirmed = packet
        elif kind == "progress" and self.supervision.deferred_fault:
            self.supervision._begin(self.supervision.deferred_fault)
            self.supervision.deferred_fault = None
        elif kind != "progress":
            self.confirmed = None
            self._cancel(self.current, kind)
            self._stop(kind)
            self.paused, self.waiting = True, False
            self.terminal = "HOLD"
            self.event(
                "paused", turn_id=snap.turn, reason=kind, physical=asdict(hand)
            )
        if reason:
            if not self.persistent and not newer:
                self.supervision._fail("unresolved Jev interpretation: " + reason)
            # A live user can clarify without resetting contact memory or the clock.
            self.supervision.unresolved = reason
            self.event("intent_unresolved", turn_id=snap.turn, reason=reason)
        if newer:
            # A question can preserve the preceding task or pause. Suppress
            # old replies and queue permissions until the last edit resolves.
            if self._waiting_turns:
                self._interpret(self._waiting_turns.popleft())
            return
        evidence = {}
        if kind == "progress" and self._idle and self.supervision.proof:
            evidence = self._adjudication(self.supervision.proof)
        self._feedback(
            "speech", intent=kind, edit=None if reason else answer.choice, **evidence
        )

    def _wait_feedback(self):
        """One interruptible status per wait, backed by actual controller state."""
        if not self.dialogue:
            return
        i = self.supervision.incident
        key = None
        if self.version and not (self.driving or self.paused or self.listening):
            if self.hand.separation and not i:
                key = ("separation", self.epoch)
            elif self.vision_wait is not None:
                key = ("camera", self.epoch)
            elif i and i.phase in ("observe", "review", "planning"):
                # A camera recapture and the ensuing request share one pause.
                key = ("incident", i.number, self.epoch)
            elif (
                self.supervision.inspecting
                or self.supervision.ruling
                or (self.supervision.end_since and not self.supervision.proof)
            ):
                key = ("result", self.epoch)
            elif (
                self.current
                and not self.current.ended
                and not self.invalid
                and not self.current.cancel.is_set()
                and self.current.kind != "prefill"
                and (not self.pending or self.waiting or self.locked_suffix)
            ):
                key = ("plan", self.current.seq)
        stamp = now()
        if self.wait_key != key:
            if self.wait_key and hasattr(self.speaker, "cancel_status"):
                self.speaker.cancel_status()
            if not (self.wait_key and key):
                self.wait_started = stamp
                self.notified = None
            self.wait_key = key
        if not key:
            return
        gated = bool(getattr(self.dialogue, "gate", None))
        delay = 1_800_000_000 if key[0] == "result" else 1_000_000_000
        elapsed = stamp - self.wait_started
        # Start the local decision while the pause is still developing. A
        # single later check can reconsider silence during a prolonged pause.
        if gated:
            delay -= 350_000_000
        reconsider = gated and self.notified == "silent" and elapsed >= 3_000_000_000
        if (
            (self.notified is None or reconsider)
            and elapsed >= delay
            and stamp - self.last_spoken >= 3_000_000_000
            and not getattr(self.speaker, "busy", False)
            and not getattr(self.dialogue, "job", None)
            and not getattr(self.dialogue, "gating", None)
        ):
            self.notified = "last" if reconsider else "first"
            self._feedback("wait", wait=key, elapsed_ms=elapsed / 1e6)

    def _prompt(self, picture, *, reason, restored):
        text = super()._prompt(picture, reason=reason, restored=restored)
        if reason == "prefill":
            return text
        hand = self.hand.state
        i = self.supervision.incident
        guard = self.hand.separation
        data = {
            "request": reason,
            "version": self.version,
            "jev_edit": self.context.choice if self.context else None,
            "target": self.target,
            "physical": asdict(hand),
            "transition": hand.transition(self.target),
            "execution_outcomes": tuple(self.outcomes),
            "pending_clearance": guard is not None,
            "old_contact_interlock_mm": self.displaced_from,
            "clearance": asdict(guard.last) if guard and guard.last else None,
            "exposures": [v.picture.step for v in self.views],
        }
        if retained := self.memory.recall(hand):
            data["earlier_checkpoints"] = retained
        if reason in ("candidate", "recover", "repair", "recheck", "confirm"):
            # Give the planner both samples that justified this request. RGB
            # remains the latest view. Preserve each encoder's own timestamp.
            data["recent_observations"] = [
                {
                    "step": v.picture.step,
                    "encoder_step": v.sampled_step,
                    "sensors": v.picture.sensors,
                    "encoders": v.picture.encoders,
                    "gap_mm": v.gap_mm,
                    "tcp_z_mm": v.tcp_z_mm,
                }
                for v in self.views
            ]
        if reason == "confirm" and self.supervision.doubt:
            report = self.supervision.doubt
            data["review_advisory"] = {
                "verdict": report.verdict,
                "window": report.number,
            }
        if i:
            data["incident"] = {
                "id": i.number,
                "kind": i.kind,
                "attempt": i.attempts,
                "advisory": i.verdict or None,
                "anonymous_displacement": i.change,
            }
        text += "\n" + json.dumps(data, ensure_ascii=False)
        text += (
            "\nChoose the task transition, recovery and every motion from the latest request, "
            "actual execution and fresh observations. A grasp identity is a hypothesis. "
            "An intent edit cannot change a physical contact. Reviewers can raise doubts only. "
            "Prefix a complete motion line with GUARD whenever it changes any jaw drive. "
            "GUARD is also available for other sensitive motions. "
            + self.hand.constraints
        )
        if syntax := getattr(self.env, "syntax", None):
            text += f" Syntax: {syntax}. Guarded syntax: GUARD {syntax}."
        if reason == "speech" and not self.context:
            text += (
                " No queue authority was inherited. Issue REPLACE for any new motion."
            )
        if guard:
            text += guard.constraints
        if reason == "confirm":
            text += (
                "\nFinal decision. No motion is outstanding. Inspect the requested outcome. "
                "KEEP alone certifies completion. REPLACE issues a correction. "
                "OBSERVE requests new evidence. HOLD declines confirmation."
            )
        elif reason in ("candidate", "recover", "repair", "recheck"):
            text += (
                "\nThis is reassessment of the same user request. REPLACE issues your revision. "
                "OBSERVE requests fresh evidence. HOLD declines action."
            )
            if i and i.kind == "semantic":
                text += " KEEP preserves the existing authorized plan."
        return text

    def _request(self, reason):
        p = self.hand.state
        if reason == "speech":
            # Merge any grip fault that occurred during speech into the
            # new task's first request. Do not send a competing old repair.
            lost = p.contact in ("empty", "lost")
            if (
                p.contact == "unknown"
                or not recent(self.camera.frame, self.env.step, now())
                or (lost and len(self.views) < 2)
            ):
                self.frozen = True
                self._await_view()
                return
            self._view_restored()
            self.frozen = False
            self.baseline = self._exposure().surfaces if self.hand.depth else ()
        if self.requests >= self.max_replies:
            if (
                reason == "observe"
                and self.terminal == "END"
                and not self.invalid
                and self.last
            ):
                # A completed program may settle for independent result inspection.
                self.verified_seq = self.last.seq
                self.event(
                    "planner_limit", seq=self.last.seq, reason="post-END inspection"
                )
                return
            raise RuntimeError("Planner budget exhausted")
        self.requests += 1
        self._drop_staged("superseded")
        super()._request(reason)
        if (
            reason == "speech"
            and self.edit in ("KEEP", "APPEND")
            and not self.locked_suffix
        ):
            self.waiting = False

    def collect(self):
        # A new utterance may be an edit or a question. Keep the transport
        # buffered while interpreting it, without losing a valid final ruling.
        if self.listening and (
            self.resolving or self.supervision.ruling or self.confirmed
        ):
            return
        super().collect()

    def _drop_staged(self, why):
        if self.staged:
            self.event(
                "unstage", seq=self.current.seq, count=len(self.staged), reason=why
            )
            self.staged.clear()

    def _reject(self, err):
        ruling = self.supervision.ruling
        self._drop_staged("invalid")
        super()._reject(err)
        i = self.supervision.incident
        if (
            i
            and self.current.seq == i.seq
            and i.phase in ("review", "planning", "queued")
        ):
            self.supervision.retry(str(err))
        elif ruling or self.current.kind == "confirm":
            self.supervision._fail("invalid final decision")

    def release_draft(self):
        draft, self.draft = self.draft, []
        try:
            for row in draft:
                self._consume(*row)
        except ValueError as exc:
            self._reject(exc)

    def _consume(self, text, final, received):
        i = self.supervision.incident
        if self.current.kind == "candidate" and i and i.phase == "review":
            if sum(len(row[0]) for row in self.draft) + len(text) > 8192:
                raise ValueError("Oversized correction draft")
            self.draft.append((text, final, received))
            return
        # Capture parsing separately from queue acceptance in both arms.
        q = self.current
        if (
            q.kind == "confirm"
            and not self.supervision.ruling
            and not self.parser.lines.count
        ):
            raise ValueError("Revoked final inspection")
        for index, line, move in self.parser.feed(text, final=final):
            if index == -1:
                if self.supervision.ruling:
                    if line in ("KEEP", "OBSERVE", "HOLD"):
                        continue  # Wait for a valid, finished single-word reply.
                    if line != "REPLACE":
                        raise ValueError(
                            "No pending plan to extend during final inspection"
                        )
                if (
                    q.kind == "speech"
                    and line not in ("REPLACE", "HOLD", "OBSERVE")
                    and not (line == "KEEP" and not self.pending and not self.driving)
                    and (
                        line not in ("KEEP", "APPEND")
                        or not self.context
                        or self.context.choice != line
                    )
                ):
                    raise ValueError("A changed target needs REPLACE")
                if (
                    self.locked_suffix
                    and self.context
                    and self.context.choice == "REPLACE"
                    and line in ("KEEP", "APPEND")
                    and any(c.version < self.locked_suffix for c in self.pending)
                ):
                    raise ValueError("Cannot resume a superseded queue")
                if q.kind in ("candidate", "repair", "recheck", "recover"):
                    if not i or i.seq != q.seq or i.phase != "planning":
                        raise ValueError("Stale recovery proposal")
                    if line == "OBSERVE" or (i.kind == "semantic" and line == "KEEP"):
                        continue
                    if line not in ("REPLACE", "HOLD"):
                        raise ValueError("A correction needs a fresh plan")
                self._line(index, line, move, received)
                continue
            if move is not None:
                self.event(
                    "parsed", seq=q.seq, index=index, received=received, line=line
                )
            if self.commit == "turn":
                self.staged.append((index, line, move, received))
            else:
                self._line(index, line, move, received)
        if final:
            if self.supervision.ruling and self.parser.mode in (
                "KEEP",
                "OBSERVE",
                "HOLD",
            ):
                mode = self.parser.mode
                self.event(
                    "decision",
                    seq=q.seq,
                    version=q.version,
                    mode=mode,
                    received=received,
                )
                self.supervision.decide(mode)
                return
            if (
                i
                and i.seq == q.seq
                and i.phase == "planning"
                and self.parser.mode in ("KEEP", "OBSERVE")
            ):
                mode = self.parser.mode
                if (
                    not q.ended
                    or q.text.strip() != mode
                    or q.cancel.is_set()
                    or i.version != self.version
                ):
                    raise ValueError("Superseded reassessment")
                self.event(
                    "decision",
                    seq=q.seq,
                    version=q.version,
                    mode=mode,
                    received=received,
                )
                if mode == "OBSERVE":
                    self.supervision.retry("Astra requested another observation")
                elif i.kind == "semantic":
                    self.supervision._finish("kept")
                    self.frozen = self.waiting = False
                    self.terminal = "OBSERVE"
                else:
                    raise ValueError("No resumable plan")
                return
            for row in self.staged:
                self._line(*row)
            self.staged.clear()

    def _line(self, index, line, move, received):
        q = self.current
        if index == 0 and self.supervision.ruling:
            if move is None or not self.supervision.current_result(
                self.supervision.ruling
            ):
                raise ValueError("Invalid or superseded result correction")
            if q.kind == "confirm":
                why = self._blocked(Action(q.version, q.seq, index, line, move))
                if why:
                    raise ValueError(why)
                self.frozen = False
            self.supervision.ruling = None
        if q.kind in ("candidate", "repair", "recheck", "recover"):
            if index == 0 and move is not None:
                self.supervision.accept(Action(q.version, q.seq, index, line, move))
            elif index == 0:
                raise ValueError("The correction did not provide an executable action")
            elif index == -1 and line in ("KEEP", "OBSERVE"):
                raise ValueError("No active result decision")
            elif index == -1 and line == "HOLD":
                self.supervision.decline("planner declined correction")
                return
        if (
            index == 0
            and move is not None
            or index == -1
            and line in ("HOLD", "KEEP", "APPEND")
        ):
            self.locked_suffix = None
        # REPLACE advances the queue epoch even on a stationary, already
        # interlocked hand. Preserve only this accepted first line's permission.
        center = (
            index == 0
            and move is not None
            and self.hand.separation
            and self._centering(Action(q.version, q.seq, index, line, move))
        )
        super()._line(index, line, move, received)
        if center:
            self.hand.separation.owner = self.owner()

    def sensitive(self, cmd):
        return self.hand.protected(cmd) or not self.env.compatible(cmd.move)

    def _needs_view(self, cmd):
        if not self.sensitive(cmd):
            return False
        caution = self.supervision.caution
        return (
            not recent(self.camera.frame, self.env.step, now())
            or caution is not None
            and self.hand.near(cmd, caution)
        )

    def _await_view(self, **action):
        if self.vision_wait is None:
            self.vision_wait = now()
            self.event("await_view", **action)
        elif now() - self.vision_wait > RECAPTURE_NS:
            self.supervision._fail("no fresh evidence before protected action")

    def _view_restored(self, **action):
        if self.vision_wait is not None:
            self.event("view_restored", **action)
            self.vision_wait = None

    def _blocked(self, cmd):
        reason = self.hand.blocked(cmd)
        guard = self.hand.separation
        if guard and not self._centering(cmd):
            return "Wait for visible finger clearance after opening"
        if (
            not reason
            and self.displaced_from
            and self.hand.state.contact == "free"
            and self.hand.displaced(cmd, self.displaced_from)
        ):
            return "The contact footprint moved. Current evidence does not support the old contact point."
        if (
            not reason
            and not self.env.compatible(cmd.move)
            and not cmd.line.startswith("GUARD ")
        ):
            return "A change of drive needs a guarded command"
        if not reason and hasattr(self.env, "precondition"):
            return self.env.precondition(cmd.move, self.hand.state)
        return reason

    def _centering(self, cmd):
        i = self.supervision.incident
        guard = self.hand.separation
        return bool(
            guard
            and i
            and i.kind == "separation"
            and i.phase in ("planning", "queued")
            and i.seq == cmd.seq
            and cmd.index == 0
            and cmd.version == i.version == self.version
            and guard.owner == self.owner()
            and guard.last
            and recent(guard.last, self.env.step, now())
            and guard.permits(cmd, self.hand.state, self.last.move)
        )

    def _admitted(self, cmd):
        if self.resolving:
            return False
        if (self.listening or self.waiting) and self.sensitive(cmd):
            return False
        if self.locked_suffix and cmd.version < self.locked_suffix:
            return False
        if (
            cmd.version < self.version
            and self.edit == "APPEND"
            and self.current
            and self.current.kind == "speech"
            and self.parser
            and self.parser.mode is None
            and not self.env.compatible(cmd.move)
        ):
            return False
        if self._needs_view(cmd):
            return False
        return not self.frozen and super()._admitted(cmd) and not self._blocked(cmd)

    def _fresh(self, minimum=0):
        if self.terminal == "OBSERVE" and self.current and not self.invalid:
            minimum = max(minimum, self.current.picture.step + 1)
        return (
            not self.frozen
            and not self.hand.separation
            and recent(self.camera.frame, self.env.step, now())
            and super()._fresh(minimum)
        )

    def _start(self):
        # A stop can arrive while the owner consumes the latest worker messages.
        if self._stop_requested.is_set():
            raise _Stopped
        if (
            self.pending
            and not self.driving
            and not self.listening
            and not self.waiting
            and not self.paused
            and not self.frozen
        ):
            cmd = self.pending[0]
            if self.hand.separation and not self._centering(cmd):
                # Retain the queued withdrawal until measured clearance. No
                # cancellation or recovery on the first uncertain exposure.
                i = self.supervision.incident
                if i and i.kind == "separation" and i.phase == "queued":
                    self._reject("Finger clearance changed while waiting to start")
                return
            if self._needs_view(cmd):
                self._await_view(seq=cmd.seq, index=cmd.index)
                return
            self._view_restored(seq=cmd.seq, index=cmd.index)
            why = self._blocked(cmd)
            if why:
                # Jaw feedback can trail the last drive increment. Keep the
                # queue locked briefly while hold ticks supply fresh readings.
                if self.hand.state.contact in (
                    "opening",
                    "closing",
                ) and self.env.step - self.after < math.ceil(0.25 * self.hz):
                    return
                self.event(
                    "precondition",
                    seq=cmd.seq,
                    index=cmd.index,
                    reason=why,
                    physical=asdict(self.hand.state),
                )
                self._reject(why)
                return
        super()._start()

    def _review(self):
        self.supervision.review()
        if self.watch:
            self.watch.poll(self)

    def _advance(self):
        self._arbitrate()
        self._review()
        before = self.owner()
        hand = self.hand.state
        self._before_control()
        super()._advance()
        p = self.hand.state
        if self.epoch == before.epoch and (
            self.owner() != before or p.custody() != hand.custody()
        ):
            self._transition(sampled=True)
        # Bind notifications to the owner of the first actual control sample,
        # after motion/hold ownership changes, never to a provisional queue.
        if self.last:
            self.supervision.executed(self.last)
        if self._idle:
            # A settled result is historical evidence, never continuing authority.
            if p.custody() != hand.custody():
                self._idle = False
                self._halt("contact changed after completion")
            elif self.dialogue:
                self.dialogue.poll(self)
            return
        if (
            self.version
            and p.contact in ("empty", "lost", "unknown")
            and p.contact != hand.contact
        ):
            self.supervision.loss()
        self.supervision.observe()
        self.supervision.progress()
        self.supervision.after_tick()
        if self.watch:
            self.watch.schedule(self)
        self._wait_feedback()
        if self.dialogue:
            self.dialogue.poll(self)

    @staticmethod
    def _adjudication(proof):
        return {
            "confirmed": bool(proof),
            "authority": "astra" if proof else None,
            "seq": proof.seq if proof else None,
            "adjudication": {
                "verdict": "KEEP",
                "instructions": proof.window.intent,
                "item": proof.window.target,
                "exposures": [
                    proof.window.first.picture.step,
                    proof.window.last.picture.step,
                ],
            }
            if proof
            else None,
        }

    def _conclusion(self, *, failed=False, drain=True):
        if not self.dialogue:
            return
        self.speaker.cancel_status()
        proof = self.supervision.proof
        confirmed = not failed and self.supervision.current_result(proof)
        self._feedback(
            "result",
            **self._adjudication(proof if confirmed else None),
            unresolved=self.supervision.unresolved,
            failed=failed,
        )
        if drain:
            self.dialogue.finish(self)

    def _halt(self, reason):
        self._cancel(self.current, reason)
        self._drop_staged(reason)
        self.draft.clear()
        self._stop(reason)
        self.paused, self.frozen = True, True
        if self.dialogue:
            self.dialogue.cancel()
        if self.speaker:
            self.speaker.cancel()
        self.event("halt", reason=reason, physical=asdict(self.hand.state))

    def loop(self):
        try:
            self._check_running()
            super().loop()
        except _Stopped:
            self._halt("operator stop")
            return
        except BaseException as exc:
            self._halt(type(exc).__name__)
            raise
        self._conclusion()
