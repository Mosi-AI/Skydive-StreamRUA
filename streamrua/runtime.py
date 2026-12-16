"""A request can supersede a prediction. Only a control boundary can change the owner."""

from __future__ import annotations

import math
import queue
import threading
from concurrent.futures import Future

from .evidence import now
from .arm import Arm
from .motion import Intent, Motion, decode, held_object
from .physics import CARTONS
from .pool import Dispatch, Job

MODES = ("serial-1", "event-1", "stream-1", "stream-4")
MAX_AGE_NS = 1_500_000_000


class Gate:
    def __init__(
        self, ledger, mode, live=False, hard=False, policy="arm", *, interactive=False
    ):
        if policy not in ("arm", "tools") or mode not in MODES:
            raise ValueError("Unknown policy or scheduling mode")
        self.log = ledger
        self.mode = mode
        self.live = live
        self.interactive = interactive
        self.hard = hard
        self.policy = policy
        self.checkpoint = "Fast-RUA-4B-SFT"
        self.cv = threading.Condition()
        self.inbox = queue.SimpleQueue()
        self.requested = self.seq = 0
        self.commands = []
        self.motion = self.frame = self.dispatcher = None
        self.ready = False
        self.error = None
        self.pending = None
        self.last_observed = (-1, -1)
        self.review = False
        self.last_review_step = -1
        self.spoken = None
        self.seen = set()
        self.subtitle = ""
        self.task_text = ""
        self.accepted = None
        self.result = None
        self.tail = [0.6]
        self.boundary = False
        self.on_start = lambda version: None
        self.receive = self.deliver

    def start(self, frame, replicas):
        with self.cv:
            self.frame = frame
            driver = Arm if self.policy == "arm" else Motion
            self.motion = driver(frame.row, self.live, self.hard)
            self.dispatcher = Dispatch(self, replicas)
            self.ready = True
            self.cv.notify_all()

    @property
    def step(self):
        return self.frame.row["step"] if self.frame else 0

    @property
    def active(self):
        return self.motion.owner if self.motion else 0

    @property
    def pausing(self):
        # An explicit pause has priority until the next physics commit, even
        # when a second client has already received its version number.
        return isinstance(self.pending, Intent) and self.pending.tool == "pause"

    def enqueue(self, kind, frame):
        self.seq += 1
        command = kind == "command"
        text = self.commands[-1]["text"] if command else self.task_text
        previous = self.task_text if command else ""
        j = Job(
            self.seq,
            self.requested,
            kind,
            frame,
            text,
            previous,
            self.motion.phase == "paused",
        )
        self.dispatcher.offer(j)
        return j

    def ingress(self, action, *args):
        """Enqueue before competing with env.step for the commit lock.

        The input thread normally serves its own message. If a late simulation
        tick wins the lock again, it first handles the already arrived messages.
        Callbacks only version inputs and queue work. No I/O or model waits here.
        """
        result = Future()
        self.inbox.put((action, args, result))
        with self.cv:
            self.drain_inputs()
        return result.result()

    def drain_inputs(self):
        # Under cv. Bound this batch even if another producer keeps submitting.
        for _ in range(self.inbox.qsize()):
            action, args, result = self.inbox.get_nowait()
            try:
                result.set_result(action(*args))
            except Exception as exc:
                result.set_exception(exc)

    def submit(self, text, source="terminal", expected=None, pause=False):
        return self.ingress(self.accept, now(), text, source, expected, pause)

    def accept(self, ts, text, source, expected=None, pause=False):
        with self.cv:
            m = self.motion
            text = text.strip()
            # Escape can race the acknowledgement of a correction. Accept
            # a pause for the still-running plan while a new version is
            # pending. Never apply a delayed pause to a different active plan.
            pause_current = (
                pause
                and expected is not None
                and self.active > 0
                and self.active <= expected < self.requested
            )
            if (
                not self.ready
                or self.pausing
                or (
                    expected is not None
                    and expected != self.requested
                    and not pause_current
                )
                or not (1 <= len(text) <= 160)
                or (not pause and not m.accepting)
                or (pause and not m.plan)
            ):
                self.log.event(
                    "rejected", step=self.step, version=self.requested, source=source
                )
                raise ValueError(
                    "Stale version, empty text, or operation currently locked"
                )
            if self.pending and isinstance(self.pending, Job):
                self.log.event(
                    "discard", **self.pending.info(), reason="superseded_before_commit"
                )
            self.pending = None
            self.dispatcher.cancel_pending()
            if self.policy == "arm":
                m.supersede()
            self.requested += 1
            self.review = False
            self.subtitle = ""
            data = self.log.event(
                "command",
                version=self.requested,
                step=self.step,
                received_ns=ts,
                source=source,
                text=text,
                active=self.active,
                phase=m.phase,
                control="pause" if pause else "text",
                state_sha256=self.frame.row["state_sha256"],
            )
            self.commands.append(data)
            if pause:
                self.pending = Intent("pause")
            else:
                self.enqueue("command", self.frame)
            self.cv.notify_all()
            return self.requested

    def begin_audio(self, uid, expected=None):
        return self.ingress(self._begin_audio, uid, expected)

    def _begin_audio(self, uid, expected=None):
        with self.cv:
            if (
                (expected is not None and expected != self.requested)
                or uid in self.seen
                or self.spoken
                or not self.ready
                or self.pausing
                or not self.motion.accepting
                or not uid
                or len(uid) > 80
            ):
                raise ValueError("Unavailable voice input or duplicate utterance")
            self.seen.add(uid)
            self.spoken = (uid, self.requested)
            self.subtitle = ""
            self.log.event(
                "voice_start", utterance=uid, version=self.requested, step=self.step
            )

    def transcript(self, uid, text, final):
        return self.ingress(self._transcript, uid, text, final)

    def _transcript(self, uid, text, final):
        with self.cv:
            if not self.spoken or uid != self.spoken[0]:
                self.log.event(
                    "voice_discard", utterance=uid, reason="duplicate_or_unknown"
                )
                return
            version = self.spoken[1]
            if final:
                self.spoken = None
            if self.requested != version or not self.ready:
                self.log.event("voice_discard", utterance=uid, reason="superseded")
                return
            self.subtitle = text
            self.log.event(
                "voice_final" if final else "voice_partial",
                utterance=uid,
                version=version,
                step=self.step,
                text=text,
            )
            if final and text.strip():
                return self.accept(now(), text, "asr", expected=version)

    def observe(self, frame):
        """Only read distinct moving frames. Background jobs cannot replace a plan."""
        m = self.motion
        if (
            not self.mode.startswith("stream")
            or not self.task_text
            or self.requested != self.active
            or m.hold
        ):
            return
        if m.phase not in ("approach", "carry", "lift", "descend", "lower", "clear"):
            return
        period = 4 if self.mode == "stream-4" else 6
        if self.review:
            period = 2
        if (
            frame.row["step"] - self.last_review_step >= period
            and math.hypot(*frame.row["velocity"]) >= 0.005
        ):
            self.last_review_step = frame.row["step"]
            self.enqueue("observe", frame)

    def assess(self, j):
        stamp = (j.step, j.seq)
        if (
            stamp <= self.last_observed
            or j.version != self.active
            or self.requested != j.version
        ):
            self.log.event("discard", **j.info(), reason="older_observation")
            return
        self.last_observed = stamp
        selected = j.reply["selected"]
        held = held_object(j.frame.row)
        if held:
            # Compare an independent, label-blind visual grip check with two-pad
            # contact at the *same* exposure. Never replay a multi-stage request.
            choice = Intent(
                "inspect_grip",
                j.frame.proposals[int(selected) - 1]["body"]
                if selected in ("1", "2")
                else None,
            )
            expected = Intent("inspect_grip", held)
        else:
            choice = decode(selected, j.frame.proposals, None)
            expected = self.motion.intent
        discrepancy = bool(
            choice.target and expected and choice.target != expected.target
        )
        if held and j.frame.row["target"] and held != j.frame.row["target"]:
            discrepancy = True
        if discrepancy:
            self.review = True
        elif (
            choice.target is not None and expected and choice.target == expected.target
        ):
            self.review = False
        self.log.event(
            "review",
            **j.info(),
            choice=choice.data(),
            held=held,
            expected=expected.data() if expected else None,
            conflict=discrepancy,
            requires_confirmation=self.review,
            step=self.step,
        )

    def deliver(self, j):
        with self.cv:
            j.received_ns = now()
            self.log.event(
                "receipt",
                **j.info(),
                received_ns=j.received_ns,
                returned_ns=j.returned_ns,
                step=self.step,
            )
            if j.version != self.requested or not self.ready:
                self.log.event("discard", **j.info(), reason="stale_version")
            elif j.kind == "observe":
                self.assess(j)
            elif self.active >= j.version or self.pending is not None:
                self.log.event("discard", **j.info(), reason="duplicate")
            else:
                self.pending = j
            self.cv.notify_all()

    def retry(self, j, reason):
        self.log.event("discard", **j.info(), reason=reason)
        self.pending = None
        self.enqueue("command", self.frame)

    def validate(self, j):
        row = self.frame.row
        old = j.frame.row
        held = held_object(row)
        if (
            self.active
            and not self.motion.hold
            and (now() - old["end_ns"] > MAX_AGE_NS or self.step - j.step > 30)
        ):
            self.retry(j, "expired")
            return
        if held_object(old) != held or j.paused != (self.motion.phase == "paused"):
            self.retry(j, "changed_precondition")
            return
        tools = j.reply["tools"]
        logits = j.reply["logits"]
        if (
            not logits
            or not all(math.isfinite(v) for v in logits.values())
            or set(logits) != set(tools)
        ):
            raise ValueError("Invalid tool scores")
        rank = sorted(logits, key=logits.get, reverse=True)
        selected = rank[0] if logits[rank[0]] - logits[rank[1]] >= 1.5 else "0"
        if selected != j.reply["selected"] or selected not in tools:
            raise ValueError("Tool mismatch")
        if {p["body"] for p in j.frame.proposals} != set(CARTONS) or len(
            j.frame.proposals
        ) != 2:
            raise ValueError("Invalid proposals")
        return decode(selected, j.frame.proposals, held)

    def handover(self):
        # Called with the same condition held through control() and world.step().
        self.drain_inputs()
        candidate = self.pending
        if candidate is None:
            return
        previous = self.active
        seq = None
        if isinstance(candidate, Job):
            if candidate.version != self.requested or candidate.version <= previous:
                raise RuntimeError("Ownership violation")
            intent = self.validate(candidate)
            if intent is None:
                return
            seq = candidate.seq
        else:
            intent = candidate
        m = self.motion
        if self.policy == "arm":
            stream = candidate.stream if isinstance(candidate, Job) else None
            try:
                meta = m.apply(intent, self.frame.row, self.requested, stream)
            except ValueError as exc:
                # Arm.apply validates on a draft. Keep the old trajectory
                # intact, and allow a fresh prediction from a moving world.
                # Repeating a deterministic prediction on a frozen frame
                # would otherwise loop until the episode timeout.
                if not isinstance(candidate, Job) or not previous or m.hold:
                    raise
                self.log.event(
                    "invalid_action", **candidate.info(), step=self.step, error=str(exc)
                )
                self.retry(candidate, "invalid_action")
                return
        else:
            meta = m.apply(intent, self.frame.row, self.requested)
        checked = now()
        if previous and seq is not None:
            lag = (candidate.returned_ns - self.commands[-1]["received_ns"]) / 1e9
            self.tail.append(lag)
        if intent.tool not in ("pause", "ask", "resume"):
            self.task_text = self.commands[-1]["text"]
        if intent.tool == "ask":
            self.log.event(
                "offer",
                step=self.step,
                version=self.active,
                choices=[p["body"] for p in self.frame.proposals],
            )
        self.accepted = intent.data()
        self.pending = None
        self.last_observed = (-1, -1)
        self.log.event(
            "handover",
            version=self.active,
            step=self.step,
            previous=previous,
            seq=seq,
            intent=self.accepted,
            held=held_object(self.frame.row),
            validation_ns=checked,
            join=meta,
            phase=m.phase,
        )

    def tick(self, world, recorder):
        with self.cv:
            self.handover()
            m = self.motion
            # No permission to move before the first accepted tool.
            if not self.active:
                return None
            row = self.frame.row
            pending = self.requested != self.active or (
                self.spoken is not None and self.spoken[1] == self.requested
            )
            near = m.plan and m.plan[0].name in ("grip", "release")
            if self.review and near and m.age == 0 and not m.hold:
                self.log.event(
                    "boundary", reason="unconfirmed_observation", step=self.step
                )
                m.pause(row, "boundary")
                self.boundary = True
            tail = max(
                0.6, sorted(self.tail)[math.ceil(0.95 * len(self.tail)) - 1] + 0.1
            )
            values = m.control(world, row, pending, tail)
            if m.guard:
                self.boundary = True
                self.log.event(
                    "boundary", step=self.step, reason=m.guard, version=m.owner
                )
                if m.guard == "unsupported_release":
                    raise ValueError("Release would drop the carton")
            phase = m.phase
            segment = m.plan[0] if m.plan else None
            packet = dict(
                version=self.active,
                requested=self.requested,
                phase=phase,
                target=m.target,
                waypoint=list(segment.xyz) if segment else None,
                grip=m.grip,
                destination=segment.destination if segment else None,
                reserve=getattr(m, "reserve", None) if not m.hold else None,
                action=values,
                pending=pending,
                recording=self.spoken is not None,
            )
            if self.policy == "arm":
                packet["arm"] = m.source()
            packet["begin_ns"] = now()
            world.step(values)
            packet["end_ns"] = now()
            result = observe_state(world, packet, row)
            m.advance(result)
            self.frame = recorder.capture(world, result)
            if phase != row["phase"]:
                self.log.event(
                    "phase",
                    phase=phase,
                    step=self.step,
                    version=m.owner,
                    target=result["target"],
                )
            if m.phase == "complete":
                self.ready = False
            elif not self.boundary:
                self.drain_inputs()
                self.observe(self.frame)
            self.cv.notify_all()
            return result

    def public(self):
        with self.cv:
            m = self.motion
            program = None
            if isinstance(m, Arm) and m.stream is not None:
                # A submitted revision freezes the old stream. Its late lines
                # remain in the audit log but may no longer be shown as queued.
                lines = m.stream.lines[: m.available]
                sent = self.frame.row.get("arm")
                program = dict(
                    seq=m.stream.seq,
                    lines=[line["text"] for line in lines],
                    frozen=m.frozen is not None,
                    complete=bool(lines and lines[-1]["call"]["op"] == "end"),
                    applied=sent["index"]
                    if sent and sent["seq"] == m.stream.seq
                    else None,
                )
            return dict(
                ready=self.ready,
                pausing=self.pausing,
                can_send=self.ready and not self.pausing and m.accepting,
                step=self.step,
                phase=m.phase if m else "loading",
                target=m.target if m else None,
                held=held_object(self.frame.row) if self.frame else None,
                active=self.active,
                requested=self.requested,
                accepted=self.accepted,
                mode=self.mode,
                policy=self.policy,
                checkpoint=self.checkpoint,
                program=program,
                subtitle=self.subtitle,
                commands=[
                    dict(text=c["text"], source=c["source"], version=c["version"])
                    for c in self.commands
                ],
                observing=self.last_observed[0],
                recording=self.spoken is not None,
                result=self.result,
                error=bool(self.error),
            )


def observe_state(world, packet, previous):
    from .motion import kinematics

    row = world.state()
    row.update(kinematics(row["eef"], previous))
    return dict(**row, **packet)
