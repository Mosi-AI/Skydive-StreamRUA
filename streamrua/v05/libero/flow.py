"""Opt-in concurrent inference for the one moving-tray task."""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

from ..evidence import Camera
from ..protocol import Memory
from ..session import Session, now
from .adapter import Adapter
from .fixture import HZ
from .forecast import Tracks, compare, recent


class FlowMemory(Memory):
    rules = """You alone control the simulated arm. Follow the latest FINAL spoken instruction in context. Choose the object, contact points, all poses, speeds, finger commands, observation timing and any recovery yourself. Read images, depth and encoders. No automatic grasp, interception, correction or release. Never assume planned moves ran.
Stream your first complete MOVE immediately. Plan in seconds of continuous execution, not single points. Each new reply costs several seconds. For travel that needs another observation, prefer 4-6 useful joined waypoints in one reply. Use a brief first segment, then smooth unhurried transit (often 60-110 mm/s). Choose speeds and the number of poses yourself. A straight segment of D mm at V mm/s typically takes D/V + 0.25 s. No waits, repeated poses or detours to fill time. When the latest image suffices, stream ALL remaining safe actions together, including any finger commands you decide on, even if this takes more lines.
Finish your reply with one of these separate lines:
NEXT after continuous transit to request a fresh decision DURING motion. Prefer NEXT while approaching a moving surface. Use the new view to revise aim before contact. You receive current TCP and all outstanding endpoints. The next block starts only after arrival and validation. Account for concurrent execution, model latency and changing optical velocity yourself. Nothing tracks your aim for you.
OBSERVE to require a new view AFTER all moves, e.g. if you need to see the outcome before deciding. OBSERVE alone requests remeasurement.
END after the final motion block if it completes the instruction. No prose, comments, tools or markup. A speech interruption invalidates all queued moves. Simulation and vision advance continuously."""
    ending = "Stream consecutive MOVE lines now. Finish with NEXT, OBSERVE or END."
    partial = ""
    extra = ""

    def prompt(self, **kwargs):
        prompt = super().prompt(**kwargs)
        if kwargs["warm"]:
            if self.partial:
                return (
                    prompt
                    + "\nPartial ASR (unconfirmed): "
                    + self.partial
                    + "\nPrepare a provisional interpretation and check the visible geometry. "
                    "The user may change the request. Acknowledge only with READY. No motion."
                )
            return prompt
        return prompt.removesuffix(self.ending) + self.extra + "\n" + self.ending


class FlowCamera(Camera):
    """Cache only complete observations. Never block an active control on rendering."""

    def __init__(self, folder):
        super().__init__(folder)
        self.tracks = Tracks()
        self.frame = None

    def ingest(self, frame):
        if self.frame is not None and frame.step == self.frame.step:
            return
        self.tracks.update(frame)
        source = SimpleNamespace(
            step=frame.step,
            image=lambda: frame.image,
            observe=lambda: frame.sensors,
            proprioception=lambda: "",
        )
        picture = super().sense(source)
        self.frame = frame
        self.last = replace(picture, ns=frame.ns)
        if self.first.step == frame.step:
            self.first = self.last

    def pump(self, env):
        if self.frame is None:
            self.ingest(env.cameras.initial(env.sim))
        else:
            env.cameras.pump(env.sim)
            self.ingest(env.cameras.latest())

    def sense(self, env):
        # Images carry the true exposure step. Read current joint encoders separately.
        picture = replace(
            self.last, encoders=f"Live tick {env.step}. " + env.proprioception()
        )
        if self.first.step == self.last.step:
            self.first = picture
        return picture


class FlowSession(Session):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.memory = FlowMemory()
        self.lead = self.guard = self.preview_key = None
        self.block_tick = self.evidence_after = -1
        self.latency = deque(maxlen=4)
        self.horizon = None
        self.last_partial = ""
        self.reserve = None
        self.transit = None

    def _active(self, q):
        return q is self.reserve or super()._active(q)

    def _owner(self, cmd):
        if self.guard and self.transit and cmd.seq == self.transit.seq:
            return self.transit
        return super()._owner(cmd)

    def _record(self, hold, begin, end):
        super()._record(hold, begin, end)
        self.camera.pump(self.env)
        if not hold and not self.driving:
            self.evidence_after = self.env.step
            # A completed first waypoint makes its pre-arrival pixels obsolete.
            # The arm continues the queued transit while the camera catches up.
            # Later waypoints must not keep moving the observation deadline.
            if self.last.index == 0:
                self.block_tick = self.env.step
            if self.guard and not self.env.motion.status.startswith("segment finished"):
                self.reject("Active transit failed. Check encoders and reobserve.")
                self.guard = self.transit = None

    def event(self, name, *, version=None, **fields):
        super().event(name, version=version, **fields)
        if name == "partial":
            self.last_partial = fields["text"]
        if name == "line" and fields["index"] == 0:
            # A delta is not yet executable. Include image upload and decoding
            # through the newline terminating the first complete, parsed MOVE.
            self.latency.append((fields["received"] - self.current.created) / 1e9)

    def _lead_time(self):
        # Two recorded visual continuations needed 7.45 and 7.07 s.
        # Keep this starting allowance only until we have three current samples.
        cold = 7.5 if len(self.latency) < 3 else 0.0
        return max(cold, max(self.latency, default=0.0)) + 3 / HZ

    def _remaining(self):
        motion = self.env.motion
        remaining = max(0, len(motion.path) - 1 - motion.index)
        pos = self.last.move
        for c in self.pending:
            goal = c.move
            d = math.dist((pos.x, pos.y, pos.z), (goal.x, goal.y, goal.z))
            # The native rest-to-rest Panda profile reaches speed in 250 ms.
            # Ignore extra time for rotation, elbow limits and settling so a
            # prediction cannot be scheduled late on the basis of those costs.
            t = d / goal.speed
            duration = math.sqrt(t) if t < 0.25 else t + 0.25
            remaining += max(1, math.ceil(duration * HZ - 1e-9))
            pos = goal
        return remaining / HZ

    def _interrupt(self, version, onset):
        super()._interrupt(version, onset)
        # Wait for actual incremental speech before spending the background request.
        self.waiting_view = False
        self.last_partial = ""
        self.lead = self.guard = self.preview_key = None
        self.transit = None
        self.evidence_after = self.env.step

    def _ready(self):
        return recent(self.camera.frame, self.env.step, now())

    def _request(self):
        frame = self.camera.frame
        if not self._ready() or (not self.lead and frame.step < self.evidence_after):
            return
        first = bool(self.confirmed and self.version == 1)
        if self.prefill and self.prefill.kind == "anticipate":
            prefix = self.memory.partial
            matched = bool(prefix and self.memory.utterances[-1].startswith(prefix))
            valid = (
                matched
                and self.prefill.trusted
                and self.prefill.text.strip() == "READY"
            )
            self.event(
                "partial_review", seq=self.prefill.seq, matched=matched, reused=valid
            )
            if not valid:
                self._cancel(self.prefill, "partial superseded")
                self.prefill = None
            self.memory.partial = ""
        notes = [
            f"Camera at tick {frame.step}, current tick {self.env.step}, {HZ} Hz.",
            self.camera.tracks.summary(),
        ]
        if self.reserve and (self.version > 1 or self.invalid):
            # If the streaming thread was interrupted, reconstruct just the
            # actions begun since the independent first-turn scene prefill.
            cache, self.reserve = self.reserve, None
            if (
                self.version > 1
                and not self.prefill
                and not self.current.trusted
                and cache.trusted
                and cache.text.strip() == "READY"
            ):
                self.prefill = cache
                notes.append("All lines that actually began since prefill, in order:")
                notes.extend(m.line for m in self.memory.begun)
                notes.append(self.memory.status)
                self.event("context_restore", seq=cache.seq)
            else:
                self._cancel(cache, "independent context not needed")
        if self.latency:
            notes.append(
                f"Measured median request to first complete MOVE {statistics.median(self.latency):.2f} s. "
                "The scene keeps moving while you generate. Optical speed can change."
            )
        notes.append(
            f"For NEXT, budget up to {self._lead_time():.2f} s for the next first MOVE. "
            "Cover as much as is safe with useful continuous motion in this reply. "
            "Avoid short two-line sprints and extra round trips."
        )
        if self.lead:
            self.transit = self.current
            notes.append(
                "NEXT request. Still executing "
                + self.last.line
                + ".\nQueued transit lines: "
                + ("\n".join(c.line for c in self.pending) or "none")
                + f"\nAbout {self.horizon:.2f} s of motion left at dispatch. "
                "Generation and motion overlap; do not add these times together."
                + "\nPlan from the final queued endpoint if reached. Do not repeat those lines. "
                "Use this mid-motion image to revise aim. Chain all remaining safe movements."
            )
        self.memory.extra = "\n".join(notes)
        super()._request()
        self.parser.stops = ("OBSERVE", "NEXT", "END")
        if first:
            # Keep the camera context useful if speech interrupts a partially
            # streamed reply. This lane has no drive permission or future input.
            self.reserve = self._send(
                "prefill", 1 - self.current.lane, None, self.version
            )
        if self.lead:
            self.guard = (
                self.current.seq,
                self.lead,
                frame,
                self.camera.tracks.surfaces,
            )
            self.event(
                "lookahead",
                seq=self.current.seq,
                parent=self.lead.seq,
                index=self.lead.index,
                active_index=self.last.index,
                image_step=frame.step,
                queued=len(self.pending),
                remaining_s=self.horizon,
                lead_s=self._lead_time(),
            )
            self.lead = None
        else:
            self.guard = self.transit = None

    def collect(self):
        super().collect()
        if self.listening:
            if (
                self.version
                and self.onset
                and len(self.last_partial) >= 6
                and not self.prefill
                and self._ready()
                and self.camera.frame.step >= self.evidence_after
            ):
                prev = None
                lane = 1 - self.current.lane
                if self.reserve:
                    if self.current.cancel.is_set():
                        # Keep the only intact prefix out of reach of speculative work.
                        lane = self.current.lane
                    elif not self.reserve.ended:
                        return
                    else:
                        if (
                            self.reserve.trusted
                            and self.reserve.text.strip() == "READY"
                        ):
                            prev = self.reserve
                        self.reserve = None
                self.memory.partial = self.last_partial
                self.event(
                    "anticipate", version=self.listening, prefix=self.last_partial
                )
                self.prefill = self._send("anticipate", lane, prev, self.listening)
            return
        if not self.current or self.invalid or self.confirmed or not self.current.ended:
            return
        if self.guard and not self.pending and self.parser.stop == "END":
            self.reject("End needs a fresh observation after the predicted arrival.")
            self.guard = None
        if self.parser.stop == "NEXT":
            if not self.driving:
                if not self.pending:
                    self.parser.stop = "OBSERVE"
            elif (
                self.last.seq == self.current.seq
                and not self.guard
                and self._ready()
                and self.camera.frame.step >= self.block_tick
                and self.camera.frame.step >= self.current.picture.step
                and self.env.step > self.block_tick
                and all(
                    c.seq == self.last.seq
                    and c.version == self.version
                    and c.move.grip == self.last.move.grip
                    for c in self.pending
                )
            ):
                # The model explicitly opted into lookahead. Never infer the success
                # of an unfinished change in jaw pressure.
                robot = self.env.motion.robot
                self.horizon = self._remaining()
                if (
                    abs(robot.level() - robot.grip_goal) < 1e-6
                    and self.horizon <= self._lead_time()
                ):
                    self.lead = self.pending[-1] if self.pending else self.last
                    self._request()

    def _visual_check(self, cmd):
        _, _, anchor, surfaces = self.guard
        latest = self.camera.frame
        if not self._ready() or latest.step <= anchor.step:
            return None
        return compare(
            anchor,
            surfaces,
            latest,
            (cmd.move.x, cmd.move.y),
            self.camera.tracks.surfaces,
        )

    def _can_join(self, cmd):
        if cmd.seq == self.last.seq:
            return True
        # Crossing a response boundary is only a hint for velocity planning.
        # Arrival, fresh vision and the original raw line still gate execution.
        if not self.guard or self.guard[:2] != (cmd.seq, self.last):
            return False
        visual = self._visual_check(cmd)
        return bool(visual and visual["ok"])

    def _validate(self, cmd):
        seq, parent, _, _ = self.guard
        if seq != cmd.seq or parent != self.last or parent.version != self.version:
            raise RuntimeError("Orphaned forecast")
        verdict = self._visual_check(cmd)
        if verdict is None:
            return False
        goal = parent.move
        measured = 1000 * self.env.sim.tcp()[:3, 3]
        err = math.dist(measured, (goal.x, goal.y, goal.z))
        if err > 12 or not self.env.motion.status.startswith("segment finished"):
            verdict.update(
                ok=False, reason="prior motion did not reach the commanded pose"
            )
        self.event("arrival", seq=seq, parent=parent.seq, error_mm=err, **verdict)
        self.guard = self.transit = None
        if not verdict["ok"]:
            self.reject(
                "Prediction revoked: " + verdict["reason"] + ". Reobserve and revise."
            )
            return False
        return True

    def _start(self):
        if (
            not self.driving
            and self.pending
            and not self.listening
            and self.guard
            and self.pending[0].seq == self.guard[0]
            and not self._validate(self.pending[0])
        ):
            return
        was_driving = self.driving
        super()._start()
        if not self.driving:
            return
        if not was_driving:
            self.preview_key = None
            if self.last.index == 0:
                self.block_tick = self.env.step
        cmd = self.pending[0] if self.pending else None
        if cmd and (
            cmd.version != self.version
            or self.current.cancel.is_set()
            or self.listening
            or not self._can_join(cmd)
        ):
            cmd = None
        if cmd != self.preview_key:
            joined = self.env.motion.preview(cmd.move if cmd else None)
            self.preview_key = cmd
            self.event(
                "blend",
                seq=self.last.seq,
                index=self.last.index,
                successor_seq=cmd.seq if cmd else None,
                successor=cmd.index if cmd else None,
                accepted=joined,
            )


def create(root):
    return Adapter(root, continuous=True)
