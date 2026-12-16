"""External stimulus only. Never pass the script or success oracle to the controller."""

import copy
import json
import threading
from pathlib import Path

from .evidence import now
from .motion import held_object
from .story import STORY
from .bonus import BONUS
from .physics import distance

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "cases.json").read_text())
CASES = {c["id"]: c for c in PLAN["cases"]}
LONG_TAKES = {"story": STORY, **BONUS}


def stimuli(name):
    key = "D01" if name in ("D10", "D01-late", "cut", "straight") else name
    if key == "live":
        return [], {}, True
    case = LONG_TAKES[key] if key in LONG_TAKES else CASES[key]
    events = copy.deepcopy(case["events"])
    if name == "D01-late":
        events[1].update(case["variant"]["replace_second_trigger"])
        del events[1]["xy_progress_m"]
    if name == "straight":
        events = events[:1]
    return (
        events,
        case.get("fault", {}),
        name == "D01-late" or case.get("speed") == "live",
    )


class Receiver:
    """Hold a returned result without sleeping on a control or model thread."""

    def __init__(self, gate, fault):
        self.g = gate
        self.f = fault
        self.held = None
        self.delayed = False
        self.released = False
        self.timer = None
        gate.receive = self.receive

    def release(self, reason):
        with self.g.cv:
            if self.held is not None:
                job, self.held = self.held, None
                self.g.log.event("injection_end", **job.info(), reason=reason)
                self.g.deliver(job)
            self.released = True

    def receive(self, job):
        v = job.version
        if job.kind == "command" and not self.delayed:
            delay = self.f.get("delay_result_version") == v
            hold = self.f.get("hold_result_version") == v and not self.released
            if delay or hold:
                self.delayed = True
                self.held = job
                ms = self.f["delay_ms" if delay else "timeout_ms"]
                self.g.log.event(
                    "injection_begin",
                    **job.info(),
                    ms=ms,
                    raw_ns=job.returned_ns,
                    policy="delay_once" if delay else "reorder",
                )
                self.timer = threading.Timer(
                    ms / 1000, self.release, ("delay" if delay else "timeout",)
                )
                self.timer.start()
                return
        self.g.deliver(job)
        if job.kind == "command" and v == self.f.get("release_after_decision_version"):
            if self.timer:
                self.timer.cancel()
            self.release("newer_result")

    def close(self):
        if self.timer:
            self.timer.cancel()
            self.timer.join()
        self.release("shutdown")


class Script:
    def __init__(self, gate, events, voice=None):
        self.g = gate
        self.events = events
        self.index = 0
        self.high = 0
        self.voice = voice
        gate.on_start = self.started

    def emit(self):
        e = self.events[self.index]
        self.index += 1
        self.g.log.event(
            "trigger", index=self.index, step=self.g.step, condition=e["when"]
        )
        if "audio_fixture" in e:
            self.voice.play(ROOT / "assets" / (e["audio_fixture"] + ".wav"))
        elif "control" in e:
            self.g.accept(now(), "Pause", "control", pause=True)
        else:
            self.g.accept(now(), e["text"], "script")

    def started(self, v):
        self.g.ingress(self._started, v)

    def _started(self, v):
        if self.index == len(self.events):
            return
        e = self.events[self.index]
        if e["when"] == "inference_started" and e["version"] == v:
            self.emit()

    def check(self):
        with self.g.cv:
            if self.index == len(self.events):
                return
            e = self.events[self.index]
            m = self.g.motion
            phase = m.phase
            if (
                e.get("version", m.owner) != m.owner
                or e.get("target", m.target) != m.target
            ):
                return
            if e["when"] == "joining":
                if m.join and m.join.i == e["cycles"]:
                    self.emit()
                return
            if phase != e["when"]:
                return
            r = self.g.frame.row
            if phase in ("approach", "carry"):
                d = distance(m.plan[0].xyz[:2], r["eef"][:2])
                if d > e.get("xy_remaining_at_most_m", float("inf")):
                    return
                if m.start_xy - d < e.get("xy_progress_m", -float("inf")):
                    return
            if phase == "lift":
                h = held_object(r)
                lifted = (
                    h and r["objects"][h]["pos"][2] - m.base[h][2] >= e["held_above_m"]
                )
                self.high = self.high + 1 if lifted else 0
                if self.high < e["consecutive_steps"]:
                    return
            if m.still < e.get("stable_steps", 0):
                return
            self.emit()
