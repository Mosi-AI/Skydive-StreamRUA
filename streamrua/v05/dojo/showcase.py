"""Two spoken directions of the original three-turn X5 task, in native Isaac Sim.

The two keys share an identical policy and fixed layout. Only the external
speaker and offline evaluator distinguish which direction was requested.
"""

from __future__ import annotations

from pathlib import Path

from .adapter import INSTRUCTIONS, Adapter, _attach
from .motion import parse
from .showcase_view import Frame, View
from .transit import Transit
from .view import GALLERY_NAME

KEYS = ("car", "shampoo")


def _check_key(key):
    if key not in KEYS:
        raise ValueError("Unknown X5 run key")


def read_action(line, key):
    _check_key(key)
    return parse(line)


def motion_vector(state):
    return [*(1000 * v for v in state["eef"]), state["opening_mm"]]


def solver_ns(state):
    return state["profile_ns"]["encoder_samples"][0]


class Showcase(Adapter):
    film_views = (*Adapter.film_views, GALLERY_NAME)
    instructions = (
        INSTRUCTIONS
        + """
The first arm configuration is folded. A straight approach can encounter a wrist stop. MOVEJ6 is an explicit joint-space route to a pose you specify. Blank or omitted fields do not execute.
For compatible consecutive MOVE6 translations only, a monotone time profile can join their speeds without rounding corners or modifying waypoints, rotations, jaw drives or durations. The head view has its own tick label. The encoder tick is live."""
    )

    def __init__(self, connection, run_dir, receipts):
        super().__init__(connection, run_dir, receipts)
        self.info.update(
            task="Undo and replan",
            retiming="X5 monotone cubic progress, unchanged jaws and aligned translations",
            capture_policy="all drives, six settling ticks, encoder change or 400 ms, latest RGB-D plus live encoders",
        )
        self._handoff = self._timing = self._transit = None

    def read_hand(self):
        """Expose only the right arm TCP, finger encoders and applied drive."""
        from ...actions.dojo_isaac import _tool
        from ..runtime.physical import HandReading

        sensors = self._feedback
        tcp, _, axis = _tool(sensors["arms"]["right"])
        return HandReading(
            tuple(float(x) * 1000 for x in tcp),
            1000 * sum(sensors["fingers"]["right"]),
            (54 * self._drive - 10) * 100 / 44,
            axis=tuple(float(x) for x in axis[:2]),
        )

    def terminated(self):
        return self._feedback["terminal"]

    def exposure(self):
        # A live controller never calls state() for scoring. Request a due
        # sensor sample at this tick even when no spectator is recording.
        if self._rgb is None and self._due():
            self._ensure_frame()
        if self._rgb is None:
            return None
        data = self._feedback
        return Frame(
            self.step,
            self._last_host,
            self._rgb,
            self._depth,
            data["head"],
            tuple(data["arms"]["right"]),
            tuple(data["joint_action"]["right_arm_joint_state"]),
            1000 * sum(data["fingers"]["right"]),
            self._drive,
        )

    def remaining(self):
        if self._segment is None:
            return 0.0
        return (len(self._segment[1]) - self._age) / self.info["hz"]

    def duration(self, prev_move, move):
        return move.ticks / self.info["hz"]

    def compatible(self, move):
        # Compare the explicit commanded drive, never a blocked finger reading.
        target = (10 + 44 * move.grip / 100) / 54
        return abs(target - self._drive) < 1e-10

    def preview(self, move):
        if self._segment is None:
            return False
        result = self._transit.preview(self._age, move)
        self._segment = self._transit.packets
        return result

    def start(self, move):
        if self._feedback["terminal"]:
            raise RuntimeError("Native episode ended")
        incoming = 0.0
        if self._handoff is not None and move == self._handoff[0]:
            incoming = self._handoff[1]
        q = self._feedback["joint_action"]["right_arm_joint_state"]
        # Validate the whole line before replacing any segment or setpoint.
        plan = Transit(move, q, self._drive, self._root_bias, incoming)
        self._transit = plan
        self._segment = plan.packets
        self._age = 0
        self._handoff = None

    def tick(self):
        index = self._age
        done = super().tick()
        self._timing = self._transit.sample(index)
        if done and self._transit.following is not None:
            self._handoff = self._transit.following, self._transit.speed
        return done

    def interrupt(self):
        super().interrupt()
        self._handoff = self._transit = None

    def hold(self):
        self._handoff = self._timing = None
        super().hold()

    def state(self):
        return {**super().state(), "path_clock": self._timing}

    def cue(self, version, quiet, active):
        return version in (1, 2) and super().cue(version, quiet, active)

    def status(self):
        return "segment finished. Check the measured pose, jaw gap and current image."


def create(root: Path, key: str):
    _check_key(key)
    return _attach(root, Showcase)


def camera(root):
    return View(root)


def evaluate(root):
    from .showcase_audit import evaluate as check

    return check(Path(root))
