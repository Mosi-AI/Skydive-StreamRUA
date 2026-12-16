"""Execute a stream of model-generated Cartesian and gripper calls.

Only the model can supply the next pose. Geometry here rejects commands, assigns
observable phase labels and selects servo tolerances. It never moves a waypoint.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field

from .motion import Join, Motion, Segment, held_object
from .physics import BASKET, CARTONS, distance
from .program import MAX_LINES, parse

ARM_PROTOCOL = 3


@dataclass
class Stream:
    seq: int
    lines: list = field(default_factory=list)
    error: str | None = None

    def push(self, fields):
        if len(self.lines) >= MAX_LINES or fields["index"] != len(self.lines):
            raise ValueError("Arm stream sequence mismatch")
        if self.lines and self.lines[-1]["call"]["op"] == "end":
            raise ValueError("Unexpected arm call after E")
        if parse(fields["text"]).data() != fields["call"]:
            raise ValueError("Arm line differs from parsed coordinates")
        self.lines.append(fields)


class Arm(Motion):
    """OSC with measured feedback and no automatic pick or transport routine."""

    def __init__(self, base, live=False, hard=False, *, protocol=ARM_PROTOCOL):
        super().__init__(base, live, hard)
        self.protocol = protocol
        self.stream = None
        self.index = -1
        self.last = None
        self.frozen = None

    def supersede(self):
        """Freeze permission at receipt. Late lines may be logged but cannot extend it."""
        if self.stream is not None and self.frozen is None:
            self.frozen = len(self.stream.lines)

    @property
    def available(self):
        return self.frozen if self.frozen is not None else len(self.stream.lines)

    def reversible_extension(self, segment):
        # A late revision has only a few mm of horizontal room left. Include
        # the vertical approach only when the model already authorized it.
        # Reserve 35 mm for the fingers. Never infer a missing descent.
        if (
            self.protocol >= 2
            and segment.name == "approach"
            and self.index + 1 < self.available
        ):
            call = parse(self.stream.lines[self.index + 1]["text"])
            if call.op == "goto":
                xyz = tuple(x / 1000 for x in call.xyz_mm)
                if xyz[:2] == segment.xyz[:2] and 0.090 <= xyz[2] <= 0.120:
                    return max(0.0, segment.xyz[2] - xyz[2] - 0.035)
        return 0.0

    def reversible_budget(self, segment, row, remaining):
        """Credit only a decoded, checked continuation for a held carton.

        A lift can have very little height left yet a full trip ahead. At the
        end of a carry, only the top of a vertical descent permits a new lateral
        join. Keep the existing braking margin above the 205 mm join floor.
        """
        if self.protocol < 3 or segment.name not in ("lift", "carry", "lower"):
            return super().reversible_budget(segment, row, remaining)
        if segment.name == "lower":
            return min(remaining, max(0.0, row["eef"][2] - 0.205))
        if (
            self.grip != 1
            or held_object(row) != segment.body
            or self.index + 1 >= self.available
        ):
            return remaining
        call = parse(self.stream.lines[self.index + 1]["text"])
        if call.op != "goto":
            return remaining
        xyz = tuple(x / 1000 for x in call.xyz_mm)
        # Screen the proposed continuation at the segment end without
        # consuming the line. _next checks again on the actual future pose.
        try:
            following = self._move(dict(row, eef=segment.xyz), xyz)
        except ValueError:
            return remaining
        if (
            segment.name == "lift"
            and following.name == "carry"
            and min(xyz[2], segment.xyz[2]) >= 0.23
        ):
            return remaining + distance(segment.xyz[:2], xyz[:2])
        if (
            segment.name == "carry"
            and following.name == "lower"
            and xyz[:2] == segment.xyz[:2]
            and following.destination == segment.destination
        ):
            return remaining + max(0.0, segment.xyz[2] - 0.205)
        return remaining

    def apply(self, intent, row, version, stream=None):
        if intent.tool in ("pause", "ask", "resume"):
            result = super().apply(intent, row, version)
            if intent.tool == "resume":
                self.frozen = None
            return result
        if not stream or not stream.lines:
            raise ValueError("A tool choice alone cannot move the arm")
        if self.grip != (1 if held_object(row) else -1):
            raise ValueError("Unconfirmed grip at handover")
        if stream.error or stream.lines[0]["call"]["op"] != "goto":
            raise ValueError(stream.error or "First motion must be a waypoint")
        # Validate on an independent draft. Neither a bad point nor an
        # infeasible join may overwrite the active stream or its progress.
        draft = copy(self)
        draft.index = -1
        draft.stream = stream
        draft.last = draft.frozen = None
        draft.plan = []
        draft.intent = intent
        draft._next(row)
        first = draft.plan[0]
        joining = bool(self.plan and not self.hold and not self.hard)
        if (
            self.protocol >= 2
            and joining
            and self.intent == intent
            and self.plan[0].xyz == first.xyz
            and self.plan[0].name == first.name
        ):
            # The new stream explicitly reauthorizes this exact waypoint.
            # Keep the current velocity profile, including any in-flight join.
            self.stream, self.index, self.owner = stream, 0, version
            self.frozen = None
            return None
        draft.hold = draft.join = None
        if joining:
            draft.join = Join(row, first.xyz, first.limit)
        draft.owner = version
        self.__dict__.update(vars(draft))
        return self.join.meta if self.join else None

    def _next(self, row):
        stream = self.stream
        self.index += 1
        if self.index >= self.available:
            raise RuntimeError(stream.error or "Arm stream underrun")
        fields = stream.lines[self.index]
        cmd = parse(fields["text"])
        if cmd.op == "end":
            if self.last is None or self.grip != -1 or self.last.name != "retreat":
                raise ValueError("Program ended without an empty retreat")
            self.plan.clear()
            return
        if cmd.op == "goto":
            segment = self._move(row, tuple(x / 1000 for x in cmd.xyz_mm))
        else:
            segment = self._fingers(row, cmd.op)
        self.plan = [segment]
        self.last = segment
        self.enter(row)

    def _move(self, row, xyz):
        x, y, z = xyz
        xy = (x, y)
        ee = row["eef"]
        sideways = distance(ee[:2], xy)
        if min(z, ee[2]) < 0.2 and sideways > 0.012:
            raise ValueError("Lateral move below carton clearance")
        held = held_object(row)
        if self.grip > 0:
            if not held:
                raise ValueError("Carried object lost before waypoint")
            home = self.base[held][:2]
            basket = self.base[BASKET][:2]
            if self.last and self.last.name == "grip":
                if sideways > 0.012 or z < 0.23:
                    raise ValueError("Lift would drag the held object")
                return Segment("lift", xyz, 1, 0.028, 0.006, 1, body=held)
            if distance(xy, home) < 0.015:
                dest = "origin"
            elif distance(xy, basket) < 0.035:
                dest = "basket"
            elif sideways <= 0.012 and z >= 0.23:
                return Segment("lift", xyz, 1, 0.028, 0.006, 1, body=held)
            else:
                raise ValueError("Delivery outside known supports")
            expected = (
                "origin"
                if self.intent.tool == "return_held" or held != self.intent.target
                else "basket"
            )
            if dest != expected:
                raise ValueError("Placement disagrees with visual decision")
            if z < 0.2:
                if not 0.09 <= z <= 0.13:
                    raise ValueError("Placement height out of range")
                return Segment("lower", xyz, 1, 0.021, 0.005, 4, 90, held, dest)
            return Segment("carry", xyz, 1, 0.042, 0.006, 2, 100, held, dest)
        if self.last and self.last.name == "release":
            if sideways > 0.012 or z < 0.22:
                raise ValueError("Must clear the released object vertically")
            return Segment(
                "retreat",
                xyz,
                -1,
                0.030,
                0.003,
                6,
                90,
                self.last.body,
                self.last.destination,
            )
        if held:
            raise ValueError("Unexpected contact before approach")
        centers = {k: row["objects"][k]["pos"][:2] for k in CARTONS}
        body = min(centers, key=lambda name: distance(xy, centers[name]))
        if distance(xy, centers[body]) > 0.015 or body != self.intent.target:
            raise ValueError("Waypoint disagrees with visual target")
        if z < 0.2:
            if not 0.09 <= z <= 0.12:
                raise ValueError("Grasp height out of range")
            return Segment("descend", xyz, -1, 0.022, dwell=4, body=body)
        speed = (0.006 if self.live else 0.022) if not self.owner else 0.036
        return Segment("approach", xyz, -1, speed, 0.003, max_steps=340, body=body)

    def _fingers(self, row, op):
        prev = self.last
        if not prev or distance(row["eef"], prev.xyz) > 0.008:
            raise ValueError("Gripper instruction without a reached pose")
        if op == "close":
            if self.grip != -1 or prev.name != "descend":
                raise ValueError("Close outside grasp zone")
            return Segment(
                "grip", prev.xyz, 1, 0.022, dwell=12, max_steps=12, body=prev.body
            )
        if self.grip != 1 or prev.name != "lower" or held_object(row) != prev.body:
            raise ValueError("Open without a supported placement")
        return Segment(
            "release", prev.xyz, -1, 0.018, 0.005, 14, 14, prev.body, prev.destination
        )

    def advance(self, row):
        super().advance(row)
        if not self.hold and not self.plan:
            self._next(row)

    def source(self):
        if self.hold:
            return None
        fields = self.stream.lines[self.index]
        return dict(seq=self.stream.seq, index=self.index, call=fields["call"])
