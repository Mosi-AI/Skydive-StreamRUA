"""Contact beliefs reconstructed from executed commands and measured encoders.

An item name is a hypothesis tied to the grasp that actually started. Never
relabel a load on ASR, REPLACE, cancellation, prefetch or a new controller epoch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BodyContact:
    """Anonymous tactile reading on a protected part outside the working surfaces.

    The normal points from the robot into the contact in a common world frame.
    Velocity is that of the robot's contact point projected onto this normal.
    """

    site: str
    normal: tuple[float, float, float]
    speed_mm_s: float
    force_n: float

    def __post_init__(self):
        if (
            not self.site
            or len(self.normal) != 3
            or not math.isclose(math.hypot(*self.normal), 1, abs_tol=1e-5)
            or not math.isfinite(self.speed_mm_s)
            or not math.isfinite(self.force_n)
            or self.force_n < 0
        ):
            raise ValueError("Invalid body contact measurement")


class BodyContactGuard:
    """Brake on sustained advance under pressure. No object or plan identifiers."""

    def __init__(self, *, speed_mm_s):
        if not math.isfinite(speed_mm_s) or speed_mm_s <= 0:
            raise ValueError("Expected a positive normal speed limit")
        self.speed_mm_s = speed_mm_s
        self._step = None
        self._previous = ()

    def update(self, step, contacts):
        if self._step is not None and step <= self._step:
            raise ValueError("Repeated or reordered contact tick")
        previous = self._previous if self._step == step - 1 else ()
        current = tuple(
            c for c in contacts if c.force_n > 0 and c.speed_mm_s > self.speed_mm_s
        )
        self._previous, self._step = current, step
        # Count adjacent control ticks, never two points in the same manifold.
        for c in current:
            for p in previous:
                if (
                    c.site == p.site
                    and sum(a * b for a, b in zip(c.normal, p.normal)) > 0.5
                ):
                    return c
        return None


@dataclass(frozen=True)
class Grasp:
    item: str
    action: tuple[int, int, int]
    origin_mm: tuple[float, float, float]


@dataclass(frozen=True)
class Physical:
    step: int
    tcp_mm: tuple[float, float, float]
    gap_mm: float
    drive: float
    contact: str
    grasp: Grasp | None
    last_release: Grasp | None
    released_at_mm: tuple[float, float, float] | None = None
    failed_grasp: Grasp | None = None

    def parts(self):
        return {"": self}

    def custody(self):
        """Contact ownership changes even if the summary phase stays unchanged."""
        return tuple(
            (key, p.contact, p.grasp, p.last_release) for key, p in self.parts().items()
        )

    def progressed(self, prior):
        old = prior.parts()
        for name, part in self.parts().items():
            if name not in old or (
                math.dist(old[name].tcp_mm, part.tcp_mm) >= 2
                or abs(old[name].gap_mm - part.gap_mm) >= 2
                or old[name].contact != part.contact
            ):
                return True
        return False

    def consistent(self, other):
        """Same contact and drive with only small measured settling motion."""
        return (
            self.grasp == other.grasp
            and math.isclose(self.drive, other.drive, abs_tol=1e-9, rel_tol=0)
            and self.contact == other.contact
            and abs(self.gap_mm - other.gap_mm) <= 3
            and math.dist(self.tcp_mm, other.tcp_mm) <= 5
            and self.last_release == other.last_release
            and self.released_at_mm == other.released_at_mm
            and self.failed_grasp == other.failed_grasp
        )

    def transition(self, target):
        if self.contact in ("lost", "empty"):
            return "verify_loss"
        if self.contact == "withdraw":
            return "withdraw"
        if self.grasp and self.grasp.item != target:
            return "prior_load"
        return self.contact

    def describe(self, target):
        stage = self.transition(target)
        msg = (
            f"Measured tick {self.step}: TCP mm {self.tcp_mm}, gap {self.gap_mm:.1f} mm, "
            f"drive {self.drive:.0f}%, inferred contact {self.contact}. "
            f"Current request {target}. Transition {stage}."
        )
        if self.failed_grasp:
            msg += f" Closure {self.failed_grasp.action} produced no measured grasp."
        if self.grasp and self.grasp.action == (0, 0, -1):
            msg += f" Load first observed outside any command. Item hypothesis {self.grasp.item}."
        elif self.grasp:
            msg += (
                f" Grasped item hypothesis {self.grasp.item} from executed "
                f"(version, seq, index) {self.grasp.action} at TCP {self.grasp.origin_mm} mm."
            )
        if self.last_release:
            msg += f" Last measured opening around {self.last_release.item} at {self.released_at_mm} mm."
        return msg


@dataclass(frozen=True)
class HandReading:
    """One synchronous sensor sample. Never populate from an object registry or score.

    A sensor adapter with contact estimation supplies contact and optionally an
    observed item hypothesis. ParallelJaw instead derives contact from encoders.
    """

    tcp_mm: tuple[float, float, float]
    gap_mm: float
    drive: float
    contact: str = "unknown"
    item: str = ""
    axis: tuple[float, float] | None = None


class PhysicalMemory:
    """Episode-local single-effector memory, independent of the current intent.

    A contact token belongs to the command which first acquired the load.
    Loss and opening are distinct from an observed release. A sensor dropout
    must never be interpreted as a release or authorize a new grasp.
    """

    depth = False
    constraints = ""

    def __init__(self):
        self.state = Physical(-1, (0, 0, 0), 0, 100, "unknown", None, None)
        self.separation = None
        self.loaded = False
        self._closing = None

    def validate(self, step, tcp, gap, drive):
        if step != self.state.step + 1:
            raise ValueError("Non-contiguous hand feedback")
        if (
            len(tcp) != 3
            or not all(math.isfinite(x) for x in (*tcp, gap, drive))
            or gap < 0
            or not 0 <= drive <= 100
        ):
            raise ValueError("Invalid hand measurement")

    def update(self, env, command, item, frame, stamp):
        return self.sample(env.step, env.read_hand(), command, item)

    def sample(self, step, sample, command, item):
        self.validate(step, sample.tcp_mm, sample.gap_mm, sample.drive)
        contact = sample.contact
        before = self.state
        # A loss record identifies the load whose support disappeared. It is
        # historical evidence, never custody of the next observed contact.
        # In contrast, unknown telemetry does not break an existing grasp.
        grasp = before.grasp if self.loaded or contact == "lost" else None
        released, where = before.last_release, before.released_at_mm
        xyz = tuple(float(v) for v in sample.tcp_mm)
        failed = (self._closing or before.failed_grasp) if contact == "empty" else None
        # A closing command has provenance, but no measured load yet. Keep its
        # source private through contiguous settling contacts. A later task
        # edit cannot claim that pending closure or relabel an existing load.
        if (
            contact not in ("closing", "touch", "contact", "carrying")
            or sample.drive > before.drive + 1e-9
        ):
            self._closing = None
        if contact == "closing" and not self.loaded:
            if self._closing is None:
                source = (command.version, command.seq, command.index) if command else (0, 0, -1)
                name = sample.item or (item if command else "") or "unknown"
                self._closing = Grasp(name, source, xyz)
            grasp = None
        elif contact in ("contact", "carrying"):
            if grasp is None:
                if self._closing and math.dist(self._closing.origin_mm, xyz) <= 5:
                    grasp = self._closing
                else:
                    source = (
                        (command.version, command.seq, command.index)
                        if command
                        else (0, 0, -1)
                    )
                    name = sample.item or (item if command else "") or "unknown"
                    grasp = Grasp(name, source, xyz)
            self._closing = None
            self.loaded = True
        elif contact in ("lost", "empty"):
            self.loaded = False
        elif contact in ("free", "withdraw", "touch"):
            if self.loaded:
                if before.contact != "opening" and contact != "withdraw":
                    # A vanished load with no observed opening cannot be called a deposit.
                    contact = "lost"
                else:
                    released, where = grasp, xyz
                self.loaded = False
            if contact != "lost":
                grasp = None
        elif contact not in ("opening", "unknown", "closing"):
            raise ValueError("Unrecognized contact observation")
        self.state = Physical(
            step,
            xyz,
            float(sample.gap_mm),
            # A constant interpolated setpoint can differ by a few ULPs
            # between solver samples. Raw commands and encoders stay in the log.
            round(float(sample.drive), 9),
            contact,
            grasp,
            released,
            where,
            failed,
        )
        return self.state

    def settled(self, views):
        return (
            not self.separation
            and self.state.contact in ("free", "contact", "carrying", "touch")
            and all(v.hand is None or self.state.consistent(v.hand) for v in views)
        )

    def protected(self, cmd):
        return cmd.line.startswith("GUARD ")

    def blocked(self, cmd):
        # The adapter also checks mechanism-specific limits in preflight and start.
        if self.state.contact == "unknown":
            return "Unobserved contact state"
        return ""


@dataclass(frozen=True, kw_only=True)
class Group(Physical):
    """One measured instant. Scalar fields refer to the indicated channel only."""

    effectors: dict[str, Physical]
    channel: str

    def parts(self):
        return self.effectors

    def consistent(self, other):
        return (
            isinstance(other, Group)
            and self.effectors.keys() == other.effectors.keys()
            and all(p.consistent(other.effectors[k]) for k, p in self.effectors.items())
        )

    def transition(self, target):
        return ", ".join(
            f"{k}={p.transition(target)}" for k, p in self.effectors.items()
        )

    def describe(self, target):
        return "\n".join(
            f"{k}: {p.describe(target)}" for k, p in self.effectors.items()
        )


class MultiHand(PhysicalMemory):
    """Parallel measurements, with separate custody and drive history per effector.

    An effector indicated by the command can acquire an intent-derived hypothesis.
    A passive channel never inherits another channel's action or the current goal.
    Two compatible hypotheses are not proof of a common physical object.
    """

    constraints = (
        "The effectors map is authoritative per hand. Scalar fields summarize only "
        "the named channel. Touch need not be a grasp. Holding can be shared, or one "
        "hand can act while another supports a load. Names are hypotheses only."
    )
    # Most restrictive measured condition first. No selection of the acting arm.
    phases = (
        "unknown",
        "lost",
        "empty",
        "opening",
        "closing",
        "withdraw",
        "carrying",
        "contact",
        "touch",
        "free",
    )

    def __init__(self):
        super().__init__()
        self.hands = {}

    def update(self, env, command, item, frame, stamp):
        readings = env.read_hands()
        if not self.hands:
            if not readings or not all(isinstance(k, str) and k for k in readings):
                raise ValueError("Expected fixed, named effector channels")
            self.hands = {k: PhysicalMemory() for k in sorted(readings)}
        if readings.keys() - self.hands.keys():
            raise ValueError("Effector configuration changed during execution")
        active = tuple(env.effectors(command.move)) if command else ()
        if command and (not active or set(active) - self.hands.keys()):
            raise ValueError("Missing or unknown command effector")
        samples = {}
        for name, memory in self.hands.items():
            v = readings.get(name)
            if v is None:
                old = memory.state
                v = HandReading(old.tcp_mm, old.gap_mm, old.drive)
            memory.validate(env.step, v.tcp_mm, v.gap_mm, v.drive)
            if v.contact not in self.phases:
                raise ValueError("Unrecognized effector contact observation")
            samples[name] = v
        parts = {
            k: h.sample(
                env.step,
                samples[k],
                command if k in active else None,
                item if k in active else "",
            )
            for k, h in self.hands.items()
        }
        channel = min(parts, key=lambda k: self.phases.index(parts[k].contact))
        self.state = Group(**vars(parts[channel]), effectors=parts, channel=channel)
        self.loaded = any(h.loaded for h in self.hands.values())
        return self.state

    def settled(self, views):
        return (
            bool(self.hands)
            and all(h.settled(()) for h in self.hands.values())
            and all(v.hand is not None and self.state.consistent(v.hand) for v in views)
        )
