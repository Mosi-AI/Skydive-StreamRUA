"""Optional Cartesian parallel-jaw contact estimator and geometric interlocks."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .freshness import MAX_AGE_STEPS, recent
from .physical import Grasp, Physical, PhysicalMemory


@dataclass(frozen=True)
class Clearance:
    step: int
    ns: int
    xy: tuple[float, float]
    axis: tuple[float, float]
    offset: float
    margin: float

    @property
    def tight(self):
        return self.margin <= 2

    @property
    def clear(self):
        return self.margin >= 4

    def follows(self, prior):
        return bool(
            prior
            and 0 < self.step - prior.step <= MAX_AGE_STEPS
            and self.ns > prior.ns
            and math.dist(self.xy, prior.xy) <= 5
            and (
                self.clear
                and prior.clear
                or self.tight
                and prior.tight
                and self.offset * prior.offset > 0
            )
        )


class ReleaseGuard:
    """An open drive does not prove both pads cleared the returned object.

    Track a single visible compact footprint at the measured opening point.
    Compare it with the measured hand at *exposure*, never with a later pose.
    """

    constraints = (
        "\nUntil the pads are clear, only a guarded, open, slow (<=20 mm/s) "
        "pressure-relieving adjustment is safe. Preserve orientation and height, "
        "limit travel to 15 mm, cross-axis travel to 2 mm and provide >=4 mm "
        "predicted clearance. You may request fresh observations or decline."
    )

    @staticmethod
    def _near(patches, origin):
        return [
            p
            for p in patches
            if 15 <= min(p["dx"], p["dy"])
            and max(p["dx"], p["dy"]) <= 80
            and p["high"] >= 20
            and math.dist((p["x"], p["y"]), origin[:2]) <= 25
        ]

    @classmethod
    def arm(cls, hand, frame, stamp, *, width=None):
        load = hand.last_release
        if hand.contact != "withdraw" or not load:
            return None
        patches = cls._near(frame.patches, hand.tcp_mm) if recent(frame, hand.step, stamp) else []
        # The compact-footprint test is inapplicable to a merged support surface.
        if (
            not patches
            and recent(frame, hand.step, stamp)
            and any(
                min(p["dx"], p["dy"]) > 90
                and abs(p["x"] - hand.tcp_mm[0]) <= p["dx"] / 2
                and abs(p["y"] - hand.tcp_mm[1]) <= p["dy"] / 2
                for p in frame.patches
            )
        ):
            return None
        size = (patches[0]["dx"], patches[0]["dy"]) if len(patches) == 1 else None
        return cls(hand, size, width, stamp)

    def __init__(self, hand, size, width, stamp):
        self.opening = hand
        self.size, self.width = size, width
        self.samples = deque(maxlen=MAX_AGE_STEPS + 1)
        self.after = hand.step
        self.started = stamp
        self.last = self.owner = None
        self.suspect, self.confirmed = size is None, False

    def sample(self, hand, axis):
        self.samples.append((hand.step, (hand, tuple(float(v) for v in axis))))

    def observe(self, frame, owner):
        if frame.step <= self.after:
            return None
        if self.owner != owner:
            self.owner, self.last, self.confirmed = owner, None, False
        self.after = frame.step
        previous, self.last, self.confirmed = self.last, None, False
        pair = dict(self.samples).get(frame.step)
        patches = self._near(frame.patches, self.opening.tcp_mm)
        if not pair or len(patches) != 1:
            return None
        hand, axis = pair
        p = patches[0]
        size = p["dx"], p["dy"]
        # A tilted or diagonal jaw makes an axis-aligned box unreliable.
        if (
            hand.drive < 99
            or hand.gap_mm < 70
            or max(map(abs, axis)) < 0.98
            or self.size
            and any(abs(a - b) > max(6, 0.15 * b) for a, b in zip(size, self.size))
        ):
            return None
        xy = p["x"], p["y"]
        offset = sum((x - t) * u for x, t, u in zip(xy, hand.tcp_mm, axis))
        width = sum(d * abs(u) for d, u in zip(size, axis))
        if self.width and abs(self.width - width) > max(8, self.width * 0.20):
            return None
        margin = (hand.gap_mm - width) / 2 - abs(offset)
        self.last = Clearance(frame.step, frame.ns, xy, axis, offset, margin)
        self.confirmed = self.last.follows(previous)
        self.suspect |= not self.last.clear
        return self.last

    def permits(self, cmd, hand, previous):
        """Only a guarded Astra correction, reducing offset without lifting."""
        v, m = self.last, cmd.move
        if not (
            v
            and v.tight
            and self.confirmed
            and cmd.line.startswith("GUARD ")
            and m.grip == 100
            and m.speed <= 20
            and (m.pitch, m.yaw, m.roll) == (previous.pitch, previous.yaw, previous.roll)
            and abs(m.z - hand.tcp_mm[2]) <= 1
            and hand.contact == "withdraw"
            and hand.gap_mm >= 70
            and hand.drive >= 99
        ):
            return False
        dx, dy = m.x - hand.tcp_mm[0], m.y - hand.tcp_mm[1]
        u, w = v.axis
        remaining = abs(v.offset - dx * u - dy * w)
        return (
            math.hypot(dx, dy) <= 15
            and abs(dx * w - dy * u) <= 2
            and remaining < abs(v.offset)
            and v.margin + abs(v.offset) - remaining >= 4
        )


class ParallelJaw(PhysicalMemory):
    """Cartesian parallel jaws with optional tabletop depth in millimetres.

    This tabletop calibration expects absolute x/y/z, grip, speed and orientation
    fields. The shipping thresholds require at least 25 mm of blocked opening.
    The optional RGB-D checks assume the calibrated tabletop frame, including
    70 mm of clear aperture. Other mechanisms can supply their own estimates
    to PhysicalMemory without enabling this estimator.
    """

    constraints = (
        "Guard changes in jaw drive at a stationary contact pose. Transport requires "
        "measured grip. Release requires nearby support. A second grasp requires "
        "an open, clear hand."
    )

    def __init__(self, *, stroke_mm=80, depth=True, min_contact_mm=25, loss_gap_mm=20):
        super().__init__()
        if not all(math.isfinite(v) for v in (stroke_mm, min_contact_mm, loss_gap_mm)):
            raise ValueError("Invalid parallel jaw calibration")
        self.stroke = stroke_mm
        self.open_gap = stroke_mm - 10
        # Closure requires 8 mm of resistance and 2 mm of open-side margin.
        if not (0 < loss_gap_mm <= min_contact_mm and max(8, min_contact_mm) < self.open_gap - 2):
            raise ValueError("No resolvable parallel jaw contact band")
        self.min_contact = min_contact_mm
        self.loss_gap = loss_gap_mm
        self.depth = depth
        self.stable = self.lost = self.empty = 0
        self.loaded = False
        self.goal = None
        self.separation = None
        self.held_width = None
        self.near_support = None
        self.withdrawal = None

    def update(self, env, command, item, frame, stamp):
        reading = env.read_hand()
        before = self.state
        after = self.sample(env.step, reading.tcp_mm, reading.gap_mm, reading.drive, command, item)
        if (
            self.depth
            and before.grasp
            and before.grasp == after.last_release
            and after.contact == "withdraw"
        ):
            self.separation = ReleaseGuard.arm(after, frame, stamp, width=self.held_width)
        if self.separation:
            if reading.axis is None:
                raise ValueError("Missing finger axis for clearance measurement")
            self.separation.sample(after, reading.axis)
        return after

    def protected(self, cmd):
        return super().protected(cmd) or cmd.move.z < 175 or cmd.move.grip != self.state.drive

    def near(self, cmd, point):
        return math.dist(point, (cmd.move.x, cmd.move.y)) <= 24

    def displaced(self, cmd, point):
        m = cmd.move
        return (m.z < 150 or m.grip < 100) and math.dist((m.x, m.y), point) <= 18

    def settled(self, views):
        p = self.state
        return (
            super().settled(views)
            and not self.lost
            and all(abs(v.tcp_z_mm - p.tcp_mm[2]) <= 12 for v in views)
            and (p.contact != "free" or p.gap_mm >= self.open_gap and p.drive >= 99)
        )

    def sample(self, step, tcp, gap, drive, command, item):
        prior = self.state
        self.validate(step, tcp, gap, drive)
        position = tuple(round(float(v), 2) for v in tcp)
        gap, drive = float(gap), round(float(drive), 2)
        contact, grasp, released = prior.contact, prior.grasp or self._closing, prior.last_release
        released_at = prior.released_at_mm
        if (
            not grasp
            and command
            and command.move.grip < 100
            and drive < prior.drive
            and contact in ("free", "unknown")
        ):
            grasp = Grasp(item, (command.version, command.seq, command.index), prior.tcp_mm)
            self._closing = grasp
            contact = "closing"
            self.stable = self.lost = self.empty = 0
            self.loaded = False
            self.goal = command.move.grip
            self.held_width = None

        if grasp:
            opening = command and command.move.grip == 100 and drive > prior.drive
            if opening:
                contact = "opening"
            if contact == "opening":
                if gap >= self.open_gap and drive >= 99:
                    # Opening after a missed pick or slip is not a deposit.
                    if self.loaded:
                        released, released_at = grasp, position
                    contact, grasp = "withdraw", None
                    self.withdrawal = position
                    self.loaded = False
                    self.stable = self.lost = self.empty = 0
            elif contact == "closing":
                # The fingers came to rest against resistance before reaching
                # their drive width. A command alone never proves contact.
                blocked = (
                    self.min_contact < gap < self.open_gap - 2
                    and gap > drive * self.stroke / 100 + 8
                )
                self.stable = self.stable + 1 if blocked and abs(gap - prior.gap_mm) < 1 else 0
                unloaded = abs(drive - self.goal) < 1 and gap <= drive * self.stroke / 100 + 4
                self.empty = self.empty + 1 if unloaded else 0
                if self.stable >= 3:
                    contact = "contact"
                    self.loaded = True
                elif self.empty >= 3:
                    contact = "empty"
            elif contact in ("contact", "carrying"):
                # Even a partly closed drive can reach its unloaded gap on slip.
                unloaded = gap < self.loss_gap or gap <= drive * self.stroke / 100 + 4
                self.lost = self.lost + 1 if unloaded else 0
                if self.lost >= 2:
                    contact = "lost"
                    self.loaded = False
                elif position[2] - grasp.origin_mm[2] >= 25:
                    contact = "carrying"
        elif contact == "withdraw":
            # A transient narrowing must never erase the obligation to clear
            # the load, even if the queue is replaced between the two samples.
            if position[2] >= 175 and not self.separation and gap >= self.open_gap and drive >= 99:
                contact = "free"
                self.withdrawal = None
        elif gap >= self.open_gap and drive >= 99:
            contact = "free"
        else:
            contact = "unknown"
        if grasp and position[2] <= grasp.origin_mm[2] + 10:
            self.near_support = self.near_support or position
        else:
            self.near_support = None
        if contact in ("contact", "carrying") and not self.lost:
            self.held_width = gap
        # A pending closure still constrains motion (including empty and
        # reopening), but must not appear in a model's list of held items.
        if self.loaded or grasp is None:
            self._closing = None
        measured = None if self._closing else grasp
        self.state = Physical(
            step, position, gap, drive, contact, measured, released, released_at,
            failed_grasp=self._closing if contact == "empty" else None,
        )
        return self.state

    def blocked(self, cmd):
        """Physical preconditions for preview and start. No user or target input."""
        p, m = self.state, cmd.move
        xy = (m.x, m.y)
        travel = math.dist(p.tcp_mm[:2], xy)
        if p.contact == "withdraw" and (
            m.grip != 100
            or travel > 15
            or m.z < p.tcp_mm[2] - 3
            or self.withdrawal
            and (math.dist(self.withdrawal[:2], xy) > 15 or m.z < self.withdrawal[2] - 3)
        ):
            return "Fingers are not clear. Closing, descending or sweeping risks contact"
        bound = p.grasp or self._closing
        if bound:
            origin = bound.origin_mm
            if p.contact not in ("lost", "empty") and m.z < origin[2] - 10:
                return "Load may strike the support below the measured contact height"
            if p.contact in ("lost", "empty"):
                if (
                    m.grip == 100
                    and cmd.line.startswith("GUARD ")
                    and travel <= 5
                    and abs(m.z - p.tcp_mm[2]) <= 5
                ):
                    return ""
                return "Grip lost or empty. Only guarded opening within 5 mm is authorized"
            # A sequence of short segments must obey the same bound as a
            # single sweep. A fresh low approach starts at its measured pose.
            if (travel > 15 and min(p.tcp_mm[2], m.z) <= origin[2] + 10) or (
                self.near_support and math.dist(self.near_support[:2], xy) > 15
            ):
                return "Lateral travel with a load near the support risks dragging or collision"
            if p.contact == "opening" and (
                m.grip != 100 or travel > 5 or abs(m.z - p.tcp_mm[2]) > 5
            ):
                return "Wait for measured opening before withdrawal or a new grasp"
            if m.grip > p.drive:
                if (
                    m.grip != 100
                    or not cmd.line.startswith("GUARD ")
                    or travel > 10
                    or p.tcp_mm[2] > origin[2] + 38
                    or abs(m.z - p.tcp_mm[2]) > 10
                ):
                    return "Release requires nearby support, GUARD, and a stationary pose"
            elif p.contact == "closing" and (travel > 10 or abs(m.z - p.tcp_mm[2]) > 10):
                return "Transport requires measured stable contact"
            elif m.grip < p.drive and (
                not cmd.line.startswith("GUARD ") or travel > 10 or abs(m.z - p.tcp_mm[2]) > 10
            ):
                return "Change grip only in place with a guarded command"
        elif m.grip < 100 and (
            p.contact != "free"
            or p.gap_mm < self.open_gap
            or travel > 12
            or abs(m.z - p.tcp_mm[2]) > 10
            or p.tcp_mm[2] > 150
            or not cmd.line.startswith("GUARD ")
        ):
            return "Closing requires a free open hand, GUARD and a stationary contact pose"
        return ""


def surface_changes(baseline, exposure, *, origin=None):
    """List all physically plausible correspondences, without selecting an object.

    With a known source, also recognize a return to that surface's origin.
    Reject obvious hand occlusions.
    """

    def candidates(surfaces):
        return [p for p in surfaces if p[4] >= 20 and 15 <= min(p[2:4]) <= exposure.gap_mm]

    before, after = candidates(baseline), candidates(exposure.surfaces)
    if exposure.gap_mm < 70 or exposure.tcp_z_mm < 150:
        return []

    def possible(a, b):
        travel = math.dist(a[:2], b[:2])
        if origin is not None:
            if math.dist(a[:2], origin) > 8:
                return False
            if travel <= 18:
                return True
        return (
            24 <= travel <= 4 * max(a[2:4])
            and all(math.dist(a[:2], x[:2]) > 18 for x in after)
            and all(math.dist(b[:2], x[:2]) > 18 for x in before)
        )

    return [
        (a[:2], b[:2])
        for a in before
        for b in after
        if possible(a, b) and all(abs(x - y) <= max(6, x * 0.18) for x, y in zip(a[2:], b[2:]))
    ]


def displacement(baseline, exposure, *, origin=None):
    """A specific destination is evidence only with a unique correspondence."""
    changes = surface_changes(baseline, exposure, origin=origin)
    return changes[0] if len(changes) == 1 else None


def near_change(a, b, tolerance=8):
    return bool(a and b and all(math.dist(x, y) <= tolerance for x, y in zip(a, b, strict=True)))


def approach_conflict(change, active, pending):
    """Compare against the authorized approach. Never infer identity from depth.

    A far-away surface moving near an unrelated route is insufficient. A free
    waypoint alone does not define the intended pickup if a guarded goal follows.
    """
    if not change:
        return None
    moves = ([active] if active else []) + list(pending)
    for cmd in moves:
        m = cmd.move
        if m.grip != 100 or m.z < 175 or cmd.line.startswith("GUARD "):
            return float(math.dist((m.x, m.y), change[0]) <= 24)
    if not moves:
        return None
    m = moves[-1].move
    if math.dist((m.x, m.y), change[0]) <= 24:
        return 1.0
    # The far endpoint may still be streaming. Use only complete admitted
    # waypoints and a short forward projection, never a partial model line.
    if len(moves) >= 2:
        prev = moves[-2].move
        dx, dy = m.x - prev.x, m.y - prev.y
        span = math.hypot(dx, dy)
        if span >= 20:
            ux, uy = change[0][0] - m.x, change[0][1] - m.y
            along = (dx * ux + dy * uy) / span
            if 0 < along <= min(1.5 * span, 120) and abs(dx * uy - dy * ux) / span <= 18:
                return 0.65
    return None
