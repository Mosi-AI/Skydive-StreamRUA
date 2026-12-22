"""Two calibrated ARX X5 channels. No assets, task labels or language inputs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ...bench.robodojo.isaac_motion import _TABLE, _angle, _tool
from ...bench.robodojo.x5 import BASES
from ...shared.dojo import pose
from ...shared.pose6 import PoseMove
from ..runtime.physical import HandReading
from .motion import JointMove, joint_segment

SIDES = {"L": "left", "R": "right"}
SHIFT = {side: 1000 * (float(pose.BASE[0]) - base[0]) for side, base in BASES.items()}
SYNTAX = "L|R MOVE6|LINEAR6|MOVEJ6 x y z roll pitch yaw grip ticks OR L|R JOINT q1 q2 q3 q4 q5 q6 grip ticks"
INSTRUCTIONS = """Two ARX X5 arms. One absolute command per line. Replace SIDE with L or R.
SIDE MOVE6 x y z roll pitch yaw grip ticks
SIDE LINEAR6 x y z roll pitch yaw grip ticks
SIDE MOVEJ6 x y z roll pitch yaw grip ticks
SIDE JOINT q1 q2 q3 q4 q5 q6 grip ticks
For synchronized motion put two complete commands with distinct sides and equal ticks on one line separated by &. Unaddressed arms and grippers maintain their previous setpoints.
MOVE6 uses straight XYZ and shortest rotation. MOVEJ6 interpolates joints to the given Cartesian pose, so the TCP path can curve. JOINT interpolates to explicit absolute joint angles in radians, q1..q5 ±6.28 and q6 ±3.14. Reset joint angles are zero. The reset posture is folded and horizontal. A straight-line rotation may hit a wrist limit. No automatic waypoints.
TCP = pad midpoint, table mm. X right (L -700..100, R -200..700), Y away from operator (-400..60), Z up (0..350, table at 0). Shoulder origins L(-300,-450,100.5) R(300,-450,100.5). Tips extend 12.6 mm beyond TCP and must stay above the tabletop. Downward reach approximately hypot(hypot(X-baseX,Y+450)-20,Z+141.2)<515 mm.
Roll pitch yaw are absolute degrees ±180, Rz(yaw) Ry(pitch) Rx(roll) relative to pointing down with closing axis +X. Positive yaw turns +X toward +Y. Grip is native motor command 0..100%. Unloaded gap in mm = max(0,1.08*grip-20). 100 fully open (88 mm), 18.52 zero gap, lower commands increase closing preload within motor limits. Actual gaps and independent pad forces are measured.
Duration 1..120 integer ticks at 25 Hz simulated. With length D metres and T=ticks/25 seconds, MOVE6 follows 3u²-2u³ (u=t/T), peak 1.5 D/T m/s halfway and zero endpoint speeds. LINEAR6 uses the same straight path at constant reference speed D/T through the final interval, with abrupt changes at segment boundaries. Encoder and contact speeds can differ. Rotation and gripper move concurrently. Joint steps over 0.5 rad/tick, unsafe tip height or unsolvable paths reject the line before motion."""


@dataclass(frozen=True)
class Patch:
    angle: float
    span_mm: float
    axis: tuple[float, float, float]

    def describe(self):
        return (
            f"{self.angle:+.1f} deg, span {self.span_mm:.1f} mm, "
            f"table unit vector ({','.join(f'{n:.3f}' for n in self.axis)})"
        )


def contact_axis(wrist, pads):
    """Resolve an unoriented line from the two anonymous tactile patches.

    Demean each side separately. Centroid disparity across jaws alone
    contains no evidence of a long axis. Suppress small or ambiguous
    footprints. The observation is local to this sample and cannot certify
    a rigid grasp, slip, or that both fingers even touch the same body.
    """
    if pads is None:
        return None
    if len(pads) != 2:
        raise ValueError("Expected two finger surfaces")
    if any(len(points) < 2 for points in pads):
        return None
    centre, forward, closing = _tool(wrist)
    plane = np.array((np.cross(closing, forward), -forward))
    surfaces = []
    for points in pads:
        xyz = np.asarray(points, dtype=float)
        if xyz.shape != (len(points), 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid tactile coordinates")
        xy = 1000 * (xyz - _TABLE - centre) @ plane.T
        surfaces.append(xy - xy.mean(axis=0))
    samples = np.concatenate(surfaces)
    weights, axes = np.linalg.eigh(samples.T @ samples)
    principal = axes[:, 1]
    # Require at least 2:1 RMS anisotropy and a resolvable baseline on both pads.
    span = min(float(np.ptp(surface @ principal)) for surface in surfaces)
    if span < 3.0 or weights[1] < 4 * weights[0]:
        return None
    if principal[0] < 0:
        principal = -principal
    angle = math.degrees(math.atan2(principal[1], principal[0]))
    return Patch(angle, span, tuple(map(float, principal @ plane)))


@dataclass(frozen=True)
class Tracking:
    """Synchronous X5 encoder minus drive setpoint at the last solver sample."""

    tick: int
    tcp_error_mm: tuple[float, float, float]
    joint_error_rad: tuple[float, ...]

    @classmethod
    def sample(cls, tick, measured, target, heading):
        q, drive = np.asarray(measured, dtype=float), np.asarray(target, dtype=float)
        if (
            q.shape != (6,)
            or drive.shape != (6,)
            or not np.isfinite([q, drive]).all()
            or not math.isfinite(heading)
        ):
            raise ValueError("Invalid X5 tracking sample")
        # Within each arm the fixed base translation cancels in the difference.
        delta = pose.forward(q, heading)[0] - pose.forward(drive, heading)[0]
        return cls(tick, tuple(map(float, 1000 * delta)), tuple(map(float, q - drive)))

    def describe(self):
        # Keep all six signed errors on disk. Summarize the largest for text.
        i = max(range(6), key=lambda j: abs(self.joint_error_rad[j]))
        joint = round(self.joint_error_rad[i], 3)
        xyz = [round(mm, 1) for mm in self.tcp_error_mm]
        if not joint and not any(xyz):
            return "~0"
        angle = f"q{i + 1}{joint:+.3f}" if joint else "q~0"
        coords = ",".join(f"{v or 0:g}" for v in xyz)
        return f"({coords}){angle}"


@dataclass
class Segment:
    """Measured peaks and tracking at the last dispatched tick of a packet."""

    first_tick: int
    last_tick: int = -1
    velocity_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    speed_tick: int = -1
    force_n: list[float] = field(default_factory=lambda: [0.0, 0.0])
    force_ms: list[int] = field(default_factory=lambda: [0, 0])
    initial_angle: float | None = None
    final_angle: float | None = None
    tracking: Tracking | None = None
    dispatch: str = "partial"

    def add(
        self, tick, previous, measured, heading, pads, patch=None, *, tracking, issued_all
    ):
        first = self.last_tick < 0
        if tick != (self.first_tick if first else self.last_tick + 1):
            raise ValueError("Non-contiguous X5 motion feedback")
        if tracking.tick != tick:
            raise ValueError("Mismatched X5 tracking tick")
        # Translation of the fixed base cancels for either arm. Use the full
        # 40 ms control interval, not short spikes during solver interpolation.
        start = pose.forward(previous, heading)[0]
        end = pose.forward(measured, heading)[0]
        velocity = (end - start) * 25
        forces = np.asarray(pads, dtype=float)
        if (
            forces.shape != (10, 2)
            or not np.isfinite(forces).all()
            or (forces < 0).any()
            or not np.isfinite(velocity).all()
        ):
            raise ValueError("Invalid X5 motion feedback")
        if first or math.hypot(*velocity) > math.hypot(*self.velocity_m_s):
            self.velocity_m_s = tuple(map(float, velocity))
            self.speed_tick = tick
        for pad, index in enumerate(forces.argmax(axis=0)):
            value = float(forces[index, pad])
            if value > self.force_n[pad]:
                at = 40 * (tick - self.first_tick) + 4 * (int(index) + 1)
                self.force_n[pad] = value
                self.force_ms[pad] = at
        if first:
            self.initial_angle = patch.angle if patch else None
        self.final_angle = patch.angle if patch else None
        self.tracking = tracking
        self.dispatch = "issued" if issued_all else "partial"
        self.last_tick = tick

    def describe(self):
        velocity = ",".join(
            f"{v:.3f}" if abs(v) >= 0.0005 else "0" for v in self.velocity_m_s
        )
        peaks = "/".join(
            f"{value:.2f}@{stamp}" if stamp else "0"
            for value, stamp in zip(self.force_n, self.force_ms, strict=True)
        )

        def angle(value):
            return "?" if value is None else f"{value:+.1f}"

        axis = ""
        if self.initial_angle is not None or self.final_angle is not None:
            axis = f" {angle(self.initial_angle)}>{angle(self.final_angle)}deg"
        error = self.tracking.describe() if self.tracking else "?"
        return f"({velocity})@{self.speed_tick} {peaks}{axis} d{error}"


@dataclass(frozen=True)
class LinearMove(PoseMove):
    """A single constant-rate pose interpolation, with the same position limits."""


@dataclass(frozen=True)
class Axes:
    q: tuple[float, ...]
    grip: float
    ticks: int


@dataclass(frozen=True)
class Command:
    targets: tuple[tuple[str, PoseMove | Axes], ...]

    @property
    def ticks(self):
        return self.targets[0][1].ticks


def _channel(line):
    parts = line.split()
    if len(parts) != 10 or parts[0] not in SIDES:
        raise ValueError(f"Expected {SYNTAX}")
    side, kind = SIDES[parts[0]], parts[1]
    numeric = "MOVE6 " + " ".join(parts[2:])
    if kind == "JOINT":
        values = PoseMove.parse(numeric, [(-math.tau, math.tau)] * 3)
        angles = (values.x, values.y, values.z, values.roll, values.pitch, values.yaw)
        if np.any(np.abs(angles) > pose.LIMITS):
            raise ValueError("X5 joint or wrist outside radian limits")
        return side, Axes(angles, values.grip, values.ticks)
    modes = {"MOVEJ6": JointMove, "MOVE6": PoseMove, "LINEAR6": LinearMove}
    if kind not in modes:
        raise ValueError(f"Expected {SYNTAX}")
    limits = ((-700, 100) if side == "left" else (-200, 700), *pose.LIMITS_XYZ[1:])
    cls = modes[kind]
    return side, cls.parse(numeric, limits)


def parse(line):
    if not isinstance(line, str) or "\n" in line or "\r" in line or line.count("&") > 1:
        raise ValueError("Expected one or two complete arm targets on a single line")
    targets = tuple(_channel(part) for part in line.split("&"))
    if len({side for side, _ in targets}) != len(targets):
        raise ValueError("Duplicate arm in one packet")
    if len({move.ticks for _, move in targets}) != 1:
        raise ValueError("Synchronized arm commands require equal durations")
    return Command(targets)


def bias(wrist, angles):
    """Use measured reset heading, including the native base quaternion rounding."""
    _, direction, _ = _tool(wrist)
    return _angle(direction) - angles[0] - math.pi / 2


def _axes(move, measured, drive):
    start = np.asarray(measured, dtype=float)
    goal = np.asarray(move.q, dtype=float)
    if (
        start.shape != (6,)
        or goal.shape != (6,)
        or not np.isfinite([start, goal]).all()
        or np.any(abs(goal) > pose.LIMITS)
    ):
        raise ValueError("Invalid X5 joint vector")
    t = np.arange(1, move.ticks + 1, dtype=float) / move.ticks
    blend = t * t * (3 - 2 * t)
    q = start + blend[:, None] * (goal - start)
    if (
        np.max(np.abs(np.diff(q, axis=0, prepend=start[None, :])))
        > pose.MAX_TICK_JOINT_RAD
    ):
        raise ValueError("JOINT exceeds 0.5 rad per tick")
    jaw = drive + blend * (move.grip / 100.0 - drive)
    jaw[-1] = move.grip / 100.0
    return q, jaw


def plan(side, move, measured, drive, heading, loaded_gap_mm=0):
    """All channels preflight before the caller publishes either trajectory."""
    if not math.isfinite(drive) or not 0 <= drive <= 1:
        raise ValueError("Invalid X5 motor drive")
    if isinstance(move, Axes):
        q, jaw = _axes(move, measured, drive)
    else:
        # The X5 bases differ by a translation; both use the same joint chain.
        local = replace(move, x=move.x + SHIFT[side])
        if type(local) is JointMove:
            q, jaw = joint_segment(local, measured, drive, heading, native_drive=True)
        else:
            linear = type(local) is LinearMove
            target = PoseMove(**vars(local)) if linear else local
            q, jaw = pose.segment(
                target, measured, drive, heading, native_drive=True, linear=linear
            )
    for i, (angles, opening) in enumerate(zip(q, jaw, strict=True)):
        tcp, axes = pose.forward(angles, heading)
        half_gap = max(0.0005 * loaded_gap_mm, opening * 0.054 - 0.010)
        tip_z = tcp[2] + 0.0126 * axes[2, 0] - half_gap * abs(axes[2, 1])
        if tip_z < -1e-6:
            raise ValueError(
                f"{side} fingertip {-1000 * tip_z:.2f} mm below table at tick {i + 1}"
            )
    return q, jaw


def drive_percent(drive):
    return min(100.0, max(0.0, drive * 100))


def reading(wrist, slides, drive, previous, pads):
    """Anonymous pad pressure and blocked travel distinguish touch from pinch.

    A sleeping constrained joint may retain a blocked gap even when PhysX
    emits no fresh impulse. A disappearing free-moving load remains a loss
    for the common physical memory to assess. No actor matching is used.
    """
    tcp, _, axis = _tool(wrist)
    percent = drive_percent(drive)
    gap = max(0.0, 1000 * sum(slides))
    nominal = max(0.0, 108 * drive - 20)
    blocked = gap - nominal > 0.15
    touched = any(max(pair) > 0.01 for pair in pads)
    pinched = any(min(pair) > 0.01 for pair in pads[-3:])
    loaded = previous and previous.contact in ("contact", "carrying")
    if previous and percent > previous.drive + 1e-6 and (loaded or gap < nominal - 0.2):
        phase = "opening"
    elif blocked and (pinched or loaded):
        phase = "contact" if pinched else "carrying"
    elif touched:
        phase = "touch"
    elif previous and percent < previous.drive - 1e-6 and blocked:
        phase = "closing"
    else:
        phase = "free"
    return HandReading(
        tuple(map(float, tcp * 1000)),
        gap,
        percent,
        phase,
        axis=tuple(map(float, axis[:2])),
    )


def describe(side, wrist, joints, hand, pads, applied):
    _, pointing, closing = _tool(wrist)
    forces = np.max(pads, axis=0).round(2).tolist()
    return (
        f"{side}: TCP mm {np.round(hand.tcp_mm, 1).tolist()}, pointing {pointing.round(3).tolist()}, "
        f"closing {closing.round(3).tolist()}, projected jaw yaw {math.degrees(_angle(closing)):.1f} deg, "
        f"q rad {np.round(joints, 4).tolist()}, gap {hand.gap_mm:.2f} mm, "
        f"drive {hand.drive:.2f}%, current actuator gap target {1000 * sum(applied[6:]):.2f} mm, "
        f"latest tick peak pad loads N {forces}."
    )


def check_pair(measured, applied, plans, headings, *, drives=None):
    """Check synchronized, piecewise joint-linear references, never retime them.

    Each 8-vector has six encoder angles and two separate slides in metres.
    Sweep references only. Dynamic PhysX tracking and payloads are unknown.
    """
    sides = tuple(SIDES.values())
    if not plans or plans.keys() - set(sides):
        raise ValueError("Expected X5 arm trajectories")
    n = len(next(iter(plans.values()))[0])
    path = np.empty((n + 1, 2, 8))
    initial = np.empty((2, 2, 2))
    for k, side in enumerate(sides):
        q, target = (np.asarray(x.get(side), float) for x in (measured, applied))
        if (
            not n
            or q.shape != (8,)
            or target.shape != (8,)
            or not np.isfinite([q, target]).all()
        ):
            raise ValueError(f"Missing {side} X5 encoders or drive")
        initial[:, k] = target[6:]
        path[0, k] = q
        path[1:, k] = target
        if side in plans:
            angles, grip = map(np.asarray, plans[side])
            if angles.shape != (n, 6) or grip.shape != (n,):
                raise ValueError("Unsynchronized X5 trajectories")
            path[1:, k, :6] = angles
            path[1:, k, 6:] = 0.054 * grip[:, None] - 0.010
        if drives is not None:
            drive = float(drives.get(side, math.nan))
            if not 0 <= drive <= 1:
                raise ValueError("Invalid X5 drive")
            initial[1, k] = 0.054 * drive - 0.010
    yaw = [math.pi / 2 + headings.get(s, math.nan) for s in sides]
    if not np.isfinite(path).all() or not np.isfinite(yaw).all():
        raise ValueError("Invalid X5 trajectory or calibration")

    # X5A.urdf collision STL convex hull bounds in link mm, rounded
    # outwards to 0.1 mm. Split the wrist at X=19/51 and each finger at
    # X=102.57/142.57, including hull edge intersections at each cut.
    # The finger rows include the joint7/8 origins in link6 coordinates.
    bounds = np.array(
        [
            [-30, -30, -0.1, 30, 30, 62.5],
            [-22, -39.3, -0.1, 37.5, 39.3, 57.5],
            [-292, -30.3, -28.1, 28.1, 36.3, 28.1],
            [-17.6, -38.3, -84.6, 273.6, 38.3, 17.6],
            [-17.4, -31.3, -86.5, 98.8, 31.5, 17.6],
            [-31, -31, 1.9, 32, 31, 115.1],
            [-0.1, -42, -28.9, 19, 42, 29.1],
            [18.9, -72.9, -29.8, 51.1, 72.9, 30.2],
            [51, -87, -30, 84, 87, 30.4],
            [71.5, 5.1, -30.7, 102.6, 37.8, 30.4],
            [102.5, 0.4, -25.2, 142.6, 29.7, 24.9],
            [142.5, 0.4, -10.7, 157.6, 9.5, 10.4],
            [71.5, -37.8, -30.7, 102.6, -5.1, 30.4],
            [102.5, -29.7, -25.2, 142.6, -0.4, 24.9],
            [142.5, -9.5, -10.7, 157.6, -0.4, 10.4],
        ]
    )
    # A blocked slide may stay at its measured position despite preload.
    # Native target slew limiting can also leave a held command in flight.
    # Never reserve a future opening in an earlier interval.
    slides = np.concatenate((initial, path[..., 6:])) * [1000, -1000]
    boxes = np.tile(bounds, (n, 2, 1, 1))
    boxes[..., -6:, 1] += np.minimum.accumulate(slides, axis=0)[3:].repeat(3, axis=-1)
    boxes[..., -6:, 4] += np.maximum.accumulate(slides, axis=0)[3:].repeat(3, axis=-1)
    local = (boxes[..., 3:] + boxes[..., :3]) / 2
    half = (boxes[..., 3:] - boxes[..., :3]) / 2
    frames = np.minimum(np.arange(len(bounds)), 6)
    base = 1000 * (np.array([BASES[s] for s in sides]) - _TABLE)
    base_axes = np.stack([pose.rz(a) for a in yaw])
    offsets = np.array(
        [
            [0, 0, 60.5],
            [20, 0, 40],
            [-264, 0, 0],
            [245, 0, -56],
            [67.75, 0.5, -86.5],
            [28.95, 0, 86.5],
        ]
    )

    def geometry(q, ticks):
        # Batched X5A joint frames, same transform order as pose.forward.
        p = np.broadcast_to(base, (*q.shape[:-1], 3))
        r = np.broadcast_to(base_axes, (*p.shape, 3))
        points, axes = [p], [r]
        for m, (j, k) in enumerate(((0, 1), (2, 0), (2, 0), (2, 0), (0, 1), (1, 2))):
            p = p + r @ offsets[m]
            if m in (2, 5):
                r = r @ pose.rx(pose.TWIST if m == 2 else -pose.TWIST)
            angle = q[..., m, None]
            cos, sin = np.cos(angle), np.sin(angle)
            u, v = r[..., j], r[..., k]
            r = r.copy()
            r[..., j], r[..., k] = u * cos + v * sin, v * cos - u * sin
            points.append(p)
            axes.append(r)
        r = np.stack(axes, -3)[..., frames, :, :]
        c = np.stack(points, -2)[..., frames, :] + (r @ local[ticks, ..., None])[..., 0]
        return c, r * half[ticks, ..., None, :]

    # Bound the chord error for every moving corner. For each rotated link
    # vector of length L the second derivative is <= L * sum(|dq|)^2 for
    # ancestor joint changes dq over a unit interval. A chord misses by at
    # most max|p''|/8. Subdivide only if no separating plane certifies it.
    reach = np.linalg.norm(offsets[1:], axis=1)
    radius = np.linalg.norm(abs(local) + half, axis=-1).max(axis=(0, 2))
    ticks = np.arange(n)
    q = np.stack((path[:-1, :, :6], path[1:, :, :6]))
    # A held arm can stay at its measured pose or track its applied setpoint.
    for k, side in enumerate(sides):
        if side not in plans and not np.array_equal(path[0, k, :6], path[1, k, :6]):
            held = q.copy()
            held[:, :, k] = path[0, k, :6]
            q = np.concatenate((q, held), axis=1)
            ticks = np.tile(ticks, 2)

    while ticks.size:
        w = np.cumsum(abs(q[1] - q[0]), axis=-1) ** 2
        error = (w[..., :-1] @ reach + w[..., -1] * radius).sum(axis=1) / 8
        c, edge = geometry(q, ticks)
        extent = abs(edge).sum(axis=-1)
        lo, hi = (c - extent).min(axis=0), (c + extent).max(axis=0)
        gap = np.maximum(
            lo[:, 0, :, None] - hi[:, 1, None, :], lo[:, 1, None, :] - hi[:, 0, :, None]
        )
        i, left, right = np.nonzero(gap.max(axis=-1) <= error[:, None, None])
        if not len(i):
            return
        # Oriented-box separating axes: six face normals and nine edge crosses.
        a, b = edge[:, i, 0, left], edge[:, i, 1, right]
        u, v = a.swapaxes(-1, -2), b.swapaxes(-1, -2)
        cross = np.cross(u[..., :, None, :], v[..., None, :, :])
        axes = np.concatenate((u, v, cross.reshape(*u.shape[:2], 9, 3)), axis=2)
        axes = np.concatenate((axes[0], axes[1]), axis=1)
        d = c[:, i, 0, left] - c[:, i, 1, right]
        offset = (axes @ d[..., None])[..., 0]
        span = abs(axes @ a).sum(axis=-1) + abs(axes @ b).sum(axis=-1)
        collision = (abs(offset) <= span).all(axis=-1).any(axis=0)
        margin = np.linalg.norm(axes, axis=-1) * error[i, None]
        clear = (
            ((offset - span).min(axis=0) > margin)
            | ((offset + span).max(axis=0) < -margin)
        ).any(axis=1)
        # Resolve grazing configurations only down to native float32 metre precision.
        blocked = collision | (~clear & (error[i] <= np.spacing(np.float32(1)) * 1000))
        if blocked.any():
            tick = ticks[i[blocked]].min() + 1
            raise ValueError(f"X5 inter-arm clearance violation in tick {tick}")
        keep = np.unique(i[~clear])
        first, last = q[:, keep]
        middle = (first + last) / 2
        q = np.stack((np.vstack((first, middle)), np.vstack((middle, last))))
        ticks = np.tile(ticks[keep], 2)
