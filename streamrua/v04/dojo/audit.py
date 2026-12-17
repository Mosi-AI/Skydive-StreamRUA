"""Reconstruct native X5 actuator references from the streamed model trace.

Independent of the placement scorer, simulator and numerical IK implementation.
Only Python's standard library is needed for this pass.
"""

from __future__ import annotations

import math

from ...actions.isaac_audit import (
    _ARM,
    _JAW,
    _feedback,
    _forward,
    _integer,
    _joints,
    _references,
    _require,
    _vector,
)


def _identity(event):
    return event["seq"], event["index"], event["line"]


def _starts(events):
    requested = last = 0
    sources, runs, starts = {}, {}, {}
    for record in events:
        kind = record["kind"]
        step = _integer(record["step"])
        _require(step >= last, "out-of-order execution trace")
        last = step
        if kind == "request":
            requested += 1
            _require(record["version"] == requested, "version order")
        elif kind == "dispatch":
            seq = _integer(record["seq"])
            _require(
                seq == len(runs) + 1 and requested == record["version"],
                "generation order",
            )
            runs[seq] = ""
        elif kind == "worker" and record["event"] == "delta" and not record["stale"]:
            runs[record["id"]] += record["text"]
        elif kind == "line":
            seq, index, line = _identity(record)
            original = [
                s.strip(" \t\r") for s in runs[seq].split("\n") if s.strip(" \t\r")
            ]
            _require(
                requested == record["version"]
                and (seq, index) not in sources
                and _integer(index) < len(original)
                and line == original[index],
                "line differs from model stream",
            )
            sources[seq, index] = (requested, line)
        elif kind == "start":
            seq, index, line = _identity(record)
            _require(
                step not in starts
                and requested == record["version"]
                and sources.pop((seq, index), None) == (requested, line),
                "missing or stale model line at start",
            )
            starts[step] = record
    return starts


def _check_pose(state, bias):
    q = _vector(state["qpos"], 16)
    for i, key in ((0, "left_arm_joint_state"), (8, _ARM)):
        _require(
            q[i : i + 6] == tuple(state["joints"][key]), "inconsistent arm readings"
        )
    _require(
        abs(1000 * (q[14] + q[15]) - state["opening_mm"]) < 1e-6,
        "inconsistent aperture",
    )
    return _feedback(dict(state, width=state["opening_mm"] / 1000), bias)


def _actuators(prior, state):
    """Reconstruct native 250 Hz PD position targets independently.

    X5 uses eight interpolation steps and two endpoint steps. Its commanded
    finger slide is limited relative to feedback on every solver tick. The
    next control window starts from the last committed slide, even if a
    contact prevented the fingers from reaching it.
    """
    packet = state["substep_joints"]
    _require(isinstance(packet, list) and len(packet) == 10, "missing solver sample")
    initial, action = prior["joints"], state["action"]
    feedback = prior["qpos"]
    for index, sample in enumerate(packet):
        target = _vector(sample["target"], 16)
        fraction = min(1.0, (index + 1) / 9.0)
        for offset, side in ((0, "left"), (8, "right")):
            arm, jaw = f"{side}_arm_joint_state", f"{side}_ee_joint_state"
            for j in range(6):
                command = (1 - fraction) * initial[arm][j] + fraction * action[arm][j]
                _require(
                    abs(command - target[offset + j]) <= 4e-7,
                    "solver arm target differs from joint packet",
                )
            position = (1 - fraction) * initial[jaw][0] + fraction * action[jaw][0]
            slide = 0.054 * position - 0.010
            measured = feedback[offset + 6]
            capped = max(measured - 0.0108, min(measured + 0.0108, slide))
            _require(
                all(
                    abs(capped - value) <= 1e-8
                    for value in target[offset + 6 : offset + 8]
                ),
                "solver gripper target differs from joint packet",
            )
            if index == 9:
                _require(
                    abs(capped - (state["joints"][jaw][0] * 0.054 - 0.010)) <= 1e-8,
                    "wrong committed gripper value",
                )
        feedback = _vector(sample["qpos"], 16)
    _require(feedback == tuple(state["qpos"]), "solver telemetry discontinuity")


def _frame(x, y):
    return (
        x,
        y,
        (
            x[1] * y[2] - x[2] * y[1],
            x[2] * y[0] - x[0] * y[2],
            x[0] * y[1] - x[1] * y[0],
        ),
    )


def _arc(first, second):
    trace = sum(a * b for u, v in zip(first, second) for a, b in zip(u, v))
    return math.acos(min(1, max(-1, (trace - 1) / 2)))


def _quaternion(frame):
    """Recover a unit quaternion using the largest column of 4 q qᵀ."""
    (a, d, g), (b, e, h), (c, f, i) = frame
    matrix = (
        (1 + a + e + i, h - f, c - g, d - b),
        (h - f, 1 + a - e - i, b + d, c + g),
        (c - g, b + d, 1 - a + e - i, f + h),
        (d - b, c + g, f + h, 1 - a - e + i),
    )
    row = matrix[max(range(4), key=lambda j: matrix[j][j])]
    norm = math.hypot(*row)
    return tuple(v / norm for v in row)


def _rotation_error(first, last, current, u):
    """Compare against quaternion spherical interpolation, including half turns."""
    q, target, actual = map(_quaternion, (first, last, current))
    dot = sum(a * b for a, b in zip(q, target))
    signs = (-1, 1) if abs(dot) < 1e-9 else (math.copysign(1, dot),)
    theta = math.acos(min(1, abs(dot)))
    if theta < 1e-7:
        left, right = 1 - u, u
    else:
        left = math.sin((1 - u) * theta) / math.sin(theta)
        right = math.sin(u * theta) / math.sin(theta)
    return min(
        math.dist(
            actual, (s * (left * a + sign * right * b) for a, b in zip(q, target))
        )
        for sign in signs
        for s in (-1, 1)
    )


class _PoseReference:
    """Check XYZ and SO(3) progress by forward kinematics, without calling IK."""

    def __init__(self, line, joints, drive, bias):
        from ..pose6 import PoseMove

        move = PoseMove.parse(line, ((-200, 700), (-400, 60), (0, 350)))
        self.goal = (move.x / 1000, move.y / 1000, move.z / 1000)
        self.initial, x, y = _forward(joints, bias)
        self.first = self.previous = _frame(x, y)
        r, p, a = map(math.radians, (move.roll, move.pitch, move.yaw))
        cr, cp, ca = map(math.cos, (r, p, a))
        sr, sp, sa = map(math.sin, (r, p, a))
        self.last = _frame(
            (-ca * sp * cr - sa * sr, -sa * sp * cr + ca * sr, -cp * cr),
            (ca * cp, sa * cp, -sp),
        )
        self.length = _arc(self.first, self.last)
        self.q, self.bias = joints, bias
        self.drive = drive
        self.opening = (10 + 44 * move.grip / 100) / 54
        self.ticks, self.age, self.progress = move.ticks, 0, 0

    def check(self, q, drive):
        self.age += 1
        _require(self.age <= self.ticks, "MOVE6 lasted too long")
        t = self.age / self.ticks
        u = t * t * (3 - 2 * t)
        xyz = [a + u * (b - a) for a, b in zip(self.initial, self.goal)]
        _require(
            all(abs(a - b) <= 0.5 for a, b in zip(self.q, q)),
            "discontinuous MOVE6 joint branch",
        )
        p, x, y = _forward(q, self.bias)
        frame = _frame(x, y)
        _require(math.dist(p, xyz) < 1e-9, "MOVE6 TCP differs from requested path")
        # Check both ends and each consecutive arc. This also rules out
        # switching between opposite arcs in a 180-degree rotation.
        _require(
            _rotation_error(self.first, self.last, frame, u) < 1e-7
            and abs(_arc(self.previous, frame) - self.length * (u - self.progress))
            < 2e-7,
            "MOVE6 attitude differs from requested path",
        )
        _require(
            abs(drive - (self.drive + u * (self.opening - self.drive))) < 1e-12,
            "MOVE6 jaw drive differs from requested path",
        )
        self.previous, self.q, self.progress = frame, q, u
        return self.age == self.ticks


def controls(steps, events, *, pose6d=False):
    """Return actuator provenance counts, raising on missing or modified control."""
    starts = _starts(events)
    row = steps[0]
    prior = row["state"]
    reset = prior["joints"]
    _joints(reset, command=False)
    identity = (None, None, None)
    owner = requested = count = holds = 0
    _require(
        _identity(row) == identity
        and row["owner"] == row["requested"] == 0
        and row["done"] is True
        and row["hold"] is False
        and prior["action"] is None
        and max(map(abs, reset[_ARM])) < 1e-4,
        "unexpected initial controls",
    )
    bias = math.remainder(
        math.radians(prior["yaw"]) - math.pi - reset[_ARM][0], math.tau
    )
    _require(abs(bias) < 0.001, "unexpected X5 base orientation")
    if pose6d:
        # The controller uses the measured pointing axis at reset, whereas
        # old traces used its perpendicular projection for verification.
        w, x, y, z = _vector(prior["arms"]["right"], 7)[3:]
        n = w * w + x * x + y * y + z * z
        _require(abs(n - 1) < 0.021, "bad folded pose quaternion")
        heading = math.atan2(2 * (x * y + w * z), n - 2 * (y * y + z * z))
        bias = heading - reset[_ARM][0] - math.pi / 2
        _require(abs(bias) < 0.001, "unexpected X5 base heading")
    down = _check_pose(prior, bias)
    detailed = "substep_joints" in prior
    if detailed:
        _require(prior["substep_joints"] == [], "unexpected solver sample before start")
    target = reset
    finished = True
    iterator = None
    for tick, row in enumerate(steps[1:]):
        state, start = row["state"], starts.pop(tick, None)
        _require(_integer(row["requested"]) >= requested, "reversed instruction clock")
        requested = row["requested"]
        if start is not None:
            _require(
                start["version"] == requested
                and (finished or owner < requested)
                and start["interrupted"] is (not finished)
                and start["previous"] == owner
                and start["logged"] <= row["begin"],
                "invalid takeover",
            )
            owner, identity = requested, _identity(start)
            if pose6d:
                iterator = _PoseReference(
                    identity[2], prior["joints"][_ARM], target[_JAW][0], bias
                )
            else:
                iterator = _references(
                    identity[2],
                    prior["eef"],
                    prior["joints"][_ARM],
                    target[_JAW][0],
                    down,
                    bias,
                )
            count += 1
            finished = False
        _require(
            _identity(row) == identity and _integer(row["owner"]) == owner,
            "control identity",
        )
        action = state["action"]
        _joints(action, command=True)
        if row["hold"] is True:
            _require(
                finished and action == target, "changed hold pressure or joint targets"
            )
            holds += 1
        else:
            _require(row["hold"] is False and not finished, "missing model instruction")
            _require(
                all(action[k] == reset[k] for k in reset if k.startswith("left_")),
                "parked arm command changed",
            )
            if pose6d:
                finished = iterator.check(action[_ARM], action[_JAW][0])
            else:
                q, drive, finished = next(iterator)
                _require(
                    math.dist(action[_ARM], q) < 1e-9
                    and abs(action[_JAW][0] - drive) < 1e-12,
                    "joint references differ from model MOVE",
                )
            target = action
        _require(row["done"] is (finished or state["terminal"]), "wrong MOVE duration")
        down = _check_pose(state, bias)
        _require(("substep_joints" in state) == detailed, "mixed solver trace rates")
        if detailed:
            _actuators(prior, state)
        prior = state
    _require(not starts, "start without physics")
    return {
        "model_moves": count,
        "holds": holds,
        "joint_packets": len(steps) - 1,
        "completed": finished,
        **({"solver_packets": 10 * (len(steps) - 1)} if detailed else {}),
    }
