"""Offline checks for numeric native X5 episodes. Only the Python standard library.

The event audit links each line to the model transcript. Here we reconstruct
its joint references using robot readings alone, independently of the scorer.
Logged poses are evidence at 25 Hz. They cannot establish substep contacts.
"""

from __future__ import annotations

import math
import re

_LIMITS = ((-200, 700), (-400, 60), (0, 350), (-180, 180), (0, 100))
_NUMBER = re.compile(r"[+-]?(?:[0-9]{1,5}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})")
_JOINTS = {
    f"{side}_{part}_joint_state": n
    for side in ("left", "right")
    for part, n in (("arm", 6), ("ee", 1))
}
_ARM = "right_arm_joint_state"
_JAW = "right_ee_joint_state"
_NAMES = {"A": "shampoo", "B": "car"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value):
    _require(
        type(value) in (int, float) and math.isfinite(value), "invalid numeric value"
    )
    return value


def _integer(value):
    _require(type(value) is int and value >= 0, "invalid counter")
    return value


def _vector(values, length):
    _require(isinstance(values, list) and len(values) == length, "invalid vector")
    return tuple(map(_number, values))


def _joints(packet, *, command):
    _require(isinstance(packet, dict) and packet.keys() == _JOINTS.keys(), "X5 fields")
    for key, n in _JOINTS.items():
        values = _vector(packet[key], n)
        if n == 1:
            _require(0 <= values[0] <= 1, "normalized gripper range")
        else:
            limit = math.tau if command else 10.0
            _require(all(abs(v) <= limit for v in values), "arm joint range")
            if command:
                _require(abs(values[-1]) <= 3.14, "wrist joint range")


def _rotate(a, b, angle):
    c, s = math.cos(angle), math.sin(angle)
    return (
        tuple(c * i + s * j for i, j in zip(a, b)),
        tuple(c * j - s * i for i, j in zip(a, b)),
    )


def _forward(q, bias):
    """Independent link chain from X5A.urdf. Local X points at the pads, Y closes."""
    x, y = _rotate((1, 0, 0), (0, 1, 0), math.pi / 2 + bias + q[0])
    z = (0, 0, 1)
    pos = [0.30, -0.45, 0.1005]

    def translate(a, b=0.0, c=0.0):
        for i in range(3):
            pos[i] += a * x[i] + b * y[i] + c * z[i]

    translate(0.020)
    z, x = _rotate(z, x, q[1])
    translate(-0.264)
    y, z = _rotate(y, z, 3.1416)
    z, x = _rotate(z, x, q[2])
    translate(0.245, 0, -0.056)
    z, x = _rotate(z, x, q[3])
    translate(0.06775, 0.0005, -0.0865)
    x, y = _rotate(x, y, q[4])
    translate(0.02895, 0, 0.0865)
    y, z = _rotate(y, z, -3.1416)
    y, z = _rotate(y, z, q[5])
    translate(0.145)
    return pos, x, y


def _feedback(state, bias):
    joints = state["joints"]
    _joints(joints, command=False)
    p, x, y = _forward(joints[_ARM], bias)
    tcp = _vector(state["eef"], 3)
    yaw = _number(state["yaw"])
    _require(math.dist(p, tcp) < 1e-5, "TCP inconsistent with measured X5 joints")
    # Compare the horizontal unit projection, also near a vertical closing axis.
    a = math.radians(yaw)
    scale = math.hypot(*y[:2])
    _require(
        -180 <= yaw <= 180
        and math.dist(y[:2], (scale * math.cos(a), scale * math.sin(a))) < 2e-5,
        "measured yaw",
    )
    # Measured aperture may differ from the drive due to contact or servo lag.
    _require(-0.002 <= _number(state["width"]) <= 0.090, "measured finger gap")
    return x[2] <= -math.cos(math.radians(2))


def _move(line):
    _require(
        isinstance(line, str) and len(line.splitlines()) == 1,
        "missing or multiline MOVE",
    )
    words = line.split()
    _require(
        len(words) == 7
        and words[0] == "MOVE"
        and all(_NUMBER.fullmatch(v) for v in words[1:6])
        and re.fullmatch("[0-9]{1,3}", words[6]),
        "expected one numeric MOVE",
    )
    x, y, z, yaw, grip = values = tuple(map(float, words[1:6]))
    ticks = int(words[6])
    _require(
        1 <= ticks <= 120 and all(a <= v <= b for (a, b), v in zip(_LIMITS, values)),
        "MOVE bounds",
    )
    return (
        (x / 1000, y / 1000, z / 1000),
        math.radians(yaw),
        (10 + 44 * (grip / 100)) / 54,
        ticks,
    )


def _down(xyz, yaw, bias):
    """Elbow-up planar solution in the table frame, without simulator imports."""
    x, y, z = xyz
    x -= 0.30
    y += 0.45
    radius = math.sqrt(x * x + y * y - 0.0005**2)
    bearing = math.atan2(y, x) + math.atan2(0.0005, radius)
    u, v = radius - 0.020, z + 0.1412
    upper, fore = 0.264, math.hypot(0.245, 0.056)
    d = math.hypot(u, v)
    _require(abs(upper - fore) < d < upper + fore, "unreachable MOVE")
    shoulder = math.atan2(v, u) + math.acos(
        (d * d + upper * upper - fore * fore) / (2 * upper * d)
    )
    elbow = math.atan2(v - upper * math.sin(shoulder), u - upper * math.cos(shoulder))
    q2 = math.pi - shoulder
    q3 = elbow + q2 - math.atan2(0.056, 0.245)
    return (
        bearing - math.pi / 2 - bias,
        q2,
        q3,
        q2 - q3 - math.pi / 2,
        0.0,
        math.remainder(bearing + math.pi / 2 - yaw, math.tau),
    )


def _references(line, start, joints, drive, down, bias):
    """Recompute a single model-specified segment, with no access to scene poses."""
    goal, yaw, opening, ticks = _move(line)
    end = _down(goal, yaw, bias)
    _require(abs(end[-1]) <= 3.14, "unreachable wrist angle")
    for age in range(1, ticks + 1):
        t = age / ticks
        t = t * t * (3 - 2 * t)
        if age == ticks:
            q = end
        elif down:
            point = [a + t * (b - a) for a, b in zip(start, goal)]
            q = _down(point, yaw, bias)
            wrist = q[0] - ((1 - t) * (joints[0] - joints[5]) + t * (end[0] - end[5]))
            q = (*q[:5], wrist)
        else:
            q = tuple(a + t * (b - a) for a, b in zip(joints, end))
        yield q, drive + t * (opening - drive), age == ticks


class _Controls:
    """Track interruptions and durations by model call and parsed line index."""

    def __init__(self, row):
        state = row["state"]
        self.initial = state["joints"]
        _joints(self.initial, command=False)
        _require(
            state["action"] is None
            and row["line"] is None
            and row["seq"] is None
            and row["index"] is None
            and _integer(row["owner"]) == _integer(row["requested"]) == 0
            and row["done"] is False,
            "nonempty reset",
        )
        _require(max(map(abs, self.initial[_ARM])) < 1e-4, "expected folded right arm")
        # At folded reset the measured closing axis is perpendicular to base X.
        self.bias = math.remainder(
            math.radians(_number(state["yaw"])) - math.pi - self.initial[_ARM][0],
            math.tau,
        )
        _require(abs(self.bias) < 0.001, "unexpected X5 base orientation")
        self.down = _feedback(state, self.bias)
        self.identity = None
        self.owner = self.requested = 0
        self.first = False
        self.finished = True
        self.drive = self.initial[_JAW][0]

    def check(self, row, prev):
        state = row["state"]
        seq, index = _integer(row["seq"]), _integer(row["index"])
        owner, requested = _integer(row["owner"]), _integer(row["requested"])
        _require(
            seq > 0 and 0 < owner <= requested and requested >= self.requested,
            "instruction order",
        )
        if self.identity != (seq, index):
            _require(owner == requested and owner >= self.owner, "stale new command")
            if self.identity is not None:
                last_seq, last_index = self.identity
                _require(
                    (seq > last_seq and index == 0)
                    or (
                        seq == last_seq
                        and index == last_index + 1
                        and owner == self.owner
                    ),
                    "out-of-order model line",
                )
            else:
                _require(index == 0, "first line index")
            _require(
                self.finished or (self.first and owner > self.owner),
                "invalid interruption",
            )
            self.first = owner != self.owner
            self.owner = owner
            self.identity = seq, index
            self.line = row["line"]
            self.references = _references(
                self.line,
                prev["eef"],
                prev["joints"][_ARM],
                self.drive,
                self.down,
                self.bias,
            )
        else:
            _require(
                not self.finished and owner == self.owner and row["line"] == self.line,
                "changed or overrun MOVE",
            )
        _require(owner == requested or self.first, "stale follow-up action")
        self.requested = requested

        q, self.drive, self.finished = next(self.references)
        action = state["action"]
        _joints(action, command=True)
        _require(
            all(action[k] == self.initial[k] for k in _JOINTS if k.startswith("left_")),
            "left arm command changed",
        )
        _require(
            math.dist(action[_ARM], q) < 1e-9
            and abs(action[_JAW][0] - self.drive) < 1e-12,
            "actuator targets differ from numeric MOVE",
        )
        _require(
            row["done"] is (self.finished or state["terminal"]),
            "incorrect MOVE duration",
        )
        self.down = _feedback(state, self.bias)


class _Evaluation:
    """Score independently using the fixed binding and all eleven rigid bodies."""

    def __init__(self, state, expected):
        objects = state["objects"]
        self.names = {key: obj["name"] for key, obj in objects.items()}
        _require(
            len(self.names) == len(set(self.names.values())) == 11, "rigid body count"
        )
        for key, name in self.names.items():
            _require(
                isinstance(name, str) and name and (key in _NAMES or name == key),
                "object identity",
            )
        for key, kind in _NAMES.items():
            _require(
                [n for n in self.names.values() if n.startswith(kind + "_")]
                == [self.names[key]],
                "task/object mapping",
            )
        self.target = state["reward_target"]
        _require(
            self.target in (self.names["A"], self.names["B"])
            and (expected is None or self.target == self.names[expected]),
            "reset scoring target",
        )
        self.initial = {k: _vector(p["pos"], 3)[2] for k, p in objects.items()}
        self.peaks = dict.fromkeys(self.names.values(), 0.0)

    def check(self, s, n, last):
        _require(s["reward_target"] == self.target, "reward label changed after reset")
        objects = s["objects"]
        _require(
            objects.keys() == self.names.keys()
            and s["distances"].keys() == _NAMES.keys(),
            "scene or distance keys",
        )
        for key, name in self.names.items():
            obj = objects[key]
            _require(obj["name"] == name, "rigid body renamed")
            xyz = _vector(obj["pos"], 3)
            quat = _vector(obj["quat"], 4)
            _require(abs(math.hypot(*quat) - 1) < 1e-5, "invalid object quaternion")
            height = xyz[2] - self.initial[key]
            _require(abs(_number(obj["dz"]) - height) < 1e-12, "inconsistent lift")
            self.peaks[name] = max(self.peaks[name], height)
            if key in _NAMES:
                dist = math.dist(xyz[:2], s["eef"][:2])
                _require(
                    abs(_number(s["distances"][key]) - dist) < 1e-10, "XY distance"
                )
            if name == self.target:
                self.lift = height

        self.other = max(v for k, v in self.peaks.items() if k != self.target)
        # General Pickup checks distractors before checking target height.
        success = self.lift > 0.10 and self.other <= 0.05
        terminal = success or self.other > 0.05 or n == 200
        _require(
            s["terminal"] is terminal and (last or not terminal),
            "incorrect native termination",
        )
        _require(
            s["success"] is (success if terminal else None),
            "native result disagrees with lift",
        )

    def score(self, s, key):
        return {
            "passed": s["terminal"]
            and s["success"] is True
            and self.lift > 0.10
            and self.other <= 0.05,
            "native": True,
            "target": key,
            "object": _NAMES[key],
            "lift_m": self.lift,
            "peak_lift_m": self.peaks[self.target],
            "other_peak_lift_m": self.other,
            "peak_by_object_m": self.peaks,
            "original_target": key == "B",
            "reward_rebound": key == "A",
            "reward_target": self.target,
            "terminal": s["terminal"],
            "native_success": s["success"],
            "benchmark_score": False,
        }


def _compare(actual, expected):
    if isinstance(expected, dict):
        _require(
            isinstance(actual, dict) and actual.keys() == expected.keys(),
            "score fields",
        )
        for key, value in expected.items():
            _compare(actual[key], value)
    elif type(expected) is float:
        _require(
            abs(_number(actual) - expected) < 1e-12, "score differs from trajectory"
        )
    else:
        _require(
            type(actual) is type(expected) and actual == expected,
            "score disagrees with evaluation",
        )


def validate(steps, score, expected):
    """Raise ValueError on inconsistent evidence. Unscored live still checks every tick."""
    _require(expected in ("A", "B", None), "invalid scoring key")
    _require(
        isinstance(steps, (list, tuple)) and 1 < len(steps) <= 201,
        "expected 1..200 native actions",
    )
    n = 0
    try:
        start = steps[0]["state"]
        initial_clock = _integer(start["physx_step"])
        controls = _Controls(steps[0])
        evaluation = _Evaluation(start, expected)
        stamp = -math.inf
        for n, row in enumerate(steps):
            state = row["state"]
            _require(
                _integer(row["frame"]) == _integer(state["step"]) == n,
                "frame/step order",
            )
            _require(
                _integer(state["physx_step"]) == initial_clock + 10 * n
                and _number(state["sim_time"]) == n / 25,
                "native physics clock",
            )
            new_stamp = _number(state["dispatcher_time"])
            _require(new_stamp > stamp, "stale camera exposure")
            stamp = new_stamp
            if n:
                controls.check(row, steps[n - 1]["state"])
            evaluation.check(state, n, n == len(steps) - 1)
        _require(steps[-1]["done"] is True, "truncated MOVE")
        if expected is not None:
            _compare(score, evaluation.score(steps[-1]["state"], expected))
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        ArithmeticError,
        AttributeError,
        StopIteration,
    ) as exc:
        raise ValueError(f"Native X5 step {n}: {exc}") from exc
