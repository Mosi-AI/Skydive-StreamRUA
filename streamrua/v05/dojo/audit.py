"""Independent raw text, forward kinematics and native drive checks.

This pass never calls a planner or solves IK. Interrupted joint blends still
expose their endpoint in the first nonzero interpolation coefficient.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

from ...actions.isaac_audit import (
    _ARM,
    _JAW,
    _forward,
    _integer,
    _joints,
    _number,
    _require,
    _vector,
)
from ...shared.dojo.audit import _actuators, _check_pose, _PoseReference


def _identity(record):
    return record["seq"], record["index"], record["line"]


class JointReference:
    def __init__(self, line, q, drive, bias):
        # Use the independent RPY reference, never its Cartesian interpolator.
        self.ref = _PoseReference(line.replace("MOVEJ6", "MOVE6", 1), q, drive, bias)
        self.previous = q
        self.goal = None

    def check(self, q, drive):
        ref = self.ref
        ref.age += 1
        _require(ref.age <= ref.ticks, "extra MOVEJ6 tick")
        t = ref.age / ref.ticks
        u = t * t * (3 - 2 * t)
        if self.goal is None:
            self.goal = [a + (b - a) / u for a, b in zip(ref.q, q, strict=True)]
            xyz, x, y = _forward(self.goal, ref.bias)
            _require(
                math.dist(xyz, ref.goal) < 1e-8
                and math.dist(x, ref.last[0]) < 1e-8
                and math.dist(y, ref.last[1]) < 1e-8
                and max(map(abs, self.goal)) <= math.tau + 1e-8
                and abs(self.goal[-1]) <= 3.14 + 1e-8,
                "altered MOVEJ6 tool target",
            )
        expected = [a + u * (b - a) for a, b in zip(ref.q, self.goal, strict=True)]
        _require(
            math.dist(q, expected) < 1e-8
            and abs(drive - (ref.drive + u * (ref.opening - ref.drive))) < 1e-12
            and all(abs(a - b) <= 0.5 for a, b in zip(self.previous, q, strict=True)),
            "wrong MOVEJ6 blend",
        )
        self.previous = q
        return ref.age == ref.ticks


def _calibration(state):
    w, x, y, z = _vector(state["arms"]["right"], 7)[3:]
    norm = w * w + x * x + y * y + z * z
    yaw = math.atan2(2 * (x * y + w * z), norm - 2 * (y * y + z * z))
    arm = state["joints"][_ARM]
    bias = yaw - arm[0] - math.pi / 2
    _require(abs(bias) < 0.001 and max(map(abs, arm)) < 1e-4, "unexpected reset")
    return bias


def timeline(rows):
    """Every 25 Hz boundary, every 250 Hz solver clock, and every scene body."""
    initial = rows[0]["state"]
    bodies = initial["objects"].keys()
    _require(len(bodies) == 11, "expected exactly eleven bodies")
    previous = 0
    for step, row in enumerate(rows):
        state = row["state"]
        _require(
            _integer(row["step"]) == _integer(state["step"]) == step
            and state["physx_step"] == initial["physx_step"] + 10 * step
            and state["time_s"] == step / 25
            and state["terminal"] is False
            and previous <= _integer(row["begin"]) <= _integer(row["end"])
            and state["objects"].keys() == bodies,
            "reset, termination or discontinuity",
        )
        previous = row["end"]
        if step:
            clock = state["profile_ns"]
            samples = clock["encoder_samples"]
            _require(
                len(samples) == 10
                and all(
                    _integer(a) < _integer(b) for a, b in itertools.pairwise(samples)
                )
                and row["begin"] <= clock["physics_begin"] <= samples[0]
                and samples[-1] <= clock["physics_end"] <= row["end"],
                "invalid physical sample clock",
            )
        for body in state["objects"].values():
            _require(
                abs(math.hypot(*_vector(body["pose"], 7)[3:]) - 1) < 0.001
                and all(
                    _integer(body[name]) < (1024 if step else 1)
                    for name in ("bilateral", "supported")
                ),
                "malformed body or contact mask",
            )


def _commands(root: Path, events):
    seen, starts, cuts = set(), {}, {}
    for event in events:
        step = _integer(event["step"])
        if event["event"] == "interrupt":
            _require(step not in cuts, "duplicate interruption")
            cuts[step] = event
        elif event["event"] == "start":
            seq, index, line = _identity(event)
            _require(
                step not in starts and (seq, index) not in seen and _integer(seq) > 0,
                "duplicate model command",
            )
            text = (root / "queries" / f"{seq:04d}" / "raw.txt").read_text(
                encoding="utf8"
            )
            raw = [s.strip() for s in text.splitlines() if s.strip()]
            _require(raw[_integer(index)] == line, "different raw model line")
            starts[step] = event
            seen.add((seq, index))
    return starts, cuts


def controls(root, rows, events, final_ns):
    starts, cuts = _commands(root, events)
    prior = rows[0]["state"]
    target = reset = prior["joints"]
    _joints(reset, command=False)
    _require(
        prior["action"] is None and not prior["substep_joints"], "pre-actuated reset"
    )
    bias = _calibration(prior)
    _check_pose(prior, bias)
    identity = (None, None, None)
    n_starts, n_cuts = len(starts), len(cuts)
    owner = holds = joint_moves = 0
    finished = True
    for i, row in enumerate(rows[1:]):
        state = row["state"]
        start, cut = starts.pop(i, None), cuts.pop(i, None)
        if cut:
            _require(
                not finished and _identity(cut) == identity and cut["prior"] == owner,
                "wrong interrupted command",
            )
            finished = True
        if start:
            owner = _integer(start["version"])
            _require(
                finished
                and owner == row["version"]
                and 1 <= owner <= len(final_ns)
                and final_ns[owner - 1] <= start["ns"] <= row["begin"],
                "uncommitted or early command",
            )
            identity = _identity(start)
            joint = start["line"].split()[0] == "MOVEJ6"
            joint_moves += int(joint)
            ref = (JointReference if joint else _PoseReference)(
                start["line"], prior["joints"][_ARM], target[_JAW][0], bias
            )
            finished = False
        _require(
            _identity(row) == identity and _integer(row["owner"]) == owner,
            "changed command owner",
        )
        action = state["action"]
        _joints(action, command=True)
        if row["hold"] is True:
            _require(finished and action == target, "altered hold setpoints")
            holds += 1
        else:
            _require(
                row["hold"] is False
                and not finished
                and owner == row["version"]
                and all(action[k] == reset[k] for k in reset if k.startswith("left_")),
                "missing, stale or unrequested action",
            )
            finished = ref.check(action[_ARM], action[_JAW][0])
            target = action
        _require(row["done"] is finished, "incorrect segment length")
        _check_pose(state, bias)
        _actuators(prior, state)
        prior = state
    _require(finished and not starts and not cuts, "incomplete control trace")
    return {
        "model_moves": n_starts,
        "joint_blends": joint_moves,
        "cuts": n_cuts,
        "holds": holds,
        "packets": len(rows) - 1,
        "solver_packets": 10 * (len(rows) - 1),
    }


def physical_timing(rows, drives, audio):
    """Use actual sampled clocks, never points interpolated from a frame rate."""
    bias = _calibration(rows[0]["state"])
    results = []
    for v, (begin, turn) in enumerate(zip(drives, audio, strict=True), 1):
        row = rows[begin]
        stop = drives[v] if v < len(drives) else len(rows)
        first = row["state"]["profile_ns"]["encoder_samples"][0]
        change = None
        reversal = None
        reference = rows[begin - 1]["state"]["eef"][1]
        for r in rows[begin:stop]:
            state = r["state"]
            if change is None and state["action"] != rows[begin - 1]["state"]["action"]:
                change = state["profile_ns"]["encoder_samples"][0]
            if v == 2:
                for stamp, item in zip(
                    state["profile_ns"]["encoder_samples"],
                    state["substep_joints"],
                    strict=True,
                ):
                    p = _forward(item["qpos"][8:14], bias)[0]
                    if p[1] - reference >= 0.002:
                        reversal = stamp
                        break
            if change is not None and (v != 2 or reversal is not None):
                break
        onset, final = _number(turn["onset_ns"]), _number(turn["final_ns"])
        results.append(
            {
                "version": v,
                "drive_step": begin,
                "onset_to_first_solver_sample_ms": (first - onset) / 1e6,
                "final_to_first_solver_sample_ms": (first - final) / 1e6,
                "final_to_changed_packet_sample_ms": None
                if change is None
                else (change - final) / 1e6,
                **(
                    {
                        "undo_final_to_positive_y_2mm_ms": None
                        if reversal is None
                        else (reversal - final) / 1e6
                    }
                    if v == 2
                    else {}
                ),
            }
        )
    return results
