"""Closed-loop, single-owner OSC_POSE control for the two cartons.

The motion planner has no case IDs or trigger thresholds. Distances are metres.
The actuator limit is an OSC error command, not an instantaneous displacement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .physics import BASKET, CARTONS, HZ, Waypoint, distance, servo

DT = 1 / HZ
RESPONSE = 0.25  # measured closed-loop position response at 20 Hz


def limited(x, bound):
    return x * min(1.0, bound / max(1.0e-12, np.linalg.norm(x)))


def kinematics(p, previous):
    if previous is None:
        return dict(velocity=[0.0] * 3, acceleration=[0.0] * 3, jerk=[0.0] * 3)
    v = (np.asarray(p) - previous["eef"]) * HZ
    a = (v - previous["velocity"]) * HZ
    j = (a - previous["acceleration"]) * HZ
    return dict(velocity=v.tolist(), acceleration=a.tolist(), jerk=j.tolist())


class Quintic:
    """Quintic Hermite boundary conditions in physical units."""

    def __init__(self, p, v, a, end, ve, ae, t):
        c = np.array([p, v, np.multiply(a, 0.5)])
        rest = np.linalg.solve(
            [
                [t**3, t**4, t**5],
                [3 * t * t, 4 * t**3, 5 * t**4],
                [6 * t, 12 * t * t, 20 * t**3],
            ],
            [
                end - (c[0] + t * c[1] + t * t * c[2]),
                ve - (c[1] + 2 * t * c[2]),
                ae - 2 * c[2],
            ],
        )
        self.c = np.vstack((c, rest))

    def at(self, t):
        return (
            np.array(
                [
                    [1, t, t * t, t**3, t**4, t**5],
                    [0, 1, 2 * t, 3 * t * t, 4 * t**3, 5 * t**4],
                    [0, 0, 2, 6 * t, 12 * t * t, 20 * t**3],
                ]
            )
            @ self.c
        )


class Join:
    """Plan a moving end condition and track it with measured-pose feedback."""

    def __init__(self, row, goal, limit):
        initial = np.array([row["eef"], row["velocity"], row["acceleration"]])
        p, v, a = initial
        self.i = 0
        for n in range(4, 13):
            T = n * DT
            travel = np.array(goal) - p
            ve = limited(travel / T, limit * RESPONSE * HZ)
            end = p + T * (v + ve) / 2 + T * T * a / 12
            path = Quintic(p, v, a, end, ve, np.zeros(3), T)
            check = np.array([path.at(i * T / 20) for i in range(21)])
            # Keep within the reachable region and leave clearance above both cartons.
            # If joining while lifting near the table, do not move laterally yet.
            vmax, amax = [np.linalg.norm(check[:, k], axis=1).max() for k in (1, 2)]
            if (
                vmax <= max(0.26, np.linalg.norm(v) + 0.005)
                and amax <= max(2.6, np.linalg.norm(a) + 0.05)
                and np.abs(check[:, :1, :2]).max() < 0.40
                and check[:, 0, 2].min() >= min(0.205, p[2] - 0.002)
                and check[:, 0, 2].max() <= 0.35
            ):
                break
        else:
            raise ValueError("No feasible continuous connection")
        self.path = path
        self.n = n
        self.meta = dict(
            start=initial.tolist(),
            end=[end.tolist(), ve.tolist(), [0.0, 0.0, 0.0]],
            coefficients=path.c.tolist(),
            cycles=n,
            peak_velocity=float(vmax),
            peak_acceleration=float(amax),
            start_errors=np.linalg.norm(path.at(0) - initial, axis=1).tolist(),
            end_errors=np.linalg.norm(
                path.at(T) - [end, ve, np.zeros(3)], axis=1
            ).tolist(),
        )

    def delta(self, ee, limit):
        before = self.path.at(self.i * DT)[0]
        self.i += 1
        desired = self.path.at(self.i * DT)[0]
        return limited(
            (desired - before) / RESPONSE + 1.35 * (before - ee), max(limit, 0.024)
        )


@dataclass(frozen=True)
class Intent:
    tool: str
    target: str | None = None
    destination: str | None = None

    def data(self):
        return asdict(self)


def held_object(row):
    for name, c in row["contacts"].items():
        if c["left_pad"] and c["right_pad"] and c["grasp"]:
            return name
    return None


def decode(selected, proposals, held):
    """Translate only the worker's constrained token, using that frame's table."""
    if selected in ("1", "2"):
        name = proposals[int(selected) - 1]["body"]
        return Intent(
            "return_then_pick" if held and name != held else "pick_place",
            name,
            "basket",
        )
    if selected == "3" and held:
        return Intent("return_held", held, "origin")
    if selected in ("4", "5", "6", "0"):
        return Intent({"4": "pause", "5": "resume", "6": "ask", "0": "ask"}[selected])
    raise ValueError("Unsupported tool or missing held object")


@dataclass(frozen=True)
class Segment(Waypoint):
    body: str | None = None
    destination: str | None = None


class Motion:
    def __init__(self, base, live=False, hard=False):
        self.base = {k: np.array(v["pos"]) for k, v in base["objects"].items()}
        self.live = live
        self.hard = hard
        self.plan = []
        self.join = None
        self.age = self.stable = 0
        self.hold = None
        self.grip = -1
        self.still = 0
        self.owner = 0
        self.intent = None
        self.start_xy = 0.0
        self.guard = None
        self.braking = False

    @property
    def phase(self):
        if self.hold:
            return self.hold[0]
        if self.plan:
            return self.plan[0].name
        return "complete" if self.owner else "ready"

    @property
    def target(self):
        return self.plan[0].body if self.plan else None

    @property
    def accepting(self):
        return self.phase not in ("complete", "release", "retreat", "grip")

    def pickup(self, row, name, first=False):
        x, y, z = row["objects"][name]["pos"]
        point = (x, y, z + 0.030)
        speed = (0.006 if self.live else 0.022) if first else 0.036
        return [
            Segment(
                "approach", (x, y, 0.237), -1, speed, 0.003, max_steps=340, body=name
            ),
            Segment("descend", point, -1, 0.022, dwell=4, body=name),
            Segment("grip", point, 1, 0.022, dwell=12, max_steps=12, body=name),
            Segment("lift", (x, y, 0.286), 1, 0.028, 0.006, 1, body=name),
        ] + self.transport(name, "basket")

    def transport(self, name, dest):
        x, y, z = self.base[name if dest == "origin" else BASKET]
        point = (x, y, z + 0.028 if dest == "origin" else 0.115)
        return [
            Segment("carry", (x, y, 0.286), 1, 0.042, 0.006, 2, 100, name, dest),
            Segment("lower", point, 1, 0.021, 0.005, 4, 90, name, dest),
            Segment("release", point, -1, 0.018, 0.005, 14, 14, name, dest),
            Segment("retreat", (x, y, 0.300), -1, 0.030, 0.003, 6, 90, name, dest),
        ]

    def enter(self, row):
        self.age = self.stable = 0
        if self.plan:
            self.start_xy = distance(row["eef"][:2], self.plan[0].xyz[:2])

    def pause(self, row, kind):
        p = np.asarray(row["eef"]) + limited(np.array(row["velocity"]) * DT, 0.008)
        self.hold = (kind, p)
        self.still = 0
        self.join = None

    def apply(self, intent, row, version):
        held = held_object(row)
        if intent.tool in ("pause", "ask"):
            self.pause(row, "paused" if intent.tool == "pause" else "clarifying")
            self.owner = version
            return None
        if intent.tool == "resume":
            if not self.hold or not self.plan:
                raise ValueError("Nothing to resume")
            self.hold = None
            self.owner = version
            return None
        body = intent.target
        if body not in CARTONS:
            raise ValueError("Unknown body")
        pos = np.array(row["objects"][body]["pos"])
        if not (
            np.isfinite(pos).all()
            and np.abs(pos[:2]).max() < 0.36
            and 0.04 < pos[2] < 0.34
        ):
            raise ValueError("Unreachable target")
        same = self.plan and self.intent == intent
        if same:
            self.hold = None
            self.owner = version
            return None
        if intent.tool in ("return_held", "return_then_pick"):
            if not held or (held == body) != (intent.tool == "return_held"):
                raise ValueError("Grip precondition changed")
            new = self.transport(held, "origin")
            if intent.tool == "return_then_pick":
                new += self.pickup(row, body)
        elif intent.tool == "pick_place":
            if held:
                if held != body:
                    raise ValueError("Must return held carton first")
                new = self.transport(body, "basket")
            else:
                if self.grip > 0:
                    raise ValueError("Unconfirmed hold")
                new = self.pickup(row, body, not self.plan)
        else:
            raise ValueError("Unsupported tool")
        # Close to a carton, clear it vertically before travelling to another.
        # This is only done AFTER accepting an actual movement tool.
        if row["eef"][2] < 0.205 and (held or self.target != body):
            xy = tuple(row["eef"][:2])
            new.insert(
                0,
                Segment(
                    "clear", (*xy, 0.261), self.grip, 0.023, body=held or self.target
                ),
            )
        join = None
        if self.plan and not self.hold and not self.hard and new[0].name != "clear":
            join = Join(row, new[0].xyz, new[0].limit)
        self.plan, self.join, self.hold = new, join, None
        self.owner, self.intent = version, intent
        self.enter(row)
        return join.meta if join else None

    def reversible_extension(self, segment):
        if segment.name == "approach" and len(self.plan) > 1:
            return distance(self.plan[1].xyz, segment.xyz) - 0.035
        if segment.name in ("carry", "lift"):
            return sum(
                distance(a.xyz, b.xyz)
                for a, b in zip(self.plan, self.plan[1:])
                if a.body == segment.body and a.name in ("lift", "carry")
            )
        return 0.0

    def reversible_budget(self, segment, row, remaining):
        return remaining + self.reversible_extension(segment)

    def control(self, world, row, pending, tail_s):
        self.guard = None
        if self.hold:
            return servo(
                world, limited((self.hold[1] - world.ee) * 1.35, 0.012), self.grip
            )
        s = self.plan[0]
        delta = np.array(s.xyz) - world.ee
        # Do not begin irreversible contact while a revision is outstanding.
        # A bounded stop is a recorded failure for an ordinary revision.
        speed = float(np.linalg.norm(row["velocity"]))
        brake = speed**2 / (2 * 1.5) + speed * DT
        remaining = float(np.linalg.norm(delta))
        budget = self.reversible_budget(s, row, remaining)
        limit = s.limit
        if pending and s.name in ("grip", "release") and self.age == 0:
            self.guard = "irreversible_" + s.name
        if pending and s.name in ("descend", "lower", "approach", "carry", "lift"):
            gap = budget - (0.035 if s.name == "descend" else 0.012)
            if gap <= brake + 0.002:
                self.guard = "braking_distance"
            else:
                # Constrain only the remaining reversible distance, never the whole run.
                limit = min(limit, (gap - brake) / (max(0.1, tail_s) * HZ * RESPONSE))
        if s.name == "release" and self.age == 0:
            c = row["contacts"][s.body]
            if not c["on_table" if s.destination == "origin" else "on_basket"]:
                self.guard = "unsupported_release"
        self.reserve = dict(
            remaining_m=remaining,
            reversible_m=budget,
            brake_m=brake,
            seconds=budget / max(0.001, speed),
            tail_s=tail_s,
            limit=limit,
        )
        if self.guard:
            self.pause(row, "boundary")
            return servo(world, self.hold[1] - world.ee, self.grip)
        if self.join:
            delta = self.join.delta(world.ee, limit)
            if self.join.i >= self.join.n:
                self.join = None
        else:
            delta = limited(delta * 1.35, limit)
        self.grip = s.grip
        return servo(world, delta, s.grip)

    def advance(self, row):
        if self.hold:
            self.still = (
                self.still + 1 if np.linalg.norm(row["velocity"]) < 0.005 else 0
            )
            return
        self.age += 1
        s = self.plan[0]
        close = distance(s.xyz, row["eef"]) < s.tolerance
        if s.name == "lower":
            c = row["contacts"][s.body]
            close = (
                close and c["on_table" if s.destination == "origin" else "on_basket"]
            )
        self.stable = self.stable + 1 if close else 0
        if s.name in ("grip", "release"):
            done = self.age >= s.dwell
        else:
            done = self.stable >= s.dwell
        if done:
            if s.name == "grip" and held_object(row) != s.body:
                raise RuntimeError("Expected two finger pads in contact")
            self.plan.pop(0)
            self.enter(row)
        elif self.age >= s.max_steps:
            raise TimeoutError(
                f"Cannot finish {s.name} at {row['eef']}, wanted {s.xyz}"
            )
