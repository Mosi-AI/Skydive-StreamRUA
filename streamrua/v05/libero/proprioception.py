"""Panda body telemetry and contact braking shared by the LIBERO environments."""

from __future__ import annotations

from collections import deque

import numpy as np

from ..runtime.physical import BodyContact, BodyContactGuard
from .motion import Move

# At 20 Hz a normal speed of 4 mm/s corresponds to 0.2 mm per control period.
BODY_LIMIT_MM_S = 4.0
PROTOCOL = (
    "Sites are own parts in external geometric contact at control ticks, independent of grip. "
    "Finger excludes pad. J is the largest absolute torque command / limit including gravity. "
    "History lists end tick, sites during travel, peak J and final TCP minus requested XYZ "
    "in mm. A revoked goal has no residual. Under external pressure a palm or arm "
    f"link advancing into contact above {BODY_LIMIT_MM_S:g} mm/s for two consecutive "
    "control ticks on aligned normals stops the segment."
)


def _parts(model):
    # Only the controlled Panda's collision surfaces have labels. An endpoint
    # outside this map is anonymous, even when another manipulator is present.
    labels = {f"robot0_link{i}": f"link{i}" for i in range(8)}
    labels["gripper0_right_hand"] = "palm"
    for i in (1, 2):
        labels[f"gripper0_right_finger{i}"] = f"finger{i}"
        labels[f"gripper0_right_finger{i}_pad"] = f"pad{i}"
    return {model.geom(f"{name}_collision").id: part for name, part in labels.items()}


def _sites(parts):
    return ",".join(sorted(parts)) or "-"


def _body_contacts(sim, parts):
    """Read only own rigid motion and tactile samples. Never identify the other body."""
    import mujoco as mj

    model, data = sim.model, sim.data
    force, twist = np.empty(6), np.empty(6)
    for i, contact in enumerate(data.contact):
        a, b = contact.geom
        if (a in parts) == (b in parts):
            continue
        own, sign = (a, 1) if a in parts else (b, -1)
        site = parts[own]
        if site != "palm" and not site.startswith("link"):
            continue
        normal = sign * contact.frame[:3]
        mj.mj_contactForce(model, data, i, force)
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, own, twist, 0)
        point = twist[3:] + np.cross(twist[:3], contact.pos - data.geom_xpos[own])
        yield BodyContact(
            site,
            tuple(map(float, normal)),
            1000 * float(point @ normal),
            float(force[0]),
        )


def _command(peak):
    ratio, joint = peak
    return f"J{joint}:{int(100 * ratio)}%"


class InstrumentedPanda:
    """Keep physical protection independent of intent, custody and camera timing."""

    def __init__(self, env):
        self._env = env
        self._parts = _parts(env.sim.model)
        self._guard = BodyContactGuard(speed_mm_s=BODY_LIMIT_MM_S)
        self.instructions = f"{env.instructions}\n{PROTOCOL}"
        self.info = dict(env.info, sensor_protocol=self.instructions)
        self._ends = deque(maxlen=3)
        self._goal = None
        self._peak = None
        self._seen = set()

    def __getattr__(self, name):
        return getattr(self._env, name)

    def _sample(self):
        data, arm = self._env.sim.data, self._env.motion.robot
        sites = set()
        for a, b in data.contact.geom:
            left, right = self._parts.get(a), self._parts.get(b)
            if (left is None) != (right is None):
                sites.add(left or right)
        ratios = np.abs(data.ctrl[arm.motors]) / arm.torque_max
        axis = int(np.argmax(ratios))
        return sites, (float(ratios[axis]), axis + 1)

    def start(self, move: Move):
        self._env.start(move)  # A rejection must leave the in-flight sample intact.
        self._finish(revoked=True)
        self._goal = (move.x, move.y, move.z)

    def tick(self):
        done = self._env.tick()
        sites, command = self._sample()
        self._seen.update(sites)
        if self._peak is None or command[0] > self._peak[0]:
            self._peak = command
        contacts = _body_contacts(self._env.sim, self._parts) if sites else ()
        hit = self._guard.update(self._env.step, contacts)
        if hit and not (done and self._env.failed()):
            self._env.motion.interrupt(
                f"{hit.site} advancing under pressure for two ticks, "
                f"{hit.speed_mm_s:.2f} mm/s at {hit.force_n:.3f} N, segment stopped"
            )
            done = True
        if done:
            self._finish(stopped=self._env.failed())
        return done

    def interrupt(self):
        self._env.interrupt()
        self._finish(revoked=True)

    def _finish(self, *, revoked=False, stopped=False):
        if self._peak is not None:
            # A change of authority can interrupt a perfectly normal transit.
            # Preserve its physical history without reporting a false miss.
            tick = str(self._env.step)
            if revoked:
                tick += "revoked"
                xyz = "-"
            else:
                if stopped:
                    tick += "stop"
                delta = 1000 * self._env.sim.tcp()[:3, 3] - self._goal
                xyz = ",".join(f"{round(float(v), 1) or 0:g}" for v in delta)
            self._ends.append(
                f"{tick}/{_sites(self._seen)}/{_command(self._peak)}/{xyz}"
            )
        self._peak = self._goal = None
        self._seen.clear()

    def contact_readings(self):
        sites, command = self._sample()
        text = f"External sites={_sites(sites)} torqueCmd={_command(command)}."
        if hasattr(self._env, "contact_readings"):
            text += " " + self._env.contact_readings()
        return text

    def proprioception(self):
        sites, command = self._sample()
        text = self._env.proprioception()
        text += f" External sites={_sites(sites)} torqueCmd={_command(command)}."
        if self._ends:
            text += " History tick/sites/peak/dXYZmm " + " ".join(self._ends)
        return text
