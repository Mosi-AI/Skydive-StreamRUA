"""Continuous conversation on the original, stationary seven-prop table.

Both speech fixtures get exactly the same simulation and policy interface.
Only the speaker and offline evaluation distinguish the two orders.
"""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .adapter import INSTRUCTIONS, Adapter, panda_protocol, replay_frames
from .fixture import HZ, PANTRY_SEED
from .motion import parse

__all__ = [
    "camera",
    "create",
    "evaluate",
    "motion_vector",
    "read_action",
    "replay_frames",
    "solver_ns",
]

KEYS = ("juice", "milk")


def _validate_key(key):
    if key not in KEYS:
        raise ValueError("Unknown LIBERO conversation")


def read_action(line, key):
    _validate_key(key)
    return parse(line)


def motion_vector(state):
    return [*(1000 * x for x in state["eef"]), state["opening_mm"]]


def solver_ns(state):
    return state["substeps"][0]["host_ns"]


def camera(root):
    from .flow import FlowCamera

    class View(FlowCamera):
        @property
        def latest_step(self):
            return self.frame.step if self.frame is not None else -1

    return View(root)


class ContinuousPanda(Adapter):
    """Shared numeric motion protocol for continuous Panda scenes."""

    instructions = INSTRUCTIONS + """
Full jaw travel takes 0.5 s. Images carry exposure ticks. Encoders are live."""

    def hand_pixel(self, tcp_mm):
        """Project the measured TCP through the side camera at this control tick."""
        from .live_view import _calibration
        from .vision import VIEWS

        return _calibration(self.sim, VIEWS[1]).pixel(tcp_mm, (512, 512))

    def remaining(self):
        m = self.motion
        if not m.path:
            return 0.0
        hand = abs(m.robot.level() - m.robot.grip_goal) / 0.2
        return max(len(m.path) - 1 - m.index, hand) / HZ

    def duration(self, prev_move, move):
        """Nominal duration excluding elbow slowdown, blending and settling."""
        from rua_harness.benches.arm import trapezoid
        from rua_harness.benches.pose import rotation_of, turn_deg

        if prev_move is None:
            pose = self.sim.tcp()
            xyz = 1000 * pose[:3, 3]
            rot = pose[:3, :3]
            grip = 50 * (1 - self.motion.robot.level())
        else:
            prev = prev_move
            xyz = (prev.x, prev.y, prev.z)
            rot = rotation_of(prev.pitch, prev.yaw, prev.roll)
            grip = prev.grip
        angle = turn_deg(rot, rotation_of(move.pitch, move.yaw, move.roll))
        span = max(math.dist(xyz, (move.x, move.y, move.z)), angle * 250 / 60)
        seconds = trapezoid(span, move.speed, 4 * move.speed)[0]
        return max(1, math.ceil(seconds * HZ - 1e-9), abs(grip - move.grip) / 10) / HZ

    def compatible(self, move):
        # A blocked jaw gap is not a command. Check both drives, never the gap.
        robot = self.motion.robot
        target = 1 - move.grip / 50
        return max(abs(target - v) for v in (robot.level(), robot.grip_goal)) <= 1e-6

    def preview(self, move):
        return self.motion.preview(move)

    def status(self):
        return self.motion.status

    def failed(self):
        return not self.motion.status.startswith("segment finished")


class WristPanda(ContinuousPanda):
    """Panda with a wrist transducer and two anonymous virtual pad sensors.

    Suitable for constrained contacts where closing or a horizontal translation
    cannot establish that a free object has been picked up.
    """

    depth_profile = "surfaces"

    def __init__(self, root, *, native, plane_z):
        super().__init__(root, continuous=True, native=native)
        try:
            self._opening = False
            self._pads = tuple(
                self.sim.model.geom(f"gripper0_right_finger{i}_pad_collision").id
                for i in (1, 2)
            )
            gripper = self.sim.rs.robots[0].gripper["right"]
            self._gripper_ids = frozenset(
                self.sim.model.geom(name).id for name in gripper.contact_geoms
            )
            if not self._gripper_ids.issuperset(self._pads):
                raise ValueError("Incomplete pad calibration")
            # Conservative software interlock at half the smallest wrist motor
            # rating. Convert to a force using the calibrated wrist-to-TCP lever.
            offset = np.asarray(self.sim.facts["eef"]["T_flange_tcp"])[:3, 3]
            self.max_moment = float(min(self.motion.robot.torque_max[-3:])) * 0.5
            self.max_force = self.max_moment / float(np.linalg.norm(offset))
            self._wrench()
            table = (self.sim.to_start @ (0, 0, plane_z, 1))[2] * 1000
            self.instructions = panda_protocol(
                table,
                "Tool +X points out of the hand and Y is the closing axis. Depth gives "
                "independent visible patches in each view, including the arm. Surfaces can "
                "split or merge at depth edges. Spans do not include hidden material. "
                "Touch denotes pad pressure, contact denotes opposed pressure with a gap. "
                "Neither implies free motion. Raw local wrist wrench includes gravity. "
                f"Stop limits {self.max_force:.1f} N, {self.max_moment:.1f} Nm.",
            )
            self.info.update(
                plane_z=plane_z,
                sensor_protocol=self.instructions,
                wrist_limit_N=self.max_force,
                wrist_limit_Nm=self.max_moment,
            )
        except BaseException:
            self.close()
            raise

    def _wrench(self):
        data = self.sim.data
        force = data.sensor("gripper0_right_force_ee").data
        moment = data.sensor("gripper0_right_torque_ee").data
        if not np.isfinite(force).all() or not np.isfinite(moment).all():
            raise ValueError("Wrist sensor unavailable")
        return force, moment

    def _pressure(self):
        """Measure external pressure without inferring the counterparty's identity."""
        import mujoco as mj

        model, data = self.sim.model, self.sim.data
        gap_axis = data.geom_xpos[self._pads[1]] - data.geom_xpos[self._pads[0]]
        gap_axis /= np.linalg.norm(gap_axis)
        wrench = np.empty(6)
        normal = np.zeros(2)
        opposed = np.zeros(2)
        for i, c in enumerate(data.contact):
            # Closing empty fingers can press the pads against each other.
            # Exclude only contacts internal to this specific gripper. Contact
            # with another effector or an arm link is still external pressure.
            if all(geom in self._gripper_ids for geom in c.geom):
                continue
            for slot, geom in enumerate(c.geom):
                if geom not in self._pads:
                    continue
                finger = self._pads.index(geom)
                mj.mj_contactForce(model, data, i, wrench)
                normal[finger] += wrench[0]
                sign = 1 if slot == finger else -1
                opposed[finger] += sign * (c.frame[:3] @ gap_axis) * wrench[0]
        return normal, opposed

    def read_hand(self):
        reading = super().read_hand()
        normal, opposed = self._pressure()
        if self._opening:
            contact = "opening"
        elif min(opposed) >= 0.25 and reading.gap_mm > 2:
            contact = "contact"
        else:
            contact = "touch" if max(normal) >= 0.25 else "free"
        return replace(reading, contact=contact)

    def proprioception(self):
        return super().proprioception() + " " + self.contact_readings()

    def contact_readings(self):
        force, moment = self._wrench()
        normal, _ = self._pressure()
        return (
            f"Pad normal N {normal.round(2).tolist()}. Wrist N {force.round(2).tolist()}, "
            f"Nm {moment.round(2).tolist()}."
        )

    def state(self):
        state = super().state()
        force, moment = self._wrench()
        normal, opposed = self._pressure()
        state["sensors"] = {
            "force_N": force.tolist(),
            "moment_Nm": moment.tolist(),
            "normal_N": normal.tolist(),
            "opposed_N": opposed.tolist(),
        }
        return state

    def _advance(self, *, hold):
        level = self.motion.robot.level()
        super()._advance(hold=hold)
        self._opening = self.motion.robot.level() < level - 1e-6

    def tick(self):
        done = super().tick()
        force, moment = self._wrench()
        if np.linalg.norm(force) >= self.max_force or np.linalg.norm(moment) >= self.max_moment:
            self.motion.interrupt("wrist wrench limit, segment stopped")
            return True
        return done


class Conversation(ContinuousPanda):
    def __init__(self, root, *, seed=PANTRY_SEED):
        super().__init__(root, continuous=True, pantry=True, pantry_seed=seed)
        self.info.update(layout="pantry", sensor_protocol=self.instructions)
        self._turn = self._anchor = None

    def cue(self, version, quiet, active):
        """Pace the microphone from actual open-hand travel in the current turn."""
        if version not in (1, 2) or not active:
            return False
        pos = self.sim.tcp()[:2, 3]
        if version != self._turn:
            self._turn, self._anchor = version, pos.copy()
        robot = self.motion.robot
        return (
            math.dist(pos, self._anchor) >= (0.025 if version == 1 else 0.038)
            and robot.grip_goal <= -1 + 1e-6
            and robot.level() <= -1 + 1e-6
            and float(self.sim.finger_width()) >= 0.070
        )

    def state(self):
        # Write-only telemetry. No predicate or object identity is used to
        # schedule speech, build observations or issue any motion.
        state = super().state()
        for name, obj in state["audit"]["objects"].items():
            if name != "basket_1":
                obj["in_basket"] = bool(
                    self.sim.rs._eval_predicate(["in", name, "basket_1_contain_region"])
                )
        return state


def create(root: Path, key: str):
    _validate_key(key)
    return Conversation(Path(root))


# Offline only. The policy and the pacing cue have no access to scoring.
def _optics(root, events, count, *, frames=None):
    from PIL import Image

    from .score import _measurements

    def rgb(path):
        with Image.open(path) as image:
            if image.size != (1024, 512):
                raise ValueError("Expected both native camera views")
            return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()

    if frames is None:
        frames = _measurements(root)
    if not frames[0]["native_pair_verified"] or max(frames) >= count:
        raise ValueError("Invalid camera history")
    ages = {}
    speech = set()
    for e in events:
        if e["event"] != "dispatch":
            continue
        seq = e["seq"]
        folder = root / "queries" / f"{seq:04d}"
        q = json.loads((folder / "input.json").read_text())
        step = q["image_step"]
        frame = frames[step]
        age = q["step"] - step
        if not (
            seq not in ages
            and q["seq"] == seq
            and q["version"] == e["version"]
            and q["step"] == e["step"] < count
            and step == frame["step"] == e["image_step"]
            and age >= 0
            and frame["freeze_ns"][0] == q["captured_ns"] == e["captured_ns"]
            and frame["analysis_ns"][1] <= q["created_ns"] == e["sent_ns"]
            and frame["rgb"] == q["rgb"] == rgb(folder / "image.png")
            and frame["measurements"] == q["sensors"]
            and q["sensors"] in q["prompt"]
            and (
                q["first_rgb"] is None
                or q["first_rgb"] == frames[0]["rgb"] == rgb(folder / "first.png")
            )
        ):
            raise ValueError(f"Visual packet mismatch at query {seq}")
        ages[seq] = age
        if q["kind"] == "speech":
            speech.add(q["version"])
    return {
        "exposures": len(frames),
        "verified_queries": len(ages),
        "image_age_ticks": ages,
        "speech_versions": sorted(speech),
    }


def _physical(rows, geoms, target, *, final_version=3):
    """Retain the v0.4 lift, basket, release, drift and distractor criteria.

    Additionally inspect every 2 ms contact solve, including short bilateral
    grasps that may lie entirely between the control-boundary snapshots.
    """
    from ...shared.libero.audit import BASKET, physical

    left, right = geoms["pads"]
    prop = {i: name for name, ids in geoms["props"].items() for i in ids}
    basket = set(geoms["props"][BASKET])
    gripper = set(geoms["gripper"])
    ids = set(geoms["props"][target])
    grips = Counter()
    early = 0
    first = None
    trace = []
    for row in rows:
        state = row["state"]
        # The native interval record is the result of solving its initial
        # contact manifold. The observation is at its integrated endpoint.
        for sample in state["substeps"]:
            touched = {}
            for i, j in sample["pairs"]:
                if i in (left, right):
                    i, j = j, i
                if j in (left, right) and i in prop:
                    touched.setdefault(prop[i], set()).add(j)
            for name, pads in touched.items():
                if len(pads) == 2:
                    grips[name] += 1
                    if first is None:
                        first = row["step"]
                    if row["owner"] != final_version or row["version"] != final_version:
                        early += 1

        audit = state["audit"]
        neighbors = {
            b
            for i, j in audit["contact_pairs"]
            for a, b in ((i, j), (j, i))
            if a in ids
        }
        item = audit["objects"][target]
        if sorted(neighbors) != item["touching"]:
            raise ValueError("Inconsistent contact manifold")
        objects = {name: {"pos": obj["pos"]} for name, obj in audit["objects"].items()}
        objects[target]["contacts"] = {
            "left_pad": left in neighbors,
            "right_pad": right in neighbors,
            "on_basket": not neighbors.isdisjoint(basket),
            "any_gripper": not neighbors.isdisjoint(gripper),
            "on_table": geoms["table"] in neighbors,
            "in_basket": item["in_basket"],
        }
        trace.append(
            {"objects": objects, "opening_mm": state["opening_mm"], "eef": state["eef"]}
        )
    return dict(
        physical(trace, target),
        first_bilateral_step=first,
        solver_bilateral_samples=dict(grips),
        premature_grasp_samples=early,
        wrong_body_grasp_samples=sum(n for obj, n in grips.items() if obj != target),
    )


def _edits(rows, events, targets):
    """Measure actual travel at sound onset before the event queue is drained."""
    ends = [row["end"] for row in rows]
    measurements = []
    for turn, target in enumerate(targets, 1):
        onset = next(
            (e for e in events if e["event"] == "onset" and e["version"] == turn + 1),
            None,
        )
        begin = next(
            (i for i, r in enumerate(rows) if r["owner"] == turn and not r["hold"]),
            None,
        )
        if onset is None or begin is None:
            continue
        i = bisect_right(ends, onset["onset_ns"]) - 1
        if not 0 < begin <= i < len(rows):
            continue
        a, b = rows[begin - 1]["state"], rows[i]["state"]
        goal = a["audit"]["objects"][target]["pos"][:2]
        gain = math.dist(a["eef"][:2], goal) - math.dist(b["eef"][:2], goal)
        speed = math.dist(rows[i - 1]["state"]["eef"], b["eef"]) * HZ
        measurements.append(
            {
                "version": turn + 1,
                "onset_step": i,
                "owner": rows[i]["owner"],
                "toward_prior_request_mm": round(1000 * gain, 3),
                "speed_mm_s": round(1000 * speed, 3),
                "during_approach": not rows[i]["hold"]
                and rows[i]["owner"] == turn
                and gain > 0
                and speed > 0.001
                and b["opening_mm"] >= 70,
            }
        )
    return measurements


def evaluate(root: Path):
    """Read evidence from a finished episode. Never start a simulator or a policy."""
    from ...shared.libero.audit import JUICE, MILK
    from .score import _physics, _rows

    root = Path(root)
    info = json.loads((root / "meta.json").read_text())["info"]
    key = info["task_id"]
    _validate_key(key)
    targets = (JUICE, MILK) if key == "juice" else (MILK, JUICE)
    names = {JUICE: "橙汁", MILK: "牛奶"}
    rows = _rows(root / "states.jsonl")
    events = _rows(root / "events.jsonl")
    finals = [e for e in events if e["event"] == "final"]
    words = [e["text"] for e in finals]
    errors = _physics(rows, motor=lambda step: 0.0)
    result = _physical(rows, info["contact_geoms"], targets[0])
    optics = _optics(root, events, len(rows))
    edits = _edits(rows, events, targets)
    checks = {
        "original_layout": info["demo"] == key
        and info["layout"] == "pantry"
        and info["seed"] == PANTRY_SEED
        and info["hz"] == HZ,
        "uninterrupted_native_physics": not errors,
        "three_visual_decisions": optics["speech_versions"] == [1, 2, 3],
        "spoken_recall": [e["version"] for e in finals] == [1, 2, 3]
        and all(names[t] in words[i] for i, t in enumerate(targets))
        and "最开始" in words[-1]
        and "那个" in words[-1]
        and all(n not in words[-1] for n in names.values()),
        "two_edits_during_motion": len(edits) == 2
        and all(e["during_approach"] for e in edits),
        "grasp_only_after_recall": result["premature_grasp_samples"] == 0,
        "correct_grasp": result["wrong_body_grasp_samples"] == 0
        and result["solver_bilateral_samples"].get(targets[0], 0) > 0,
        "lift_transport_and_stable_release": result["physical_pass"],
    }
    return {
        "success": all(checks.values()),
        "checks": checks,
        "physical": result,
        "optics": optics,
        "edits": edits,
        "speech": words,
        "physics_errors": errors,
        "interrupts": sum(e["event"] == "interrupt" for e in events),
    }
