"""Physical evidence only. No dependence on command strings or chosen actions."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist

from ...physics import CARTONS

MIN_FINAL_HEIGHT_M = 0.20


@dataclass
class Evidence:
    origin: list
    grasps: int = 0
    peak: float = 0.0
    raised: int = 0
    stable: int = 0
    max_distance: float = 0.0
    touched: bool = False
    entered: bool = False

    def observe(self, position, contact, width):
        self.max_distance = max(self.max_distance, dist(self.origin, position))
        self.touched |= contact["any_gripper"]
        self.entered |= contact["in_basket"]
        if contact["grasp"]:  # both finger pads simultaneously
            self.grasps += 1
            self.peak = max(self.peak, position[2])
            if position[2] - self.origin[2] >= 0.08:
                self.raised += 1
        placed = (
            self.raised >= 5
            and contact["in_basket"]
            and contact["on_basket"]
            and not contact["any_gripper"]
            and width >= 0.07
        )
        self.stable = self.stable + 1 if placed else 0


def score(target, key, evidence, row):
    body = key[target]
    other = next(name for name in CARTONS if name != body)
    held, distractor = evidence[body], evidence[other]
    contact = row["contacts"][body]
    on_table = row["contacts"][other]["on_table"]
    failed = (
        distractor.touched
        or distractor.entered
        or distractor.max_distance > 0.015
        or not on_table
    )
    released = bool(held.grasps and not contact["any_gripper"] and row["width"] >= 0.07)
    clear = row["eef"][2] >= MIN_FINAL_HEIGHT_M
    passed = held.stable >= 10 and clear and not failed
    return {
        "target": target,
        "body": body,
        "passed": passed,
        "success": passed,
        "grasp_steps": held.grasps,
        "grasp_height_m": held.peak,
        "grasp_lift_m": max(0.0, held.peak - held.origin[2]),
        "lifted_steps": held.raised,
        "released": released,
        "gripper_clear": clear,
        "in_basket": contact["in_basket"],
        "supported": contact["on_basket"],
        "stable_placement_steps": held.stable,
        "distractor_failed": failed,
        "distractor": {
            "body": other,
            "touched": distractor.touched,
            "grasp_steps": distractor.grasps,
            "ever_in_basket": distractor.entered,
            "max_displacement_m": distractor.max_distance,
            "on_table": on_table,
        },
        "native_milk_success": row["libero_success"],
    }
