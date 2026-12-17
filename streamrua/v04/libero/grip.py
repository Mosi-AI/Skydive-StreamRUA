"""Additional force and relative slip measurements on verified offline replays."""

from __future__ import annotations

import itertools
import math

from .audit import JUICE, MILK

MIN_NORMAL_N = 1e-4


class Inspection:
    def __init__(self, witness, reverse, initial):
        self.target = MILK if reverse else JUICE
        self.sim = witness.sim
        self.item = witness.items[self.target]
        self.colliders = {
            name: witness.groups[name]
            for name in ("left_pad", "right_pad", "on_basket")
        }
        self.start_height = initial["objects"][self.target]["pos"][2]
        self.samples = []

    def sample(self, row):
        import mujoco
        import numpy as np

        force = np.zeros(6)
        total = dict.fromkeys(self.colliders, 0.0)
        for index, contact in enumerate(self.sim.data.contact):
            a, b = contact.geom
            if contact.efc_address < 0 or not (a in self.item or b in self.item):
                continue
            other = b if a in self.item else a
            mujoco.mj_contactForce(self.sim.model, self.sim.data, index, force)
            for name, group in self.colliders.items():
                if other in group:
                    total[name] += max(0.0, float(force[0]))
        point = row["objects"][self.target]["pos"]
        relative = np.asarray(row["orientation"]).T @ (np.asarray(point) - row["eef"])
        bilateral = min(total["left_pad"], total["right_pad"])
        self.samples.append(
            {
                "step": row["step"],
                "relative": relative.tolist(),
                "lifted": point[2] - self.start_height > 0.08,
                "pad_min_n": bilateral,
                "basket_n": total["on_basket"],
            }
        )


def force_summary(samples):
    def loaded(row):
        return row["lifted"] and row["pad_min_n"] > MIN_NORMAL_N

    segments = (
        list(group) for good, group in itertools.groupby(samples, loaded) if good
    )
    held = max(segments, key=len, default=[])
    return {
        "sampling_hz": 20,
        "normal_threshold_n": MIN_NORMAL_N,
        "above_80mm_samples": sum(s["lifted"] for s in samples),
        "bilateral_positive_samples": sum(loaded(s) for s in samples),
        "longest_positive_segment": len(held),
        "first_step": held[0]["step"] if held else None,
        "last_step": held[-1]["step"] if held else None,
        "weakest_pad_n": round(min(s["pad_min_n"] for s in held), 6) if held else None,
        "maximum_relative_slip_mm": round(
            1000 * max(math.dist(held[0]["relative"], s["relative"]) for s in held), 4
        )
        if held
        else None,
        "terminal_basket_min_n": round(min(s["basket_n"] for s in samples[-10:]), 6)
        if len(samples) >= 10
        else None,
    }
