"""Cold observations and arrival checks, using only anonymous visible surfaces."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .fixture import HZ

# Limits apply to exposure time, never to a renderer completion timestamp.
MAX_AGE_NS = 900_000_000
MAX_AGE_STEPS = 18


def recent(frame, step, now):
    return (
        frame is not None
        and 0 <= step - frame.step <= MAX_AGE_STEPS
        and 0 <= now - frame.ns <= MAX_AGE_NS
    )


@dataclass(frozen=True)
class Surface:
    x: float
    y: float
    w: float
    h: float
    vx: float
    vy: float
    span: float
    origin: tuple[int, int] | None = None

    def error(self, patch, dt):
        if max(abs(self.w - patch["dx"]), abs(self.h - patch["dy"])) > 18:
            return math.inf
        return math.hypot(
            self.x + dt * self.vx - patch["x"], self.y + dt * self.vy - patch["y"]
        )


class Tracks:
    """Follow reciprocal optical correspondences for a short velocity baseline."""

    def __init__(self):
        self.frames = deque(maxlen=8)
        self.surfaces = ()

    def update(self, frame):
        if self.frames and frame.step <= self.frames[-1].step:
            raise ValueError("Nonmonotonic exposure")
        items = []
        for i, candidate in enumerate(frame.patches):
            # Preserve identity only across uninterrupted reciprocal depth matches.
            # Reject sudden jumps even if a similar patch later reappears.
            origin = (frame.step, i)
            prior = candidate.get("previous_index")
            if self.frames and prior is not None:
                delta = (frame.step - self.frames[-1].step) / HZ
                prev = self.surfaces[prior]
                if delta <= 0.9 and prev.error(candidate, delta) <= 18:
                    origin = prev.origin
            step = frame.step
            old = candidate
            for earlier in reversed(self.frames):
                index = old.get("previous_index")
                if index is None or frame.step - earlier.step > 1.5 * HZ:
                    break
                old = earlier.patches[index]
                step = earlier.step
            span = (frame.step - step) / HZ
            vx = (candidate["x"] - old["x"]) / span if span else 0
            vy = (candidate["y"] - old["y"]) / span if span else 0
            items.append(
                Surface(
                    candidate["x"],
                    candidate["y"],
                    candidate["dx"],
                    candidate["dy"],
                    vx,
                    vy,
                    span,
                    origin,
                )
            )
        self.frames.append(frame)
        self.surfaces = tuple(items)

    def summary(self):
        rows = [
            f"XY {p.x:.1f} {p.y:.1f}: vXY {p.vx:+.1f} {p.vy:+.1f} mm/s ({p.span:.2f}s window)"
            for p in self.surfaces
            if p.span >= 0.4 and math.hypot(p.vx, p.vy) >= 1
        ]
        return (
            "\n".join(rows)
            if rows
            else "No resolved motion over a long enough visual window."
        )


def compare(anchor, surfaces, latest, end_xy, observed=()):
    """Return an accept/revoke decision. No command is synthesized or retargeted.

    Recent change near the proposed path matters even in a largely static scene.
    Compare candidate projections against fresh surfaces, pairing them one-to-one.
    """
    dt = (latest.step - anchor.step) / HZ
    if dt <= 0:
        return {
            "ok": False,
            "reason": "no newer observation",
            "anchor_step": anchor.step,
            "latest_step": latest.step,
        }
    if not surfaces or not latest.patches:
        return {
            "ok": False,
            "reason": "empty depth foreground",
            "anchor_step": anchor.step,
            "latest_step": latest.step,
        }
    candidates = sorted(
        (item.error(view, dt), i, j)
        for i, item in enumerate(surfaces)
        for j, view in enumerate(latest.patches)
    )
    paired, taken = {}, set()
    for residual, i, j in candidates:
        if i in paired or j in taken or residual > 18:
            continue
        if observed and (
            len(observed) != len(latest.patches)
            or surfaces[i].origin != observed[j].origin
        ):
            continue
        paired[i] = round(residual, 3)
        taken.add(j)
    # Extrapolation over a whole remote inference can fail during deceleration.
    # Accept a divergence only with uninterrupted optical support AND the
    # original model endpoint close to that same observed surface. No snapping.
    confirmed = []
    for j, p in enumerate(observed):
        if j in taken or len(observed) != len(latest.patches) or p.origin is None:
            continue
        patch = latest.patches[j]
        if (patch["x"], patch["y"]) != (p.x, p.y):
            continue
        offset = math.dist(end_xy, (p.x, p.y))
        for i, original in enumerate(surfaces):
            if (
                i not in paired
                and original.origin == p.origin
                and original.origin[0] <= anchor.step
                and offset <= 18
                and max(abs(original.w - p.w), abs(original.h - p.h)) <= 18
            ):
                paired[i] = round(original.error(patch, dt), 3)
                taken.add(j)
                confirmed.append([i, j, round(offset, 3)])
                break
    local = {
        i
        for i, p in enumerate(surfaces)
        if math.dist((p.x + dt * p.vx, p.y + dt * p.vy), end_xy) <= 90
        or math.dist((p.x, p.y), end_xy) <= 90
    }
    nearby = {
        j
        for j, p in enumerate(latest.patches)
        if math.dist((p["x"], p["y"]), end_xy) <= 90
    }
    consistent = len(paired) * 2 >= max(len(surfaces), len(latest.patches))
    consistent = consistent and local.issubset(paired) and nearby.issubset(taken)
    return {
        "ok": consistent,
        "reason": "consistent"
        if consistent
        else "visible surfaces changed since forecast",
        "anchor_step": anchor.step,
        "latest_step": latest.step,
        "nearby_before": sorted(local),
        "nearby_now": sorted(nearby),
        "matched_mm": sorted(paired.items()),
        "optical_endpoint_mm": confirmed,
    }
