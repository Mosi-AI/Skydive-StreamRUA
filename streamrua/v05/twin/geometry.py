"""Offline assessment of one continuous airborne exchange at 250 Hz."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .feedback import HZ, SUBSTEPS
from .layout import BAR_DENSITY, BAR_HALF, BASE, TRAY_HALF, TRAYS

EPS = 1e-6  # N s
MIN_OVERLAP = 20  # 80 ms
MIN_CLEARANCE = 0.020
TRANSFER_CLEARANCE = 0.040
SETTLE = HZ // 2
MIN_WEIGHT_RATIO = 0.20
GRAVITY = 9.81
MASS = float(8 * np.prod(BAR_HALF) * BAR_DENSITY)
WEIGHT_IMPULSE = MASS * GRAVITY / HZ
# Use the lower of the two material coefficients (Panda 0.30, bar 0.50).
# This checks whether the measured pressure could supply the missing force.
FRICTION_BUDGET = 0.30


def interval(mask):
    """First start and last end, inclusive. Interior failures stay visible."""
    indices = np.flatnonzero(mask)
    return (int(indices[0]), int(indices[-1])) if indices.size else None


def longest(mask):
    edges = np.diff(np.r_[0, mask, 0])
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    if not starts.size:
        return None
    i = np.argmax(ends - starts)
    return int(starts[i]), int(ends[i] - 1)


def duration(span):
    return span[1] + 1 - span[0] if span else 0


def contact_columns(controls, samples):
    """Read the native absolute impulse sums, checking the signed records."""
    data = np.zeros((len(samples), 6))
    for i, row in enumerate(controls[1:]):
        state = row["state"]
        first = np.asarray(state["impulses_250hz_Ns"]["bar"])
        second = np.asarray(state["right_impulses_250hz_Ns"]["bar"])
        if first.shape != (SUBSTEPS, 4) or second.shape != (SUBSTEPS, 2):
            raise ValueError("Incomplete finger contact record")
        part = slice(1 + i * SUBSTEPS, 1 + (i + 1) * SUBSTEPS)
        data[part] = np.column_stack([first[:, :2], second, first[:, 2:]])
        if not np.array_equal(samples["impact"][part, 1], state["inter_arm_250hz_Ns"]):
            raise ValueError("Inconsistent arm contact record")
    if not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("Invalid contact magnitude")
    net = np.linalg.norm(samples["impulse"][1:, :4], axis=-1)
    if np.any(net > data[1:, :4] * (1 + 1e-5) + 1e-9):
        raise ValueError("Net finger impulse exceeds contact magnitude sum")
    return data


def momentum_balance(samples, contacts, window, arm):
    """Estimate total upward support while exactly one hand is in contact.

    SAPIEN 3.0.0b1 forwards PxContactPair::extractContacts, which reports
    normal * scalar impulse. Side-pinching fingers support a horizontal bar
    mainly by friction. The bar is a uniform, free box with no hidden drives.
    Its stored origin is its centre of mass. A difference of two successive
    displacement rates gives an estimate of momentum change, including the
    effect of unreported tangential forces. No individual friction values
    or instantaneous post-solver velocities are recoverable from this file.
    """
    if duration(window) < MIN_OVERLAP or window[0] < 2:
        return {"passed": False, "reason": "Insufficient momentum samples"}
    first, last = window
    section = slice(first, last + 1)
    pair = slice(2 * arm, 2 * arm + 2)
    recorded = samples[section]
    impulse = recorded["impulse"][:, pair]
    magnitudes = contacts[section, pair]
    # Independent gates: no side load from the other arm, table or container,
    # and both pads show nonzero, opposing pressure throughout this interval.
    if not (
        np.all(magnitudes > EPS)
        and np.all(np.linalg.norm(impulse, axis=2) > EPS)
        and np.all((impulse[:, 0] * impulse[:, 1]).sum(axis=1) < 0)
        and np.all(np.delete(contacts[section], pair, axis=1) <= EPS)
        and np.all(recorded["impact"][:, 0] <= EPS)
        and np.all(
            np.linalg.norm(np.delete(recorded["impulse"], pair, axis=1), axis=2) <= EPS
        )
    ):
        return {"passed": False, "reason": "No exclusive opposing pad pair"}

    # Sample i ends at the recorded pose. Include the two preceding poses
    # when computing the first estimate. Simulated dt is always 1/250 s.
    positions = samples["bar"][first - 2 : last + 1, :3]
    world = positions.astype(float)
    required = MASS * HZ * np.diff(world, n=2, axis=0)
    required[:, 2] += WEIGHT_IMPULSE
    ratio = required[:, 2] / WEIGHT_IMPULSE
    normal = impulse.sum(axis=1)
    residual = required - normal

    # Allow one float32 ULP per stored coordinate. Four ULP cover the
    # second difference (+1,-2,+1). Summing k consecutive differences
    # telescopes to four boundary positions, so the mean bound scales as 1/k.
    ulp = np.abs(np.spacing(positions)).max(axis=0).astype(float)
    error = 4 * MASS * HZ * ulp
    ratio_error = float(error[2] / WEIGHT_IMPULSE)
    full = float(ratio.mean())
    width = MIN_OVERLAP
    rolling = np.convolve(ratio, np.ones(width) / width, mode="valid")
    low = float(rolling.min())

    # The velocity register was not recorded. Vary the endpoint secants
    # wholly inside the exclusive interval to test boundary sensitivity.
    # Their midpoints are (last - first - h) samples apart.
    inside = world[2:, 2]
    estimates = {}
    lower = [full - ratio_error / len(ratio), low - ratio_error / width]
    for h in (1, 2, 4, 8, 16, 25):
        if 2 * h >= last - first:
            continue
        span = h * (last - first - h)
        delta = (inside[-1] - inside[-1 - h]) - (inside[h] - inside[0])
        value = float(1 + delta * HZ**2 / (GRAVITY * span))
        estimates[str(h)] = value
        lower.append(value - ratio_error / span)

    # A necessary aggregate friction bound. The residual also contains
    # finite-difference and integration error, so it cannot identify the
    # friction on either pad. Reject physically implausible support.
    mu = (np.linalg.norm(residual, axis=1) + np.linalg.norm(error)) / magnitudes.sum(
        axis=1
    )
    feasible = bool(np.all(mu <= FRICTION_BUDGET))
    return {
        "passed": bool(min(lower) > MIN_WEIGHT_RATIO and feasible),
        "samples": len(ratio),
        "total_support_over_weight_estimate": full,
        "mean_quantization_bound": ratio_error / len(ratio),
        "min_single_step_estimate": float(ratio.min()),
        "min_20_step_mean": low,
        "inner_endpoint_estimates_by_span": estimates,
        "min_checked_ratio_less_quantization": min(lower),
        "required_impulse_Ns": required.sum(axis=0).tolist(),
        "normal_impulse_Ns": normal.sum(axis=0).tolist(),
        "unresolved_impulse_Ns": residual.sum(axis=0).tolist(),
        "max_residual_over_pressure_including_quantization": float(mu.max()),
        "friction_budget": FRICTION_BUDGET,
        "friction_bound_satisfied": feasible,
    }


class Flight:
    def __init__(self, samples, impulses):
        self.samples = samples
        self.contacts = impulses
        pose = samples["bar"].astype(float)
        self.xyz = pose[:, :3] - [0, 0, 0.74]
        self.rotation = Rotation.from_quat(np.roll(pose[:, 3:], -1, axis=-1))
        # Exact axis-aligned extents of the rotated collision box.
        self.extent = np.abs(self.rotation.as_matrix()) @ BAR_HALF
        self.clearance = self.xyz[:, 2] - self.extent[:, 2]
        self.window = interval(self.clearance >= MIN_CLEARANCE)
        pads = impulses[:, :4].reshape(-1, 2, 2) > EPS
        self.bilateral = pads.all(axis=2)
        self.solo = self.bilateral & ~pads.any(axis=2)[:, ::-1]
        self.shared = longest(
            self.bilateral.all(axis=1)
            & (self.clearance >= TRANSFER_CLEARANCE)
            & (samples["impact"][:, 0] <= EPS)
        )
        self.donor = self.receiver = None
        if self.window:
            first, last = self.window
            if self.solo[first].any():
                self.donor = int(self.solo[first].argmax())
            if self.solo[last].any():
                self.receiver = int(self.solo[last].argmax())

    def _normal_projection(self, window, arm):
        if window is None or arm is None:
            return None
        # Preserve the original normal-only projection for comparison.
        expected = 8 * np.prod(BAR_HALF) * BAR_DENSITY * 9.81 / HZ
        data = self.samples["impulse"][
            window[0] : window[1] + 1, 2 * arm : 2 * arm + 2, 2
        ]
        return float(data.sum(axis=1).mean() / expected)

    def support(self):
        diagnostics = {
            "airborne_samples_inclusive": self.window,
            "four_pad_samples_inclusive": self.shared,
            "four_pad_ms": 1000 * duration(self.shared) / HZ,
            "peak_bottom_clearance_mm": float(self.clearance.max() * 1000),
            "donor": "LR"[self.donor] if self.donor is not None else None,
            "receiver": "LR"[self.receiver] if self.receiver is not None else None,
        }
        if not self.window:
            return False, diagnostics
        first, last = self.window
        flight = slice(first, last + 1)
        gaps = ~self.bilateral[flight].any(axis=1)
        external = self.samples["impact"][flight, 0] > EPS
        low = self.clearance[flight] < MIN_CLEARANCE
        diagnostics.update(
            no_two_pad_support=int(gaps.sum()),
            longest_gap_ms=1000 * duration(longest(gaps)) / HZ,
            nonfinger_support_samples=int(external.sum()),
            lost_height_samples=int(low.sum()),
        )
        if (
            self.shared is None
            or self.donor is None
            or self.receiver is None
            or self.donor == self.receiver
        ):
            return False, diagnostics
        start, end = self.shared
        before = longest(
            self.solo[:, self.donor]
            & (np.arange(len(self.samples)) >= first)
            & (np.arange(len(self.samples)) < start)
        )
        after = longest(
            self.solo[:, self.receiver]
            & (np.arange(len(self.samples)) > end)
            & (np.arange(len(self.samples)) <= last)
        )
        dload = self._normal_projection(before, self.donor)
        rload = self._normal_projection(after, self.receiver)
        donor = momentum_balance(self.samples, self.contacts, before, self.donor)
        receiver = momentum_balance(self.samples, self.contacts, after, self.receiver)
        diagnostics.update(
            donor_only_samples_inclusive=before,
            receiver_only_samples_inclusive=after,
            donor_vertical_impulse_over_weight=dload,
            receiver_vertical_impulse_over_weight=rload,
            historical_fields="The two vertical_impulse_over_weight fields contain only signed normal projections.",
            donor_balance=donor,
            receiver_balance=receiver,
            min_four_pad_clearance_mm=float(
                1000 * self.clearance[start : end + 1].min()
            ),
            min_four_pad_impulse_Ns=float(self.contacts[start : end + 1, :4].min()),
        )
        contact_checks = (
            not gaps.any()
            and not external.any()
            and not low.any()
            and duration(self.shared) >= MIN_OVERLAP
            and duration(before) >= MIN_OVERLAP
            and duration(after) >= MIN_OVERLAP
        )
        diagnostics["original_normal_only_pass"] = bool(
            contact_checks and dload > MIN_WEIGHT_RATIO and rload > MIN_WEIGHT_RATIO
        )
        return bool(
            contact_checks and donor["passed"] and receiver["passed"]
        ), diagnostics

    def landing(self):
        # Blue is viewer-left. Orange is viewer-right. These names and the
        # score never enter observation, prompt or trigger generation.
        pose = self.xyz[-SETTLE:]
        center = TRAYS["right"][0]
        margins = TRAY_HALF - np.abs(pose[:, :2] - center) - self.extent[-SETTLE:, :2]
        height = np.abs(self.clearance[-SETTLE:] - BASE)
        drift = np.linalg.norm(pose - pose[-1], axis=1)
        error = (self.rotation[-1].inv() * self.rotation[-SETTLE:]).magnitude()
        orange = interval(self.contacts[:, 5] > EPS)
        blue = interval(self.contacts[:, 4] > EPS)
        final_touch = bool((self.contacts[-SETTLE:, :4] > EPS).any())
        diagnostics = {
            "blue_contact_samples_inclusive": blue,
            "orange_contact_samples_inclusive": orange,
            "final_pads_touching": final_touch,
            "settle_samples": len(pose),
            "settle_min_corner_margin_mm": float(margins.min() * 1000),
            "settle_max_floor_error_mm": float(height.max() * 1000),
            "settle_max_displacement_mm": float(drift.max() * 1000),
            "settle_max_rotation_deg": float(np.rad2deg(error.max())),
        }
        if self.receiver is None or not self.shared or not self.window:
            return False, diagnostics
        jaw = self.samples["q"][:, self.receiver, 7:].sum(axis=1)
        gain = jaw[-SETTLE:].min() - jaw[self.shared[1]]
        diagnostics["receiver_opening_increase_mm"] = float(gain * 1000)
        passed = (
            len(pose) == SETTLE
            and not final_touch
            and gain > 0.003
            and blue is None
            and orange is not None
            and orange[0] > self.window[1]
            and margins.min() >= 0
            and height.max() <= 0.003
            and drift.max() <= 0.0015
            and error.max() <= np.deg2rad(1)
        )
        return bool(passed), diagnostics
