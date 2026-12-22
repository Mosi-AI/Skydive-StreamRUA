"""Optional velocity feed-forward interpolation at a command interruption.

Position drives and jaw commands pass through unchanged. Only the first
25 velocity references of a moving, re-selected arm can change. Neither
the dialogue nor the state of any object enters the calculation.
"""

from __future__ import annotations

import math

COUNT = 25
PROFILE = "balanced"


def coefficient(index):
    """Minimum squared changes with fixed endpoints and zero discrete sum.

    With a sum constraint the stationary second difference is constant,
    so the solution is quadratic. Interpolate 0..24 inclusive. Some late
    coefficients must be negative to preserve the signed mean velocity.
    """
    if type(index) is not int or not 0 <= index < COUNT:
        raise ValueError("Unexpected transition step")
    t = index / (COUNT - 1)
    return (1 - t) * (1 - (3 * (COUNT - 1) / (COUNT - 2)) * t)


def reference(measured, nominal, index):
    weight = coefficient(index)
    if len(measured) != 7 or len(nominal) != 7:
        raise ValueError("Expected seven measured and nominal joint velocities")
    # Promote encoder samples before interpolation, including NumPy 2 float32
    # scalars. The audit reconstructs these same values from JSON numbers.
    result = [
        a if index == 0 else b + weight * (a - b)
        for a, b in zip(map(float, measured), map(float, nominal), strict=True)
    ]
    if not all(map(math.isfinite, result)):
        raise ValueError("Non-finite velocity reference")
    return result


def selected(previous, current, dual):
    """Constrain the transition to arms active in both adjacent lines."""
    if previous is None:
        return ()
    if not dual:
        return ("left",) if not previous.hold and not current.hold else ()
    return tuple(
        side
        for side, old, new in zip(("left", "right"), previous, current, strict=True)
        if not old.hold and not new.hold
    )


def initial_register(profile, previous, action, arm, *, first):
    """Independently recover the exact feedback on a preempted arm."""
    if profile not in ("constant", PROFILE):
        raise ValueError("Unknown velocity profile")
    initial = None
    if (
        profile == PROFILE
        and first
        and previous.get("owner")
        and not previous["hold"]
        and not previous["done"]
        and not action.get("hold")
    ):
        prior = previous["state"]["action"]
        if arm:
            prior = prior[arm]
        if not prior.get("hold"):
            field = "right_qvel" if arm == "right" else "qvel"
            initial = previous["state"][field][:7]
    if ("qd_initial" in action) != (initial is not None) or action.get(
        "qd_initial"
    ) != initial:
        raise ValueError("Inconsistent initial velocity register")
    return initial


def enable(table, driver):
    """Specialize the preflight driver, leaving historical classes untouched."""
    import numpy as np

    class TransitionTable(table):
        initial_velocity = None

        def take_dense_action(self, control_seq, save_freq=-1):
            if self.initial_velocity:
                control_seq = control_seq.copy()
                for side, measured in self.initial_velocity.items():
                    key = side + "_arm"
                    action = control_seq[key]
                    velocity = action["velocity"]
                    if velocity.shape != (1, 7):
                        raise ValueError("Expected one native seven-joint drive")
                    target = reference(measured, velocity[0], self.transition_step)
                    control_seq[key] = {
                        **action,
                        "velocity": np.asarray([target], dtype=velocity.dtype),
                    }
                self.transition_step += 1
            return super().take_dense_action(control_seq, save_freq=save_freq)

    class TransitionDriver(driver):
        def start(self, move):
            prior = self._remaining[-1] if self._remaining else None
            # A failed preflight leaves the original segment untouched.
            super().start(move)
            arms = selected(
                prior, self._remaining[-1], self.info.get("dual_arm", False)
            )
            task = self.task
            task.initial_velocity = {
                side: getattr(task.robot, side + "_entity").qvel[:7].tolist()
                for side in arms
            }
            task.transition_step = 0

        def tick(self):
            task = self.task
            initial = task.initial_velocity
            if not initial:
                return super().tick()
            try:
                done = super().tick()
                if task.transition_step != COUNT:
                    raise RuntimeError("Incomplete native velocity interpolation")
                for side, measured in initial.items():
                    action = (
                        self._action[side]
                        if self.info.get("dual_arm")
                        else self._action
                    )
                    action["qd_initial"] = measured
                return done
            finally:
                task.initial_velocity = None

    return TransitionTable, TransitionDriver
