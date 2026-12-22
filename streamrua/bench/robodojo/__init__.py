"""RoboDojo General Pickup, pinned layout 0/3. The default backend is a CPU port."""

from __future__ import annotations

from pathlib import Path


def create(
    seed: int,
    run_dir: Path,
    *,
    swap_labels: bool = False,
    backend: str = "mujoco",
    score_target: str = "car",
):
    """Create one settled episode. The caller owns evidence files and close()."""
    if backend == "isaac":
        from .isaac import NativePickup

        return NativePickup(
            seed, run_dir, swap_labels=swap_labels, score_target=score_target
        )
    if backend != "mujoco":
        raise ValueError("Use the mujoco or isaac RoboDojo backend")
    from .port import GeneralPickup

    return GeneralPickup(seed, run_dir, swap_labels=swap_labels)


__all__ = ["create"]
