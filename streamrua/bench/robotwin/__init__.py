"""One interruptible block lift on a native RoboTwin 2.0 scene."""

from __future__ import annotations

import os
from pathlib import Path


def create(seed: int, run_dir: Path, *, swap_labels: bool = False):
    """Build and settle one scene. The common runtime owns the episode files."""
    home = os.environ.get("ROBOTWIN_HOME")
    icd = Path(home or "") / "lvp/share/vulkan/icd.d/lvp_icd.x86_64.json"
    if (
        not home
        or not icd.is_file()
        or any(
            os.getenv(key) != str(icd)
            for key in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES")
        )
    ):
        raise RuntimeError(
            "Run tools/setup_robotwin.sh and source tools/robotwin_env.sh first"
        )
    from .environment import BlockLift

    return BlockLift(seed, run_dir, swap_labels=swap_labels)


__all__ = ["create"]
