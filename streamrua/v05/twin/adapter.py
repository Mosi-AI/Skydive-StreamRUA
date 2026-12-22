"""Public entry points. Importing this module does not initialize SAPIEN."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .feedback import sample_times
from .layout import SEED

__all__ = ["create", "replay_frames", "replay_samples", "sample_times"]


def _check_cpu():
    home = Path(os.environ.get("ROBOTWIN_HOME", ""))
    icd = home / "lvp/share/vulkan/icd.d/lvp_icd.x86_64.json"
    if (
        os.getenv("CUDA_VISIBLE_DEVICES") != ""
        or not icd.is_file()
        or any(
            os.getenv(k) != str(icd) for k in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES")
        )
        or os.getenv("ROBOTWIN_REVISION") != "11702113eb0ef07d57222e2de88770d020b925c5"
    ):
        raise RuntimeError("Source tools/v05/twin/env.sh with CPU lavapipe")
    panda = Path(os.environ["ROBOTWIN_SOURCE"]) / "assets/embodiments/franka-panda"
    digest = hashlib.sha256((panda / "panda_stream.urdf").read_bytes()).hexdigest()
    if digest != "a7cdca143269e6f53219f682a20a9640af897f4dcca0917b53ee9ff25e1c2f06":
        raise RuntimeError("Unexpected Panda URDF")


def create(run_dir: Path):
    """One physical reset. The runner alone owns task and speech boundaries."""
    _check_cpu()
    from ...shared.robotwin.control import Options
    from .runtime import Twin
    from .scene import Bench

    task = Bench(SEED, run_dir)
    # Twin installs its own single-body 250 Hz recorder after initialization.
    task.runtime = Options(pacing="substep", feedback="ticks", ik="preflight")
    try:
        return Twin(task, run_dir)
    except BaseException:
        task.close_env()
        raise


def replay_frames(run_dir: Path, steps: list[int]):
    from .feedback import SUBSTEPS

    for sample, frame in replay_samples(run_dir, [i * SUBSTEPS for i in steps]):
        yield sample // SUBSTEPS, frame


def replay_samples(run_dir: Path, samples: list[int]):
    """Render the exact recorded samples. No controller and no physics stepping."""
    _check_cpu()
    from .studio import render_samples

    yield from render_samples(run_dir, samples)
