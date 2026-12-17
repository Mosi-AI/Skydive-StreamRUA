"""Optional guarded launcher. All SAM3 processing stays in the pinned service."""

import os
import runpy
import sys
from pathlib import Path

from ..contexts import ENV, attest
from .services import check_harness


def main():
    if not os.environ.get(ENV) or len(sys.argv) < 2:
        raise ValueError("Start this worker through the GPU guard")
    home = Path(sys.argv[1])
    check_harness(home)
    path = home / "upstream/harness/services/sam3_server.py"
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    if not device.startswith("GPU-") or "," in device:
        raise RuntimeError("Expected one verified GPU for the SAM3 service")
    attest(device, 0)
    sys.path.insert(0, str(path.parent))
    sys.argv = [str(path), *sys.argv[2:]]
    runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
