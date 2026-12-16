#!/usr/bin/bash
# Initialize private caches and verify the existing pinned simulation install.
set -euo pipefail
cd "$(/usr/bin/dirname "${BASH_SOURCE[0]}")/.."
source tools/libero_env.sh
/usr/bin/mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
"$BENCH_PY" - <<'PY'
from importlib.metadata import version
from pathlib import Path
import os
import sys

import imageio_ffmpeg
from PIL import Image
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from streamrua.physics import TASK
from streamrua.bench.libero import create

root = Path(os.environ["STREAMRUA_LIBERO_HOME"])
revision = (root / "LIBERO/REVISION").read_text().strip()
if revision != "f78abd68ee283de9f9be3c8f7e2a9ad60246e95c":
    raise SystemExit(f"Unexpected LIBERO revision {revision}")
task = Path(get_libero_path("bddl_files")) / TASK
if not task.is_file() or not Path(get_libero_path("assets")).is_dir():
    raise SystemExit(f"Check LIBERO configuration in {root}/config")
print(f"Python {sys.executable}, {OffScreenRenderEnv.__name__}, {os.environ['MUJOCO_GL']}")
print(f"{task} @ {revision}")
print(f"MuJoCo {version('mujoco')}, robosuite {version('robosuite')}, "
      f"Pillow {Image.__version__}, FFmpeg {imageio_ffmpeg.get_ffmpeg_version()}")
PY
