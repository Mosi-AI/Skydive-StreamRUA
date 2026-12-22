#!/usr/bin/env bash
# Source in the simulator shell for RoboTwin. Vulkan must see only Mesa lavapipe.
robotwin_home="${STREAMRUA_HOME:-$PWD/.local}/robotwin"
if [[ ! -d "$robotwin_home" && -d "${STREAMRUA_HOME:-$PWD/.local}/v04/robotwin" ]]; then
    robotwin_home="${STREAMRUA_HOME:-$PWD/.local}/v04/robotwin"
fi
export ROBOTWIN_HOME="${ROBOTWIN_HOME:-$robotwin_home}"
export ROBOTWIN_REVISION=11702113eb0ef07d57222e2de88770d020b925c5
export ROBOTWIN_SOURCE="$ROBOTWIN_HOME/RoboTwin-$ROBOTWIN_REVISION"
export BENCH_PY="$ROBOTWIN_HOME/venv/bin/python"
export FFMPEG_EXE="$ROBOTWIN_HOME/venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
export PYTHONPATH="$ROBOTWIN_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$ROBOTWIN_HOME/cache" MPLCONFIGDIR="$ROBOTWIN_HOME/cache/mpl"
export XDG_RUNTIME_DIR="$ROBOTWIN_HOME/tmp" TMPDIR="$ROBOTWIN_HOME/tmp"
export LD_LIBRARY_PATH="$ROBOTWIN_HOME/lvp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_DRIVER_FILES="$ROBOTWIN_HOME/lvp/share/vulkan/icd.d/lvp_icd.x86_64.json"
export VK_ICD_FILENAMES="$VK_DRIVER_FILES" CUDA_VISIBLE_DEVICES=""
export __EGL_VENDOR_LIBRARY_FILENAMES=/dev/null
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=5
