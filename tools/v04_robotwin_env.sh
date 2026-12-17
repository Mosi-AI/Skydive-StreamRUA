#!/usr/bin/env bash
# Source at checkout root. Keep the CPU-only Vulkan loader private to this process.
export ROBOTWIN_HOME="${ROBOTWIN_HOME:-${STREAMRUA_HOME:-$PWD/.local}/v04/robotwin}"
source tools/robotwin_env.sh
export LP_NUM_THREADS="${STREAMRUA_RASTER_THREADS:-3}"
export OPENCV_FOR_THREADS_NUM=1
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" TORCH_HOME="$XDG_CACHE_HOME/torch"
