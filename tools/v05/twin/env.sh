#!/usr/bin/env bash
# Source at repository root. Dependencies are read-only, all writes go to VL.
: "${V:?Set V to the new lab directory}"
: "${VL:?Set VL to the new local workspace}"
if [[ -z "${ROBOTWIN_HOME:-}" && -r "$VL/twin/runtime-root" ]]; then
    IFS= read -r ROBOTWIN_HOME < "$VL/twin/runtime-root"
    export ROBOTWIN_HOME
fi
source tools/robotwin_env.sh
export LP_NUM_THREADS="${STREAMRUA_RASTER_THREADS:-3}" OPENCV_FOR_THREADS_NUM=1
export V05_SIM_PY="$BENCH_PY"
export PYTHONPATH="$PWD:$PYTHONPATH"
export XDG_CACHE_HOME="$VL/twin/cache" XDG_RUNTIME_DIR="$VL/twin/tmp"
export XDG_CONFIG_HOME="$VL/twin/config" XDG_STATE_HOME="$VL/twin/state"
export MPLCONFIGDIR="$VL/twin/mpl" TMPDIR="$VL/twin/tmp"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" TORCH_HOME="$XDG_CACHE_HOME/torch"
if [[ ! -x "$BENCH_PY" || ! -r "$VK_DRIVER_FILES" || ! -d "$ROBOTWIN_SOURCE/envs" ]]; then
    echo "Set ROBOTWIN_HOME to the pinned CPU RoboTwin installation" >&2
    return 1
fi
mkdir -p -m 700 "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_STATE_HOME" "$MPLCONFIGDIR"
