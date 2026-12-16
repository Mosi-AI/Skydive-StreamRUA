#!/usr/bin/bash
# Source in the simulation process. Keep the shared simulation install read-only.
if [[ -z "${STREAMRUA_LIBERO_HOME:-}" ]]; then
    if [[ -n "${STREAMRUA_HOME:-}" ]]; then
        export STREAMRUA_LIBERO_HOME="$STREAMRUA_HOME"
    elif [[ -x "$PWD/.local/sim/bin/python" ]]; then
        export STREAMRUA_LIBERO_HOME="$PWD/.local"
    else
        export STREAMRUA_LIBERO_HOME="$HOME/local/streamrua/clean"
    fi
fi
export BENCH_PY="$STREAMRUA_LIBERO_HOME/sim/bin/python"
export LIBERO_CONFIG_PATH="$STREAMRUA_LIBERO_HOME/config"
export PYTHONPATH="$STREAMRUA_LIBERO_HOME/LIBERO"
export LD_LIBRARY_PATH="$STREAMRUA_LIBERO_HOME/mesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=0
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export XDG_CACHE_HOME="$HOME/local/streamrua/libero/cache"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
if [[ ! -x "$BENCH_PY" || ! -r "$LIBERO_CONFIG_PATH/config.yaml" ]]; then
    echo "Missing LIBERO simulation environment at $STREAMRUA_LIBERO_HOME" >&2
    return 1 2>/dev/null || exit 1
fi
