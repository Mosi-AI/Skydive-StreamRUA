#!/usr/bin/bash
# Source this only in the process running the simulation. The model has its own environment.
export ROBODOJO_HOME="${ROBODOJO_HOME:-$HOME/local/streamrua/robodojo}"
export BENCH_PY="$ROBODOJO_HOME/venv/bin/python"
export LD_LIBRARY_PATH="$ROBODOJO_HOME/mesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export XDG_CACHE_HOME="$ROBODOJO_HOME/cache" TMPDIR="$ROBODOJO_HOME/tmp"
if [[ ! -x "$BENCH_PY" ]]; then
    echo "Run ./run.sh bench setup robodojo, or add --client-only for an external Isaac worker" >&2
    return 1 2>/dev/null || exit 1
fi
