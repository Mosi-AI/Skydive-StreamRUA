#!/usr/bin/env bash
# Dedicated Fast-RUA Python, LIBERO-PRO and SAM3 runtime. Simulation only.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export STREAMRUA_HOME="${STREAMRUA_HOME:-$PWD/.local}"
export STREAMRUA_NATIVE_HOME="${STREAMRUA_NATIVE_HOME:-$STREAMRUA_HOME/v04-libero}"
export STREAMRUA_RUNS="${STREAMRUA_RUNS:-$PWD/runs/v04}"
export STREAMRUA_ASR_PY="${STREAMRUA_ASR_PY:-$STREAMRUA_HOME/voice/bin/python}"
export STREAMRUA_ASR_DIR="${STREAMRUA_ASR_DIR:-$STREAMRUA_HOME/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30}"
native="$STREAMRUA_NATIVE_HOME"
if [[ "${1:-}" == setup ]]; then
    shift
    exec tools/v04_libero_setup.sh "$@"
fi
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
    export STREAMRUA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LIBERO_CONFIG_PATH="$native/pro/config" LIBERO_PRO_ASSET_PATH="$native/pro/assets"
export LD_LIBRARY_PATH="${STREAMRUA_MESA:-$STREAMRUA_HOME/mesa}/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD:$native/upstream/harness/src"
export XDG_CACHE_HOME="$native/cache" MPLCONFIGDIR="$native/mpl" NUMBA_CACHE_DIR="$native/numba" TMPDIR="$native/tmp"
export CUDA_CACHE_PATH="$native/cache/cuda" TRITON_CACHE_DIR="$native/cache/triton" HF_HOME="$native/cache/hf"
export GIT_OPTIONAL_LOCKS=0
module=streamrua.v04.libero
if [[ " $* " == *" --help "* || " $* " == *" -h "* ]]; then
    exec python3 -Bu -m "$module" "$@"
fi
if [[ ! -x "$native/sim/bin/python" ]]; then
    echo 'Prepare the native environment with tools/v04_libero.sh setup' >&2
    exit 1
fi
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TMPDIR"
exec "$native/sim/bin/python" -Bu -m "$module" "$@"
