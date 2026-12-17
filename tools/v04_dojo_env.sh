#!/usr/bin/env bash
# Source this from the client process. Kit, its graphics libraries and the GPU
# namespace belong exclusively to the separate v4 Isaac Sim worker.
export BENCH_PY="${V04_DOJO_PY:-${ROBODOJO_HOME:-${STREAMRUA_HOME:-$PWD/.local}/robodojo}/venv/bin/python}"
if [[ ! -x "$BENCH_PY" ]]; then
    echo "Set V04_DOJO_PY to the v4 client interpreter. See RUNTIME.md." >&2
    return 1 2>/dev/null || exit 1
fi
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FFMPEG_EXE="${FFMPEG_EXE:-$("$BENCH_PY" -B -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')}"
