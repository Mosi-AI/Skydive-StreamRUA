#!/usr/bin/env bash
# Source from the new clone. Isaac Kit and Vulkan run in the isolated worker only.
export V05_SIM_PY="${V05_DOJO_PY:-${VL:?Set VL to the private v0.5 environment root}/dojo/client/bin/python}"
if [[ ! -x "$V05_SIM_PY" ]]; then
    echo "Set V05_DOJO_PY to the dedicated RoboDojo client interpreter." >&2
    return 1 2>/dev/null || exit 1
fi
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export FFMPEG_EXE="${FFMPEG_EXE:-$("$V05_SIM_PY" -B -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')}"
