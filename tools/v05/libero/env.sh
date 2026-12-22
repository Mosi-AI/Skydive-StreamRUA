# Source from the project root. V05_LIBERO_HOME is a read-only simulation install.
: "${V:?set V to the working root}" "${VL:?set VL to the private local cache root}"
if [ -z "${V05_LIBERO_HOME:-}" ] && [ -f "$VL/libero/runtime-root" ]; then
    IFS= read -r V05_LIBERO_HOME < "$VL/libero/runtime-root"
fi
native_home="${STREAMRUA_HOME:-$PWD/.local}/libero"
if [[ ! -d "$native_home" && -d "${STREAMRUA_HOME:-$PWD/.local}/v04-libero" ]]; then
    native_home="${STREAMRUA_HOME:-$PWD/.local}/v04-libero"
fi
export V05_LIBERO_HOME="${V05_LIBERO_HOME:-${STREAMRUA_NATIVE_HOME:-$native_home}}"
if [ ! -x "$V05_LIBERO_HOME/sim/bin/python" ] || [ ! -d "$V05_LIBERO_HOME/upstream/harness/src" ]; then
    printf '%s\n' "Expected a simulation environment and the Fast-RUA harness in $V05_LIBERO_HOME" >&2
    return 1
fi
export V05_SIM_PY="$V05_LIBERO_HOME/sim/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LIBERO_CONFIG_PATH="$VL/libero/pro/config"
export LIBERO_PRO_ASSET_PATH="$V05_LIBERO_HOME/pro/assets"
export NUMBA_CACHE_DIR="$VL/libero/numba" MPLCONFIGDIR="$VL/libero/mpl"
export XDG_CACHE_HOME="$VL/libero/cache" TMPDIR="$VL/libero/tmp"
mkdir -p -- "$LIBERO_CONFIG_PATH" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TMPDIR"
export PYTHONPATH="$PWD:$V05_LIBERO_HOME/upstream/harness/src"
if [[ -z "${STREAMRUA_MESA:-}" && -d "$V05_LIBERO_HOME/mesa/usr" ]]; then
    STREAMRUA_MESA="$V05_LIBERO_HOME/mesa"
fi
export STREAMRUA_MESA="${STREAMRUA_MESA:-${STREAMRUA_HOME:-$PWD/.local}/mesa}"
export LD_LIBRARY_PATH="$V05_LIBERO_HOME/lib:$STREAMRUA_MESA/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=2
