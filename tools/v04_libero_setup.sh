#!/usr/bin/env bash
# Populate a separate simulator environment. Only read the base model, voice and Mesa runtimes.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export GIT_OPTIONAL_LOCKS=0 GIT_TERMINAL_PROMPT=0 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1
unset PYTHONPATH LIBERO_CONFIG_PATH MUJOCO_GL PYOPENGL_PLATFORM
# The upstream installer cleans its own build directories. Ignore inherited
# path overrides from other tasks before setting explicit private roots below.
unset SETUP_DIR SRC_TARBALL_DIR SRC_DIR ASSETS_DIR CONFIG_DIR LOG_DIR FORCE_REINSTALL
base="${STREAMRUA_HOME:-$PWD/.local}"
home="${STREAMRUA_NATIVE_HOME:-$base/v04-libero}"
model="${STREAMRUA_MODEL_PY:-$base/model/bin/python}"
mesa="${STREAMRUA_MESA:-$base/mesa}"
mode=--install
if (( $# == 1 )); then mode=$1; fi
if (( $# > 1 )) || [[ "$mode" != --install && "$mode" != --check ]]; then
    echo 'Usage  ./run.sh v04 setup libero [--install|--check]' >&2
    exit 2
fi
failure() { echo "$*" >&2; exit 1; }
[[ -x "$model" && -d "$mesa" ]] || failure 'Prepare the model and Mesa with ./run.sh setup first.'
if [[ "$mode" == --install ]]; then
    if [[ ! -e "$home" ]]; then
        mkdir -p "$home"
        touch "$home/.streamrua-v04"
    fi
    [[ ! -L "$home" && -f "$home/.streamrua-v04" ]] ||
        failure 'Install requires a new native directory. Choose a fresh STREAMRUA_NATIVE_HOME.'
    for dir in sim sam-deps pro cache tmp python upstream sam3-src; do
        [[ ! -L "$home/$dir" ]] || failure "Install refuses symlinked output $home/$dir"
    done
    command -v uv >/dev/null || failure 'uv is required to install the native runtime.'
    mkdir -p "$home"/{tmp,cache,mpl,numba}
fi
home="$(cd "$home" && pwd -P)"
export TMPDIR="$home/tmp" XDG_CACHE_HOME="$home/cache" MPLCONFIGDIR="$home/mpl"
export NUMBA_CACHE_DIR="$home/numba" HF_HOME="$home/cache/hf" TORCH_HOME="$home/cache/torch"
export UV_CACHE_DIR="$home/cache/uv" UV_PYTHON_INSTALL_DIR="$home/python" PIP_CACHE_DIR="$home/cache/pip"

pin_source() {
    local repo="$1" pin="$2" dir="$3" rev
    if [[ "$mode" == --install && ! -e "$dir" ]]; then
        git init -q "$dir"
        git -C "$dir" remote add origin "$repo"
        git -C "$dir" remote set-url --push origin DISABLED
    fi
    if [[ "$mode" == --install ]] && ! git -C "$dir" rev-parse --verify HEAD >/dev/null 2>&1; then
        [[ ! -L "$dir" && "$(git -C "$dir" remote get-url origin)" == "$repo" ]] ||
            failure "Unexpected source directory $dir"
        git -C "$dir" fetch --depth=1 origin "$pin"
        git -C "$dir" checkout --detach "$pin"
    fi
    rev="$(git -C "$dir" rev-parse HEAD)"
    [[ "$rev" == "$pin" ]] || failure "Expected $pin in $dir"
    git -C "$dir" diff --quiet HEAD -- || failure "Modified source tree at $dir"
}

pin_source https://github.com/roboterax/Fast-RUA.git 51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd "$home/upstream"
pin_source https://github.com/facebookresearch/sam3.git a922b94a49a24e442a452361d1cc661bd969d2f4 "$home/sam3-src"
harness="$home/upstream/harness"
sim="$home/sim/bin/python"
if [[ "$mode" == --install ]]; then
    unset HF_HUB_OFFLINE
    export VENV="$home/sim" DATA_DIR="$home/pro"
    if [[ -z "${BASE_PY:-}" ]]; then
        uv python install --no-bin 3.11.18
        BASE_PY="$(uv python find --managed-python 3.11.18)"
    fi
    export BASE_PY
    bash "$harness/scripts/setup/setup_libero.sh"
    uv pip install --python "$sim" -r requirements/v04-libero.txt
    uv pip install --python "$model" --no-deps --target "$home/sam-deps" -r requirements/v04-libero-sam.txt
fi
export LD_LIBRARY_PATH="$mesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBERO_CONFIG_PATH="$home/pro/config" LIBERO_PRO_ASSET_PATH="$home/pro/assets"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa HF_HUB_OFFLINE=1
checkpoint="${SAM3_CHECKPOINT_PATH:-$home/sam3/sam3.pt}"
[[ -r "$checkpoint" ]] || failure 'Set SAM3_CHECKPOINT_PATH to an approved local sam3.pt.'
PYTHONPATH="$PWD:$harness/src" "$sim" -B - "$checkpoint" <<'PY'
from pathlib import Path
import sys
import mujoco, httpx, msgpack, websockets
from rua_harness.benches.libero.server import Server
from streamrua.integrity import digest
from streamrua.v04.libero import SAM3_SHA256
from streamrua.v04.libero.session import Session
if digest(Path(sys.argv[1])) != SAM3_SHA256:
    raise SystemExit("SAM3 checkpoint SHA-256 does not match")
print("Fast-RUA, MuJoCo", mujoco.__version__, "SAM3 checkpoint", SAM3_SHA256)
PY
PYTHONPATH="$home/sam3-src:$home/sam-deps:$harness/src" "$model" -B - <<'PY'
import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
print("SAM3 dependencies available. Torch", torch.__version__)
PY
