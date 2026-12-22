#!/usr/bin/env bash
# Install the pinned Fast-RUA simulation harness in a new environment.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export VL="${VL:-$PWD/.local/v05}"
home="${V05_LIBERO_HOME:-${STREAMRUA_HOME:-$PWD/.local}/libero}"
unset SETUP_DIR SRC_TARBALL_DIR SRC_DIR ASSETS_DIR CONFIG_DIR LOG_DIR FORCE_REINSTALL
unset MUJOCO_GL PYOPENGL_PLATFORM LIBERO_CONFIG_PATH PYTHONPATH
export UV_CACHE_DIR="$VL/uv" UV_PYTHON_INSTALL_DIR="$VL/python"
export XDG_CACHE_HOME="$VL/cache" PIP_CACHE_DIR="$VL/pip"
mkdir -p "$VL" "$(dirname "$home")"
mkdir "$home"
upstream="$home/upstream"
rev=51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd
git init -q "$upstream"
git -C "$upstream" fetch --depth=1 https://github.com/roboterax/Fast-RUA.git "$rev"
git -C "$upstream" checkout --detach "$rev"
uv python install --no-bin 3.11.18
BASE_PY="$(uv python find --managed-python 3.11.18)"
export BASE_PY VENV="$home/sim" DATA_DIR="$home/pro"
bash "$upstream/harness/scripts/setup/setup_libero.sh"
uv pip install --python "$VENV/bin/python" -r requirements/libero.txt
