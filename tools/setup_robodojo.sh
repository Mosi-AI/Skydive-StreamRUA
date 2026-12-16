#!/usr/bin/bash
# Rebuild the General Pickup CPU port in a private prefix, with no Kit or GPU.
set -euo pipefail
umask 077
if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != --client-only ]]; then
    echo "Usage  ./run.sh bench setup robodojo [--client-only]" >&2
    exit 2
fi
cd "$(/usr/bin/dirname "${BASH_SOURCE[0]}")/.."
export ROBODOJO_HOME="${ROBODOJO_HOME:-$HOME/local/streamrua/robodojo}"
case "$ROBODOJO_HOME" in /*) ;; *) echo "ROBODOJO_HOME must be absolute" >&2; exit 2 ;; esac
export TMPDIR="$ROBODOJO_HOME/tmp" XDG_CACHE_HOME="$ROBODOJO_HOME/cache"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv" UV_PYTHON_INSTALL_DIR="$ROBODOJO_HOME/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" PXR_WORK_THREAD_LIMIT=1
/usr/bin/mkdir -p "$TMPDIR" "$UV_CACHE_DIR"
exec 9>"$ROBODOJO_HOME/setup.lock"
/usr/bin/flock 9

uv_bin="${UV_BIN:-$HOME/.local/bin/uv}"
if [[ ! -x "$uv_bin" ]]; then uv_bin="$(type -P uv || true)"; fi
if [[ ! -x "$uv_bin" ]]; then echo "Supply the absolute path to uv in UV_BIN" >&2; exit 1; fi
py="$ROBODOJO_HOME/venv/bin/python"
if [[ ! -x "$py" ]]; then
    "$uv_bin" venv --python "${ROBODOJO_PYTHON:-/usr/bin/python3}" "$ROBODOJO_HOME/venv"
fi
if [[ "${1:-}" == --client-only ]]; then
    "$uv_bin" pip install --python "$py" --only-binary :all: -r requirements/robodojo-client.txt \
        --index-url "${STREAMRUA_PYPI:-https://pypi.org/simple}"
    "$uv_bin" pip check --python "$py"
    "$py" -B -c 'from streamrua.bench.robodojo.isaac import NativePickup; import imageio_ffmpeg; print("Isaac client ready",imageio_ffmpeg.get_ffmpeg_exe())'
    exit
fi
"$uv_bin" pip install --python "$py" --only-binary :all: -r requirements/robodojo.txt \
    --index-url "${STREAMRUA_PYPI:-https://pypi.org/simple}"
"$uv_bin" pip check --python "$py"

# Ubuntu 22.04 x86_64. Reuse local verified .debs read-only when available.
lib="$ROBODOJO_HOME/mesa/usr/lib/x86_64-linux-gnu"
install_mesa_library() {
    local file="${1}_23.2.1-1ubuntu3.1~22.04.4_amd64.deb" sha="$2" marker="$3"
    local archive="$HOME/local/streamrua/sim/$file"
    if [[ -r "$lib/$marker" ]]; then return; fi
    if [[ ! -s "$archive" ]]; then
        archive="$ROBODOJO_HOME/$file"
        if [[ ! -s "$archive" ]]; then
            local stage
            stage="$(/usr/bin/mktemp "$TMPDIR/$file.XXXXXX")"
            /usr/bin/wget -nv -t 3 -T 40 -O "$stage" \
                "${STREAMRUA_UBUNTU:-https://mirrors.tuna.tsinghua.edu.cn/ubuntu}/pool/main/m/mesa/$file"
            echo "$sha  $stage" | /usr/bin/sha256sum -c -
            /usr/bin/mv -n "$stage" "$archive"
        fi
    fi
    echo "$sha  $archive" | /usr/bin/sha256sum -c -
    /usr/bin/dpkg-deb -x "$archive" "$ROBODOJO_HOME/mesa"
}
install_mesa_library libosmesa6 d961bee304d032b7a3f626239366bbe36c4481adb5699813389cdbd08d682269 libOSMesa.so.8
install_mesa_library libglapi-mesa bb9b515ea17ca816f878501d3b862c4bdfc3501482f96c9bbd8263bb402bc498 libglapi.so.0
if [[ ! -e "$lib/libOSMesa.so" ]]; then /usr/bin/ln -s libOSMesa.so.8 "$lib/libOSMesa.so"; fi

source "$PWD/tools/robodojo_env.sh"
"$BENCH_PY" -B -m streamrua.bench.robodojo.convert
"$BENCH_PY" -B - <<'PY'
from contextlib import closing
from pathlib import Path
import os
import imageio_ffmpeg
from streamrua.bench.robodojo import create

with closing(create(0, Path(os.environ["TMPDIR"]))) as env:
    assert env.frame().mode == "RGB" and env.state()["step"] == 0
    assert env.image().size == env.frame().size
    env.hold()
    assert env.state()["step"] == 1 and not env.info["native"]
    print(env.info["backend"], env.info["task"], env.info["image_size"], imageio_ffmpeg.get_ffmpeg_exe())
PY
