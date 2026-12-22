#!/usr/bin/env bash
# Ubuntu x86-64, isolated Python + Vulkan CPU driver.
set -euo pipefail
umask 077
cd "$(/usr/bin/dirname "${BASH_SOURCE[0]}")/.."
source tools/robotwin_env.sh
home="$ROBOTWIN_HOME"
[[ "$home" = /* ]] || { echo 'ROBOTWIN_HOME must be absolute' >&2; exit 1; }
/usr/bin/mkdir -p "$home" "$XDG_RUNTIME_DIR" "$MPLCONFIGDIR"
export UV_CACHE_DIR="$home/uv-cache" UV_PYTHON_INSTALL_DIR="$home/python"
export UV_HTTP_TIMEOUT=180 UV_CONCURRENT_DOWNLOADS=3
export MAMBA_ROOT_PREFIX="$home/mamba" MAMBA_DOWNLOAD_THREADS=3 MAMBA_EXTRACT_THREADS=2
uv="${ROBOTWIN_UV:-$(command -v uv || true)}"
[[ -x "$uv" ]] || { echo 'Set ROBOTWIN_UV to the absolute path of uv' >&2; exit 1; }

fetch_verified() {
    local file="$home/$1" url="$2" digest="$3" temp
    if [[ -e "$file" ]]; then
        echo "$digest  $file" | /usr/bin/sha256sum --check -
        return
    fi
    temp=$(/usr/bin/mktemp "$file.XXXXXXXX.partial")
    /usr/bin/wget --quiet --tries=3 --timeout=120 --output-document="$temp" "$url"
    echo "$digest  $temp" | /usr/bin/sha256sum --check -
    /usr/bin/mv -n -- "$temp" "$file"
}

if [[ ! -x "$BENCH_PY" ]]; then
    "$uv" venv --python "${ROBOTWIN_PYTHON:-3.10.22}" "$home/venv"
fi
"$BENCH_PY" -c 'import sys; assert sys.version_info[:2] == (3, 10)'
# Only the CPU torch wheel comes from the secondary index.
"$uv" pip install --python "$BENCH_PY" --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.4.1+cpu'
"$uv" pip install --python "$BENCH_PY" --index-url https://pypi.org/simple -r requirements/robotwin.txt
"$uv" pip check --python "$BENCH_PY"
[[ -x "$FFMPEG_EXE" ]] || { echo "Missing imageio-ffmpeg binary $FFMPEG_EXE" >&2; exit 1; }

# Pin Mesa, the Vulkan loader and all their dependencies. No system ICD changes.
mamba=micromamba-2.10.0-0.tar.bz2
fetch_verified "$mamba" "https://conda.anaconda.org/conda-forge/linux-64/$mamba" \
    9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b
if [[ ! -x "$home/bin/micromamba" ]]; then
    /usr/bin/tar -xjf "$home/$mamba" --no-same-owner -C "$home" bin/micromamba
fi
if [[ ! -f "$VK_DRIVER_FILES" || ! -f "$home/lvp/lib/libvulkan.so.1" ]]; then
    op=create
    if [[ -f "$home/lvp/conda-meta/history" ]]; then op=install; fi
    HOME="$home" "$home/bin/micromamba" --no-rc "$op" -y -p "$home/lvp" --file requirements/robotwin-vulkan.txt
fi

rev="$ROBOTWIN_REVISION"
fetch_verified "robotwin-$rev.tar.gz" "https://codeload.github.com/RoboTwin-Platform/RoboTwin/tar.gz/$rev" \
    c01c02912e36a77c5b41da4f25b36232d62baa35b581a2d97d4eb221b243a291
fetch_verified embodiments.zip \
    https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/3dc3b798668feb99ac61cc9086d84cbcc3d79186/embodiments.zip \
    85ffeff55a5066def5931224a85cfa3f8abaa1fbf779bd17789a7fb3f85bc789
if [[ ! -f "$ROBOTWIN_SOURCE/.streamrua-cpu-v1" ]]; then
    /usr/bin/tar -xzf "$home/robotwin-$rev.tar.gz" --no-same-owner --skip-old-files -C "$home" \
        "RoboTwin-$rev"/{LICENSE,envs,env_cfg,data/decode_image_bit.py,assets/_download.py}
    "$BENCH_PY" - "$home/embodiments.zip" "$ROBOTWIN_SOURCE/assets" <<'PY'
import sys
import zipfile
from pathlib import Path

with zipfile.ZipFile(sys.argv[1]) as archive:
    for name in archive.namelist():
        if name.startswith("embodiments/franka-panda/") and not (Path(sys.argv[2]) / name).exists():
            archive.extract(name, sys.argv[2])
PY
    "$BENCH_PY" streamrua/bench/robotwin/prepare.py "$ROBOTWIN_SOURCE"
    /usr/bin/touch "$ROBOTWIN_SOURCE/.streamrua-cpu-v1"
fi
"$BENCH_PY" tools/v05/twin/assets.py "$ROBOTWIN_SOURCE/assets"
# The SAPIEN CPU wheel ships PhysX headers but no Python binding for
# articulation joint wrenches. Build only the readout for this pinned ABI.
packages=$("$BENCH_PY" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
pyinclude=$("$BENCH_PY" -c 'import sysconfig; print(sysconfig.get_path("include"))')
eigen=/usr/include/eigen3
sdk="$home/sdk/usr/include"
if [[ ! -r "$pyinclude/Python.h" || ! -r "$eigen/Eigen/Eigen" ]]; then
    if [[ ! -r "$sdk/python3.10/Python.h" || ! -r "$sdk/eigen3/Eigen/Eigen" ]]; then
        # Ubuntu 22.04: obtain development headers locally, never change the OS.
        (
            temp=$(/usr/bin/mktemp -d)
            trap 'rm -rf -- "$temp"' EXIT
            cd "$temp"
            apt-get download libpython3.10-dev libeigen3-dev
            for file in ./*.deb; do dpkg-deb -x "$file" "$home/sdk"; done
        )
    fi
    pyinclude="$sdk/python3.10"
    eigen="$sdk/eigen3"
fi
if [[ tools/v05/twin/wrench.cpp -nt "$packages/_streamrua_wrench.so" ]]; then
    "${CXX:-g++}" -std=c++17 -O2 -fPIC -shared -DNDEBUG -Wno-deprecated-declarations \
        -fabi-version=14 -D_GLIBCXX_USE_CXX11_ABI=0 \
        -I"$sdk" -I"$pyinclude" -I"$eigen" -I"$packages/torch/include" \
        -I"$packages/sapien/include" -I"$packages/sapien/include/physx/include" \
        tools/v05/twin/wrench.cpp -o "$packages/_streamrua_wrench.so"
fi
"$BENCH_PY" - <<'PY'
from streamrua.bench.robotwin.task import LiftScene
from PIL import Image
import imageio_ffmpeg, sapien, torch, _streamrua_wrench
assert torch.version.cuda is None
scene = sapien.Scene()
name = scene.render_system.device.name
assert "llvmpipe" in name.lower(), name
print(LiftScene.__name__, sapien.__version__, name, imageio_ffmpeg.get_ffmpeg_exe())
PY
