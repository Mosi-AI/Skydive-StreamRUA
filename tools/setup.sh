#!/usr/bin/env bash
# Ubuntu 22.04, x86-64, Python 3.10. No sudo, desktop libraries or private paths.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source tools/env.sh
home="$STREAMRUA_HOME"
mkdir -p "$home"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$home/uv}" UV_PYTHON_INSTALL_DIR="$home/python"
export UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=3
env_install() {
    local dest="$home/$1" python="${STREAMRUA_PYTHON:-}"
    if [[ ! -x "$dest/bin/python" ]]; then
        if [[ -z "$python" ]]; then
            # evdev builds a small native extension. Managed Python includes Python.h.
            uv python install --no-bin 3.10.22
            python=$(uv python find --managed-python 3.10.22)
        fi
        uv venv --python "$python" "$dest"
    fi
    "$dest/bin/python" -c 'import sys; assert sys.version_info[:2]==(3,10)'
    uv pip install --python "$dest/bin/python" --index-url "${STREAMRUA_PYPI:-https://pypi.org/simple}" -r "requirements/$1.txt"
    uv pip check --python "$dest/bin/python"
}
download() {
    local file="$home/$1" url="$2" sha="$3" part attempt
    if [[ -s "$file" ]] && printf '%s  %s\n' "$sha" "$file" | sha256sum -c -; then
        return 0
    fi
    # A truncated transfer without Content-Length can still exit successfully.
    # Retry both network and checksum failures. Only install a verified file.
    part=$(mktemp "$file.XXXXXXXX.partial")
    for attempt in 1 2 3; do
        if wget -nv --tries=1 --timeout=90 --no-cache -O "$part" "$url" &&
            printf '%s  %s\n' "$sha" "$part" | sha256sum -c -; then
            mv -T -- "$part" "$file"
            return 0
        fi
        printf 'Download or SHA-256 check failed for %s (attempt %d/3)\n' "$1" "$attempt" >&2
        if (( attempt < 3 )); then sleep "$attempt"; fi
    done
    printf 'Unverified download left at %s\n' "$part" >&2
    return 1
}
system_package() {
    local archive="$1" pool="$2" sha="$3" prefix="$4"
    download "$archive" "${STREAMRUA_UBUNTU:-https://archive.ubuntu.com/ubuntu}/pool/$pool" "$sha"
    dpkg-deb -x "$home/$archive" "$home/$prefix"
}
setup_sim() {
    env_install sim
    local rev=f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
    local root="$home/LIBERO/libero/libero"
    mkdir -p "$LIBERO_CONFIG_PATH" "$home/datasets" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
    if [[ ! -e "$home/LIBERO/REVISION" ]]; then
        download "$rev.tar.gz" "https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/tar.gz/$rev" 0b0daa3659070f929d6032534d193b36b68acd7239b5a33bfc5472ba621ec18e
        mkdir -p "$home/LIBERO"
        tar -xzf "$home/$rev.tar.gz" --no-same-owner --strip-components=1 -C "$home/LIBERO" \
            "LIBERO-$rev"/{LICENSE,README.md,libero/libero/{__init__.py,envs,utils,assets,bddl_files,benchmark}}
        echo "$rev" > "$home/LIBERO/REVISION"
    fi
    [[ "$(cat "$home/LIBERO/REVISION")" == "$rev" ]]
    mkdir -p "$root/init_files"
    "$SIM_PY" - "$root" "$home" <<'PY'
from pathlib import Path
import sys,yaml
p,home=map(Path,sys.argv[1:])
paths=dict(benchmark_root=p,bddl_files=p/"bddl_files",assets=p/"assets",init_states=p/"init_files",datasets=home/"datasets")
(home/"config/config.yaml").write_text(yaml.safe_dump({k:str(v) for k,v in paths.items()}))
PY
    local version=23.2.1-1ubuntu3.1~22.04.4_amd64.deb
    system_package "libosmesa6_$version" "main/m/mesa/libosmesa6_$version" d961bee304d032b7a3f626239366bbe36c4481adb5699813389cdbd08d682269 mesa
    system_package "libglapi-mesa_$version" "main/m/mesa/libglapi-mesa_$version" bb9b515ea17ca816f878501d3b862c4bdfc3501482f96c9bbd8263bb402bc498 mesa
    local lib="$home/mesa/usr/lib/x86_64-linux-gnu"
    [[ -e "$lib/libOSMesa.so" ]] || ln -s libOSMesa.so.8 "$lib/libOSMesa.so"
    system_package wqy.deb universe/f/fonts-wqy-zenhei/fonts-wqy-zenhei_0.9.45-8_all.deb 496969d65dc5664a3291e678d5cbef6815dc308ee5bf37b656c00af2cb490410 fonts
    "$SIM_PY" -c 'import mujoco,robosuite,av; from libero.libero.envs import OffScreenRenderEnv; print("Simulation imports OK")'
}
setup_voice() {
    env_install voice
    local name="${STREAMRUA_ASR_DIR##*/}.tar.bz2"
    download "$name" "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$name" 5a2832047ea1f97dd0dc595b816c230c4bafad65cfc0341fa57517cadc50afd0
    tar -xjf "$home/$name" --no-same-owner -C "$home" --exclude='*/test_wavs'
    "$STREAMRUA_ASR_PY" -Bu streamrua/asr.py </dev/null
}
# Allow the offline tests to exercise the installer functions in isolation.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then return 0; fi
case "${1:-all}" in
    sim) setup_sim ;;
    voice) setup_voice ;;
    model) env_install model ;;
    all) setup_sim; env_install model ;;
    *) echo "usage  ./tools/setup.sh [sim|model|voice|all]" >&2; exit 2 ;;
esac
