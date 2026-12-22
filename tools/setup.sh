#!/usr/bin/env bash
# Ubuntu 22.04, x86-64, Python 3.10. No sudo, desktop libraries or private paths.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export STREAMRUA_HOME="${STREAMRUA_HOME:-$PWD/.local}"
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
setup_tts() {
    local name=vits-zh-hf-fanchen-C stage part
    local target="${STREAMRUA_TTS_DIR:-$VL/$name}"
    if [[ -d "$target" ]]; then
        for part in "$name.onnx" tokens.txt lexicon.txt; do
            test -s "$target/$part" || { echo "Incomplete TTS model at $target" >&2; return 1; }
        done
        return
    fi
    mkdir -p "$(dirname "$target")"
    stage=$(mktemp -d "$(dirname "$target")/tts.XXXXXXXX")
    (
        trap 'rm -rf -- "$stage"' EXIT
        home="$stage"
        download "$name.tar.bz2" "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/$name.tar.bz2" 523aae3e6cf1bef3c05e2b0105d1ee15d53987a3bb559f78ba84fb7c4f990bd6
        tar -xjf "$stage/$name.tar.bz2" --no-same-owner -C "$stage" \
            "$name/$name.onnx" "$name/tokens.txt" "$name/lexicon.txt"
        mv -nT -- "$stage/$name" "$target"
    )
}
setup_mesa() {
    local version=23.2.1-1ubuntu3.1~22.04.4_amd64.deb
    system_package "libosmesa6_$version" "main/m/mesa/libosmesa6_$version" d961bee304d032b7a3f626239366bbe36c4481adb5699813389cdbd08d682269 mesa
    system_package "libglapi-mesa_$version" "main/m/mesa/libglapi-mesa_$version" bb9b515ea17ca816f878501d3b862c4bdfc3501482f96c9bbd8263bb402bc498 mesa
    local lib="$home/mesa/usr/lib/x86_64-linux-gnu"
    [[ -e "$lib/libOSMesa.so" ]] || ln -s libOSMesa.so.8 "$lib/libOSMesa.so"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    setup_mesa
fi
