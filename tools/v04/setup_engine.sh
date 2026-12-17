#!/usr/bin/env bash
# Isolated, pinned v0.4 engines on Ubuntu 22.04 x86_64. No system packages are installed.
set -euo pipefail
if (( $# != 1 )); then
    echo 'Usage  ./run.sh v04 setup vllm|sglang|flash|gateway' >&2
    exit 2
fi
engine="$1"
case "$engine" in
    vllm|sglang|gateway) python_version=3.11.18; deps="requirements/v04-$engine.txt" ;;
    flash) python_version=3.10.22; deps="requirements/model.txt" ;;
    *) echo 'Expected vllm, sglang, flash or gateway' >&2; exit 2 ;;
esac
source tools/setup.sh
export CUDA_VISIBLE_DEVICES=""
if [[ "$engine" == sglang ]]; then
    if [[ ! -e "$home/v04-libs" ]]; then
        archive=libnuma1_2.0.14-3ubuntu2_amd64.deb
        download "$archive" "${STREAMRUA_UBUNTU:-https://archive.ubuntu.com/ubuntu}/pool/main/n/numactl/$archive" 0721c89001fbbd1ada23e89da5d60e762763c1a7b3dc814a2e9a518480a8043d
        tmp=$(mktemp -d "$home/libs-XXXXXXXX")
        dpkg-deb -x "$home/$archive" "$tmp"
        mv -nT "$tmp" "$home/v04-libs"
    fi
    if [[ -z "${CUDA_HOME:-}" && ! -e "$home/cuda" ]]; then
        tmp=$(mktemp -d "$home/cuda-XXXXXXXX")
        install_component() {
            local archive="$1-linux-x86_64-$2-archive.tar.xz"
            download "$archive" "https://developer.download.nvidia.com/compute/cuda/redist/$1/linux-x86_64/$archive" "$3"
            tar --no-same-owner --strip-components=1 -xf "$home/$archive" -C "$tmp"
        }
        install_component cuda_nvcc 12.8.93 9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3
        install_component cuda_cudart 12.8.90 8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68
        install_component cuda_cccl 12.8.90 0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b
        ln -s lib "$tmp/lib64"
        mv -nT "$tmp" "$home/cuda"
    fi
    "${CUDA_HOME:-$home/cuda}/bin/nvcc" --version
fi
if [[ ! -e "$home/$engine" && ! -L "$home/$engine" ]]; then
    stage=$(mktemp -d "$home/$engine-XXXXXXXX")
    python="${STREAMRUA_ENGINE_PYTHON:-}"
    if [[ -z "$python" ]]; then
        uv python install --no-bin "$python_version"
        python=$(uv python find --managed-python "$python_version")
    fi
    uv venv --relocatable --python "$python" "$stage"
    packages=(-r "$deps")
    if [[ "$engine" == flash ]]; then
        archive=flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
        download "$archive" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/$archive" ce91e246f21d61ad66b1a7555340dbaa28e4aa86edcf00c18f0837422939b529
        packages+=("$home/$archive" einops==0.8.2)
    fi
    uv pip install --python "$stage/bin/python" --index-url "${STREAMRUA_PYPI:-https://pypi.org/simple}" "${packages[@]}"
    uv pip check --python "$stage/bin/python"
    mv -nT "$stage" "$home/$engine"
fi
uv pip check --python "$home/$engine/bin/python"
"$home/$engine/bin/python" -IB - "$engine" <<'PY'
import sys
from importlib.metadata import version
engine = sys.argv[1]
if engine == "gateway":
    if sys.version_info[:2] != (3, 11) or version("aiohttp") != "3.14.5" or version("pillow") != "13.0.0":
        raise SystemExit("Unexpected HTTP or image library version. Select a fresh STREAMRUA_HOME.")
    print("aiohttp", version("aiohttp"), "pillow", version("pillow"))
    sys.exit(0)
name, expected = {"vllm":("vllm","0.18.0"),"sglang":("sglang","0.5.10.post1"),"flash":("flash-attn","2.8.3")}[engine]
if version(name).split("+")[0]!=expected:
    raise SystemExit("Existing environment has a different engine version. Select a fresh STREAMRUA_HOME.")
print(name,version(name),"torch",version("torch"),"transformers",version("transformers"))
PY
