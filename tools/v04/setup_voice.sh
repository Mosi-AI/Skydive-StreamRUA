#!/usr/bin/env bash
# Reuse verified recognizers or create them only inside this checkout's home.
set -euo pipefail
if (( $# )); then
    echo 'Usage  ./run.sh v04 setup voice' >&2
    exit 2
fi
umask 077
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
home="${STREAMRUA_HOME:-$PWD/.local}"
asr_py="${STREAMRUA_ASR_PY-$home/voice/bin/python}"
zh="${STREAMRUA_ASR_DIR-$home/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30}"
en="${STREAMRUA_ASR_EN_DIR-$home/asr/en}"

# Explicit paths are inputs only. Check both languages before installing any
# missing defaults. The legacy helper resets ASR paths and creates STREAMRUA_HOME.
check_model() {
    local key="$1" folder="$2" part
    for part in encoder.int8.onnx decoder.onnx joiner.int8.onnx tokens.txt; do
        if [[ ! -d "$folder" || ! -f "$folder/$part" || ! -r "$folder/$part" ]]; then
            echo "Missing readable $part for $key at $folder" >&2
            exit 1
        fi
    done
}
install_py=0 install_zh=0 install_en=0
if [[ -v STREAMRUA_ASR_PY || -e "$asr_py" || -L "$asr_py" || -L "$home/voice" || -L "$home/voice/bin" ]]; then
    if [[ ! -f "$asr_py" || ! -x "$asr_py" ]]; then
        echo "Missing executable for STREAMRUA_ASR_PY at $asr_py" >&2
        exit 1
    fi
else
    install_py=1
fi
if [[ -v STREAMRUA_ASR_DIR || -e "$zh" || -L "$zh" ]]; then
    check_model STREAMRUA_ASR_DIR "$zh"
else
    install_zh=1
fi
if [[ -v STREAMRUA_ASR_EN_DIR || -e "$en" || -L "$en" || -L "$home/asr" ]]; then
    check_model STREAMRUA_ASR_EN_DIR "$en"
else
    install_en=1
fi
if (( install_py || install_zh || install_en )); then
    source tools/setup.sh
fi
if (( install_py )); then
    env_install voice
fi
if (( install_zh )); then
    name="${zh##*/}.tar.bz2"
    download "$name" "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$name" 5a2832047ea1f97dd0dc595b816c230c4bafad65cfc0341fa57517cadc50afd0
    stage=$(mktemp -d "$home/unpack-XXXXXXXX")
    tar -xjf "$home/$name" --no-same-owner -C "$stage" --exclude='*/test_wavs'
    mv -nT -- "$stage/${zh##*/}" "$zh"
    rmdir -- "$stage"
fi
if (( install_en )); then
    name=sherpa-onnx-streaming-zipformer-en-2023-06-26
    mkdir -p "$home/asr"
    download "asr/$name.tar.bz2" "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$name.tar.bz2" 639e25b578e9e997131402199419c13a941f8e4e198e2da1ce57dbf5cf401282
    stage=$(mktemp -d "$home/asr/unpack-XXXXXXXX")
    tar -xjf "$home/asr/$name.tar.bz2" --no-same-owner -C "$stage" --exclude='*/test_wavs'
    mkdir "$stage/en"
    for part in encoder.int8.onnx decoder.onnx joiner.int8.onnx; do
        mv -- "$stage/$name/${part%%.*}-epoch-99-avg-1-chunk-16-left-128.${part#*.}" "$stage/en/$part"
    done
    mv -- "$stage/$name/tokens.txt" "$stage/en/"
    mv -nT -- "$stage/en" "$en"
fi
unset PYTHONPATH
export STREAMRUA_ASR_PY="$asr_py" STREAMRUA_ASR_EN_DIR="$en"
for folder in "$zh" "$en"; do
    STREAMRUA_ASR_DIR="$folder" "$asr_py" -Bu streamrua/asr.py </dev/null
done
