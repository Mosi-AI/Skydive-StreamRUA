#!/usr/bin/env bash
# Install only missing components. Never pip-install into a supplied interpreter.
set -euo pipefail
umask 077
if (( $# )); then
    echo 'Usage: ./run.sh setup jev   (V05_JEV_HOME, V05_JEV_PY). Downloads ~55 GB of model files on a new install.'
    [[ "$#" == 1 && ( "$1" == --help || "$1" == -h ) ]] && exit 0
    exit 2
fi
repo=$(pwd -P)
home=$(realpath -m -- "${V05_JEV_HOME:-$(dirname "$repo")/sage-decision-27b}")
if [[ "$home" == "$repo" || "$home" == "$repo/"* ]]; then
    echo "Set V05_JEV_HOME to a directory outside the repository." >&2
    exit 2
fi
export V05_JEV_HOME="$home"
python="${V05_JEV_PY:-$home/.venv/bin/python}"
if [[ -n "${V05_JEV_PY:-}" || -e "$home/.venv" || -L "$home/.venv" ]]; then
    if [[ ! -x "$python" || ! -f "$python" ]]; then
        echo "Missing Jev interpreter at $python. Check V05_JEV_PY." >&2
        exit 2
    fi
else
    mkdir -p "$home"
    stage=$(mktemp -d "$home/install.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    uv venv --python 3.12 --relocatable "$stage/venv"
    uv pip install --python "$stage/venv/bin/python" -r requirements/jev.txt
    mv -nT -- "$stage/venv" "$home/.venv"
fi
"$python" -IB tools/v05/jev_server.py --prepare
