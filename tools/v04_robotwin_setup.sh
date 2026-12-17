#!/usr/bin/env bash
# Keep installation and the v0.4 run/live entry points on the same private path.
set -euo pipefail
if (( $# )); then
    echo 'Usage  ./run.sh v04 setup robotwin' >&2
    exit 2
fi
umask 077
cd "$(dirname "$0")/.."
export ROBOTWIN_HOME="${ROBOTWIN_HOME:-${STREAMRUA_HOME:-$PWD/.local}/v04/robotwin}"
exec bash tools/setup_robotwin.sh
