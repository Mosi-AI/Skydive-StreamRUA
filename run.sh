#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source tools/env.sh
case "${1:-auto}" in
    preview) exec python3 -m http.server --directory docs --bind 127.0.0.1 "${2:-8080}" ;;
    weights) shift; exec python3 -Bu tools/weights.py "$@" ;;
    setup) shift; exec tools/setup.sh "$@" ;;
    auto) if (( $# )); then shift; fi; set -- run D01 "$@" ;;
    live) shift; set -- run live "$@" ;;
    D??|D01-late|cut|straight) set -- run "$@" ;;
esac
[[ -x "$SIM_PY" ]] || { echo 'Run ./run.sh setup sim first' >&2; exit 1; }
case "$1" in
    test) shift; exec "$SIM_PY" -B -m pytest -p no:cacheprovider -q tests "$@" ;;
    doctor|report|showcase|browser-report) tool="$1"; shift; exec "$SIM_PY" -Bu "tools/$tool.py" "$@" ;;
esac
exec "$SIM_PY" -Bu -m streamrua "$@"
