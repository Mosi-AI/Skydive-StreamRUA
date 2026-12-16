#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source tools/env.sh
case "${1:-auto}" in
    trace) shift; exec python3 -B tools/origin.py "$@" ;;
    preview) exec python3 -B tools/preview.py "${2:-8080}" ;;
    reproduce|attribution|transfer)
        tool="$1"; shift
        [[ -x "$STREAMRUA_MODEL_PY" ]] || { echo 'Run ./run.sh setup model first' >&2; exit 1; }
        exec "$STREAMRUA_MODEL_PY" -Bu "tools/$tool.py" "$@" ;;
    weights) shift; exec python3 -Bu tools/weights.py "$@" ;;
    setup) shift; exec tools/setup.sh "$@" ;;
    auto) if (( $# )); then shift; fi; set -- run D01 "$@" ;;
    live) shift; set -- run live "$@" ;;
    D??|D01-late|cut|straight|story|boomerang|inspection) set -- run "$@" ;;
esac
[[ -x "$SIM_PY" ]] || { echo 'Run ./run.sh setup sim first' >&2; exit 1; }
case "$1" in
    test) shift; exec "$SIM_PY" -B -m pytest -p no:cacheprovider -q tests "$@" ;;
    replay) shift; exec "$SIM_PY" -Bu tools/traces.py "$@" ;;
    rollouts) shift; exec "$SIM_PY" -Bu -m experiments.models.rollouts "$@" ;;
    inside) shift; exec "$SIM_PY" -Bu -m tools.inside.render "$@" ;;
    doctor|report|showcase|gallery|browser-report|longtake|stage|films|decisions|playback|layouts|late|branches|contacts|preempt|display_probe|replay_series) tool="$1"; shift; exec "$SIM_PY" -Bu "tools/$tool.py" "$@" ;;
esac
exec "$SIM_PY" -Bu -m streamrua "$@"
