#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ "${1:-}" == bench ]]; then shift; exec tools/bench.sh "$@"; fi
source tools/env.sh
case "${1:-auto}" in
    stream) shift; exec python3 -Bu tools/stream.py "$@" ;;
    camera-parallel) shift; exec python3 -Bu -m tools.camera_parallel "$@" ;;
    trace) shift; exec python3 -B tools/origin.py "$@" ;;
    preview) exec python3 -B tools/preview.py "${2:-8080}" ;;
    camera-lookup)
        shift
        if [[ " $* " == *" --run "* || " $* " == *" --run="* ]]; then
            [[ -x "$STREAMRUA_MODEL_PY" ]] || { echo 'Run ./run.sh setup model first' >&2; exit 1; }
            exec "$STREAMRUA_MODEL_PY" -Bu -m tools.camera_lookup "$@"
        fi
        exec python3 -Bu -m tools.camera_lookup "$@" ;;
    camera-predict)
        shift
        [[ -x "$STREAMRUA_MODEL_PY" ]] || { echo 'Run ./run.sh setup model first' >&2; exit 1; }
        exec "$STREAMRUA_MODEL_PY" -Bu -m tools.camera_predict "$@" ;;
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
    inputs) shift; exec "$SIM_PY" -Bu -m streamrua.input_viewer "$@" ;;
    camera) shift; exec "$SIM_PY" -Bu -m streamrua.camera "$@" ;;
    camera-export) shift; exec "$SIM_PY" -Bu -m streamrua.camera.export "$@" ;;
    verify-cameras) shift; exec "$SIM_PY" -Bu -m tools.check_camera "$@" ;;
    score-camera) shift; exec "$SIM_PY" -Bu -m streamrua.camera.score "$@" ;;
    stream-film) shift; exec "$SIM_PY" -Bu -m tools.stream_film "$@" ;;
    camera-film) shift; exec "$SIM_PY" -Bu -m tools.camera_film "$@" ;;
    camera-decisions) shift; exec "$SIM_PY" -Bu -m tools.camera_decisions "$@" ;;
    camera-fleet) shift; exec "$SIM_PY" -Bu -m tools.camera_fleet "$@" ;;
    camera-live) shift; exec "$SIM_PY" -Bu -m tools.camera_live "$@" ;;
    camera-timing) shift; exec "$SIM_PY" -Bu -m tools.camera_timing "$@" ;;
    scaling-report) shift; exec "$SIM_PY" -Bu -m tools.scaling_report "$@" ;;
    camera-history) shift; exec "$SIM_PY" -Bu -m tools.camera_history "$@" ;;
    camera-dialogue) shift; exec "$SIM_PY" -Bu -m tools.camera_dialogue "$@" ;;
    camera-scaling) shift; exec "$SIM_PY" -Bu -m tools.camera_scaling "$@" ;;
    camera-series) shift; exec "$SIM_PY" -Bu -m tools.camera_series "$@" ;;
    camera-report) shift; exec "$SIM_PY" -Bu -m tools.camera_report "$@" ;;
    grounding|vision-pairs)
        tool="${1//-/_}"; shift
        python="$SIM_PY"
        if [[ " $* " = *" --rerun "* || "${1:-}" == predict ]]; then
            python="$STREAMRUA_MODEL_PY"
        fi
        exec "$python" -Bu -m "tools.$tool" "$@" ;;
    rollouts) shift; exec "$SIM_PY" -Bu -m experiments.models.rollouts "$@" ;;
    inside) shift; exec "$SIM_PY" -Bu -m tools.inside.render "$@" ;;
    four) shift; exec "$SIM_PY" -Bu -m tools.inside.four "$@" ;;
    four-data) shift; exec "$SIM_PY" -Bu -m tools.inside.four_data "$@" ;;
    doctor|report|showcase|gallery|browser-report|longtake|stage|films|decisions|playback|layouts|late|branches|contacts|preempt|display_probe|replay_series) tool="$1"; shift; exec "$SIM_PY" -Bu "tools/$tool.py" "$@" ;;
esac
exec "$SIM_PY" -Bu -m streamrua "$@"
