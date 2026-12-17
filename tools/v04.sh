#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export STREAMRUA_HOME="${STREAMRUA_HOME:-$PWD/.local}"
export STREAMRUA_MODELS_HOME="${STREAMRUA_MODELS_HOME:-$STREAMRUA_HOME}"
export STREAMRUA_RUNS="${STREAMRUA_RUNS:-$PWD/runs}"
case "${1:-}" in
    ""|-h|--help)
        cat <<'HELP'
Skydive StreamRUA v0.4   Simulation only
  ./run.sh v04 setup voice|robotwin|vllm|sglang|flash|gateway
  ./run.sh v04 setup libero [--install|--check]
  ./run.sh v04 models available|download|check [MODEL ...]
  ./run.sh v04 run libero|robotwin|dojo [--help]
  ./run.sh v04 live libero|robotwin|dojo [--help]
  ./run.sh v04 serve --engine vllm|sglang|transformers --model 4b --gpus ID[,ID] [--tp N]
  ./run.sh v04 guard --gpus ID[,ID] [--idle 60] [--pid-namespace] COMMAND [ARGS ...]
  ./run.sh v04 voice-check [--lang zh|en|both]
  ./run.sh v04 audit [--asr] [--require-success] EPISODE ...
  ./run.sh v04 metrics EPISODE ...
  ./run.sh v04 preview [PORT]
HELP
        exit 0 ;;
    setup)
        case "${2:-}" in
            vllm|sglang|flash|gateway) shift; exec bash tools/v04/setup_engine.sh "$@" ;;
            robotwin) shift 2; exec bash tools/v04_robotwin_setup.sh "$@" ;;
            voice) shift 2; exec bash tools/v04/setup_voice.sh "$@" ;;
            libero) shift 2; exec bash tools/v04_libero.sh setup "$@" ;;
            *) echo 'Usage  ./run.sh v04 setup voice|libero|robotwin|vllm|sglang|flash|gateway' >&2; exit 2 ;;
        esac ;;
    models) shift; exec python3 -Bu -m streamrua.bench.weights "$@" ;;
    serve)
        shift
        source tools/v04/engine_env.sh
        module=streamrua.v04.gateway
        if [[ " $* " == *" --help "* || " $* " == *" -h "* ]]; then
            exec python3 -Bu -m "$module" "$@"
        fi
        engine=vllm
        last=
        for token in "$@"; do
            if [[ "$last" == --engine ]]; then engine=$token; fi
            if [[ "$token" == --engine=* ]]; then engine=${token#*=}; fi
            last=$token
        done
        engine_python "$engine"
        if [[ ! -x "$engine_py" ]]; then
            echo "Run ./run.sh v04 setup $engine first" >&2
            exit 2
        fi
        exec "$engine_py" -Bu -m "$module" "$@" ;;
    guard) shift; exec python3 -Bu -m tools.v04.guard "$@" ;;
    preview) shift; exec python3 -B tools/preview.py "${1:-8127}" --v04 ;;
    metrics) shift; exec python3 -Bu -m tools.v04.metrics "$@" ;;
    audit) shift; exec python3 -Bu -m tools.v04.audit "$@" ;;
    voice-check) shift; exec python3 -Bu -m tools.v04.voice_check "$@" ;;
esac
if [[ "${1:-}" == run || "${1:-}" == live ]]; then
    case "${2:-}" in
        libero)
            mode="$1"
            shift 2
            for token in "$@"; do
                if [[ "$token" =~ ^(--backend=)?(vllm|sglang)$ ]]; then
                    engine="${BASH_REMATCH[2]}"
                    source tools/v04/engine_env.sh
                    engine_python "$engine"
                fi
            done
            exec bash tools/v04_libero.sh "$mode" "$@" ;;
        robotwin|dojo)
            if [[ " $* " == *" --help "* || " $* " == *" -h "* ]]; then
                exec python3 -Bu -m streamrua.v04 "$@"
            fi
            export STREAMRUA_ORIGINAL_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-__unset__}"
            export STREAMRUA_ORIGINAL_PYTHONPATH="${PYTHONPATH-__unset__}"
            export STREAMRUA_ORIGINAL_LD_LIBRARY_PATH="${LD_LIBRARY_PATH-__unset__}"
            export STREAMRUA_BENCH_HF_PY="${STREAMRUA_BENCH_HF_PY:-$STREAMRUA_HOME/model/bin/python}"
            source "tools/v04_${2}_env.sh"
            exec "$BENCH_PY" -Bu -m streamrua.v04 "$@" ;;
    esac
fi
exec python3 -Bu -m streamrua.v04 "$@"
