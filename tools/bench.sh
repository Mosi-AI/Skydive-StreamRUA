#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
case "${1:-}" in
    isaac-check) shift; exec python3 -B tools/bench_isaac_check.py "$@" ;;
    models) shift; exec python3 -B -m streamrua.bench.weights "$@" ;;
    view) shift; exec python3 -B tools/bench_view.py "$@" ;;
    verify)
        # A frozen-image probe needs the same Pillow overlay and NumPy as the client.
        # Ordinary episode checks still work in a bare Python installation.
        client="${ROBODOJO_HOME:-$HOME/local/streamrua/robodojo}/venv/bin/python"
        if [[ -x "$client" && -f "${2:-}/q01/events.json" ]]; then
            exec "$client" -Bu -m streamrua.bench "$@"
        fi
        ;;
    setup)
        case "${2:-}" in
            libero)
                shift 2
                if [[ -z "${STREAMRUA_LIBERO_HOME:-}" && ! -x "${STREAMRUA_HOME:-$PWD/.local}/sim/bin/python" && ! -x "$HOME/local/streamrua/clean/sim/bin/python" ]]; then
                    tools/setup.sh sim
                fi
                exec bash tools/setup_libero.sh "$@" ;;
            robotwin|robodojo) setup="tools/setup_$2.sh"; shift 2; exec bash "$setup" "$@" ;;
            hf) shift 2; exec bash tools/setup_bench_hf.sh "$@" ;;
            *) echo 'Usage  ./run.sh bench setup {libero|robotwin|robodojo|hf}' >&2; exit 2 ;;
        esac ;;
    run|demo|live|replay|probe)
        case "${2:-}" in
            libero|robotwin|robodojo)
                export STREAMRUA_ORIGINAL_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-__unset__}"
                export STREAMRUA_ORIGINAL_PYTHONPATH="${PYTHONPATH-__unset__}"
                export STREAMRUA_ORIGINAL_LD_LIBRARY_PATH="${LD_LIBRARY_PATH-__unset__}"
                if [[ -z "${STREAMRUA_BENCH_HF_PY:-}" ]]; then
                    home="${STREAMRUA_HOME:-$PWD/.local}"
                    [[ -x "$home/model/bin/python" ]] || home="$HOME/local/streamrua/clean"
                    export STREAMRUA_BENCH_HF_PY="$home/model/bin/python"
                fi
                source "tools/${2}_env.sh"
                exec "$BENCH_PY" -Bu -m streamrua.bench "$@"
                ;;
        esac ;;
esac
exec python3 -Bu -m streamrua.bench "$@"
