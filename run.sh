#!/usr/bin/env bash
# Small, dependency-free preview plus the simulation entry points.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
case "${1:-}" in
    replay)
        shift
        if (( $# == 0 )); then set -- 8145; fi
        exec python3 -B tools/preview.py --v05 "$@" ;;
    demo|doctor|check|audit) exec bash tools/v05.sh "$@" ;;
    budget) shift; exec bash tools/v05.sh budget --demos "$@" ;;
    live|serve|models|guard|voice-check) exec bash tools/v04.sh "$@" ;;
    preview) shift; exec python3 -B tools/preview.py "$@" ;;
    verify)
        shift
        python3 -B tools/check_release.py "$@"
        exec python3 -B -m tools.v05.verify_gallery ;;
    setup)
        case "${2:-}" in
            speech) shift 2; exec bash tools/v04.sh setup voice "$@" ;;
            libero|robotwin|vllm|sglang|flash|gateway) exec bash tools/v04.sh "$@" ;;
        esac
        shift; exec bash tools/setup.sh "$@" ;;
    v04) shift; exec bash tools/v04.sh "$@" ;;
    v05) shift; exec bash tools/v05.sh "$@" ;;
    ""|-h|--help)
        echo 'Skydive StreamRUA   ·   v0.5'
        echo '  ./run.sh replay [PORT]    Interactive playback on loopback (default 8145)'
        echo '  ./run.sh demo KEY         Launch one simulation with recorded speech'
        echo '  ./run.sh check KEY        Check input audio and decode speech on CPU'
        echo '  ./run.sh doctor SCENE     Check libero, twin or dojo without a run'
        echo '  ./run.sh budget           Check which recordings exist'
        echo '  ./run.sh audit SCENE DIR  Audit one saved recording'
        echo '  ./run.sh live BENCH       Microphone or text with libero, robotwin or dojo'
        echo '  ./run.sh serve --help     Start a local model service'
        echo '  ./run.sh preview [PORT]   Explore the serial and streaming measurements'
        echo '  ./run.sh verify           Check media, traces and paired timings'
        echo '  ./run.sh setup COMPONENT  speech, robotwin, libero, sim, model, vllm or sglang'
        echo '  ./run.sh v05 --help       Additional simulation commands'
        echo '  ./run.sh v04 --help       Model deployment and live control' ;;
    *) echo 'See ./run.sh --help' >&2; exit 2 ;;
esac
