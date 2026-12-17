#!/usr/bin/env bash
# Small, dependency-free preview plus the simulation entry points.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
case "${1:-}" in
    preview) shift; exec python3 -B tools/preview.py "$@" ;;
    verify) shift; exec python3 -B tools/check_release.py "$@" ;;
    setup)
        shift; exec bash tools/setup.sh "$@" ;;
    v04) shift; exec bash tools/v04.sh "$@" ;;
    v05) shift; exec bash tools/v05.sh "$@" ;;
    ""|-h|--help)
        echo 'Skydive StreamRUA   ·   v0.5'
        echo '  ./run.sh v05 --help       Interactive simulations, audits and preview'
        echo '  ./run.sh preview [PORT]   Open the seven films locally'
        echo '  ./run.sh verify           Check media, traces and paired timings'
        echo '  ./run.sh setup [model|sim]  Prepare both environments or just one'
        echo '  ./run.sh v04 --help       Simulation and model commands' ;;
    *) echo 'See ./run.sh --help' >&2; exit 2 ;;
esac
