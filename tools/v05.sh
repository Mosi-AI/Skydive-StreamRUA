#!/usr/bin/env bash
# Only the explicitly selected adapter is imported. This entry point never sweeps seeds.
set -eu -o pipefail
umask 077
cd "$(dirname "$0")/.."
export V="${V:-$(dirname "$PWD")}" VL="${VL:-$PWD/.local/v05}"
export V05_REGISTRY="${V05_REGISTRY:-$V/runs}"
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  ''|--help|-h)
    echo 'Skydive StreamRUA 0.5'
    echo '  ./run.sh v05 preview [PORT]           Local player on loopback'
    echo '  ./run.sh v05 verify                   Check released media and measured timing'
    echo '  ./run.sh v05 doctor SCENE [--external] Inspect local prerequisites without a trial'
    echo '  ./run.sh v05 budget                   Inspect independent run counters'
    echo '  ./run.sh v05 check KEY                Verify PCM and ASR only'
    echo '  ./run.sh v05 demo KEY                 One full run, one slot per key'
    echo '      [--api-base URL --model NAME]     Optional streaming vision API'
    echo '  KEY can be juice, milk, redirect, team, car or shampoo.'
    echo '  ./run.sh v05 run SCENE [--serial]    Spend one slot, including on failure'
    echo '  ./run.sh v05 run libero --flow       Continuous moving-tray session, one slot'
    echo '  ./run.sh v05 run libero --breakfast  One spoken breakfast task, one slot'
    echo '  ./run.sh v05 audit SCENE DIRECTORY   Verify an existing recording only'
    echo '  SCENE can be libero, twin or dojo. Use the isolated simulation installs.' ;;
  preview)
    shift
    exec python3 -B tools/preview.py --v05 "${1:-8135}" ;;
  budget)
    exec python3 -B -m streamrua.v05 budget ;;
  verify)
    shift
    exec python3 -B -m tools.v05.review "$@" ;;
  check)
    exec python3 -B -m streamrua.v05 "$@" ;;
  demo)
    case "${2:-}" in
      --help|-h) exec python3 -B -m streamrua.v05 "$@" ;;
      juice|milk) source tools/v05/libero/env.sh ;;
      redirect|team) source tools/v05/twin/env.sh ;;
      car|shampoo) source tools/v05/dojo/env.sh ;;
      *) echo 'Choose one of juice, milk, redirect, team, car or shampoo' >&2; exit 2 ;;
    esac
    exec "$V05_SIM_PY" -B -m streamrua.v05 "$@" ;;
  run|audit|doctor)
    case "${2:-}" in
      libero|twin|dojo) source "tools/v05/$2/env.sh" ;;
      *) echo 'Choose exactly one of libero, twin and dojo' >&2; exit 2 ;;
    esac
    if [[ "$1" == doctor ]]; then
        shift
        exec "$V05_SIM_PY" -B -m tools.v05.doctor "$@"
    fi
    exec "$V05_SIM_PY" -B -m streamrua.v05 "$@" ;;
  *) echo 'See ./run.sh v05 --help' >&2; exit 2 ;;
esac
