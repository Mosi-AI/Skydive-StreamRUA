#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
# Preserve the previous v05 command prefix for existing experiment scripts.
if [[ "${1:-}" == v05 ]]; then shift; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
# The standalone decision service owns its GPU and interpreter. The robot
# client below stays CPU-only and communicates with it over loopback.
if [[ "${1:-}" == jev ]]; then
    shift
    export V05_JEV_HOME="${V05_JEV_HOME:-$(dirname "$(pwd -P)")/sage-decision-27b}"
    python="$V05_JEV_HOME/.venv/bin/python"
    if [[ ! -x "$python" ]]; then python=python3; fi
    exec "${V05_JEV_PY:-$python}" -IB tools/v05/jev_server.py "$@"
fi
export CUDA_VISIBLE_DEVICES=""
export V="${V:-$(dirname "$PWD")}" VL="${VL:-$PWD/.local/v05}"
export V05_REGISTRY="${V05_REGISTRY:-$V/runs}"

case "${1:-}" in
    ""|-h|--help)
        cat <<'HELP'
Skydive StreamRUA v0.5
  ./run.sh verify                      Validate task inputs offline
  ./run.sh test [libero|twin]          Host tests or native LIBERO / RoboTwin tests
  ./run.sh setup COMPONENT             speech, tts, jev, mesa, libero, robotwin
  ./run.sh jev                         Serve local Sage decisions on loopback (GPU)
  ./run.sh budget                      List existing runs and remaining slots
  ./run.sh doctor SCENE [--external]   Check local dependencies without a model call
  ./run.sh check KEY                   Decode one task's speech on CPU
  ./run.sh audit SCENE DIR             Check an existing run without a new trial
  ./run.sh demo KEY [--api-base URL --model NAME]
  ./run.sh demo handoff [--commit line|turn] [--monitor active|shadow|off]
                        [--jev active|shadow|off] [--semantic active|shadow|off]
                        [--reply luna|off] [--reply-gate jev|off] [--audio speaker|record]
                        [--luna-fast] [--uncapped]
  ./run.sh run SCENE [--serial | --breakfast | --flow]
  ./run.sh release check [CASE]        Decode recorded inputs offline
  ./run.sh release run CASE            One registered cross-platform trial
  ./run.sh release score CASE DIR      Audit and independently score one sealed trial
  ./run.sh release render CASE DIR     Re-shoot an existing trial without a model
  ./run.sh release edit CASE DIR       Edit a continuous episode with audio and captions
  ./run.sh release angles              Build synchronized browser cameras and a preview
  ./run.sh release film                Conform an offline feature with sample provenance
  ./run.sh release inventory           Verify and index every scored attempt
  ./run.sh release screening           Build a local bilingual film and evidence viewer

SCENE   libero       twin            dojo
KEY     juice milk   redirect team   car shampoo
        handoff (LIBERO only, check handoff tests ASR and TTS offline)
Handoff always uses local Jev for intent. --jev controls early queue release and local vision.
CASE    l1 l2 (LIBERO)   t1 t2 (RoboTwin)   d1 d2 (RoboDojo)
Only demo, run and release run reserve a trial. Failures count.
HELP
        exit 0 ;;
    setup)
        case "${2:-}" in
            speech|voice) exec bash tools/setup_voice.sh ;;
            tts) source tools/setup.sh; setup_tts; exit ;;
            jev) shift 2; exec bash tools/setup_jev.sh "$@" ;;
            mesa) exec bash tools/setup.sh ;;
            libero) exec bash tools/setup_libero.sh ;;
            robotwin) exec bash tools/setup_robotwin.sh ;;
            *) echo 'Choose speech, tts, jev, mesa, libero or robotwin.' >&2; exit 2 ;;
        esac ;;
    verify) exec python3 -B -m tools.verify ;;
    budget|check|test|demo|doctor|audit|run|release) ;;
    *) echo 'See ./run.sh --help' >&2; exit 2 ;;
esac

# Optional, local-only path to a shared installation. Caches stay in this checkout.
if [[ -z "${STREAMRUA_HOME:-}" && -s .local/runtime-root ]]; then
    IFS= read -r STREAMRUA_HOME < .local/runtime-root
fi
export STREAMRUA_HOME="${STREAMRUA_HOME:-$PWD/.local}"
export STREAMRUA_ASR_PY="${STREAMRUA_ASR_PY:-$STREAMRUA_HOME/voice/bin/python}"
export STREAMRUA_ASR_DIR="${STREAMRUA_ASR_DIR:-$STREAMRUA_HOME/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30}"
case "$1" in
    release)
        shift
        V05_SIM_PY=python3
        case "${1:-}/${2:-}" in
            run/l[12]|score/l[12]|render/l[12])
                source tools/v05/libero/env.sh
                if [[ "$1" == render && -n "${MUJOCO_EGL_DEVICE_ID:-}" ]]; then
                    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
                fi ;;
            run/t[12]|score/t[12]|render/t[12]) source tools/v05/twin/env.sh ;;
        esac
        exec "$V05_SIM_PY" -B -m streamrua.v05.release "$@" ;;
    test)
        shift
        if [[ "${1:-}" == twin ]]; then
            shift
            source tools/v05/twin/env.sh
            export TMPDIR="${STREAMRUA_TEST_TMPDIR:-/tmp}"
            exec "$V05_SIM_PY" -B -m pytest -q tests "$@"
        fi
        if [[ "${1:-}" == libero ]]; then
            shift
            source tools/v05/libero/env.sh
            export TMPDIR="${STREAMRUA_TEST_TMPDIR:-/tmp}"
            exec "$V05_SIM_PY" -B -m pytest -q tests "$@"
        fi
        exec python3 -B -m pytest -q tests "$@" ;;
    budget|check) exec python3 -B -m streamrua.v05 "$@" ;;
    demo)
        case "${2:-}" in
            juice|milk|handoff) scene=libero ;;
            redirect|team) scene=twin ;;
            car|shampoo) scene=dojo ;;
            *) exec python3 -B -m streamrua.v05 "$@" ;;
        esac ;;
    run|audit|doctor)
        case "${2:-}" in
            libero|twin|dojo) scene="$2" ;;
            *) exec python3 -B -m streamrua.v05 "$@" ;;
        esac ;;
esac
source "tools/v05/$scene/env.sh"
if [[ "$1" == doctor ]]; then
    shift
    exec "$V05_SIM_PY" -B -m tools.v05.doctor "$@"
fi
exec "$V05_SIM_PY" -B -m streamrua.v05 "$@"
