#!/usr/bin/env bash
# Keep the dense and Qwen4 Python environments separate from the simulators.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
    echo 'Usage  ./run.sh bench setup hf [--check] [--dense-only]'
    echo 'Reuse or install the pinned HF runtimes. No model weights are downloaded.'
    echo '  --check       Inspect installed runtimes only.'
    echo '  --dense-only  Skip the isolated Qwen4 35B runtime.'
}
check=0
dense_only=0
for option in "$@"; do
    case "$option" in
        --check) check=1 ;;
        --dense-only) dense_only=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root="${STREAMRUA_HOME:-$PWD/.local}"

prepare_runtime() {
    local name="$1" variable="$2" fallback="$3" lock="$4"
    shift 4
    local python="${!variable:-$root/$name/bin/python}"
    if [[ -z "${!variable:-}" && ! -x "$python" && -x "$fallback" ]]; then
        python="$fallback"
    fi
    if [[ ! -x "$python" ]]; then
        if (( check )) || [[ -n "${!variable:-}" || -e "$root/$name" || -L "$root/$name" ]]; then
            echo "Missing executable $python. Set $variable to a working Python." >&2
            return 1
        fi
        command -v uv >/dev/null || { echo "Install uv to create $python" >&2; return 1; }
        STREAMRUA_HOME="$root" bash "$@"
    fi

    "$python" -B - "$name" "$lock" <<'PY'
import sys
from importlib.metadata import version
from pathlib import Path
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename
from PIL import features

name, lock = sys.argv[1:]
for line in Path(lock).read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    req = Requirement(line)
    actual = version(req.name)
    if req.url:
        wheel = unquote(Path(urlsplit(req.url).path).name)
        matches = actual == str(parse_wheel_filename(wheel)[1])
    else:
        matches = actual in req.specifier
    if not matches:
        raise SystemExit(f"{sys.executable} has {req.name} {actual}. Expected {line} from {lock}.")
if not features.check("webp"):
    raise SystemExit(f"{sys.executable} needs WebP support in Pillow")
import accelerate
import safetensors
import torch
import transformers

if name == "q4":
    import tiktoken
    from transformers import Qwen2VLImageProcessor, Qwen4MoeForConditionalGeneration
    from experiments.models.moe import Decoder
else:
    from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3_5ForConditionalGeneration
from streamrua.bench.hf import HF
print(f"{name} {sys.executable}  torch {torch.__version__}  transformers {transformers.__version__}"
      f"  safetensors {safetensors.__version__}  accelerate {accelerate.__version__}")
PY
    printf 'export %s=%q\n' "$variable" "$python"
}

prepare_runtime model STREAMRUA_BENCH_HF_PY "$HOME/local/streamrua/clean/model/bin/python" \
    requirements/model.txt tools/setup.sh model
if (( ! dense_only )); then
    prepare_runtime q4 STREAMRUA_BENCH_Q4_PY "$HOME/local/streamrua/options/q4/bin/python" \
        experiments/models/qwen4-requirements.txt experiments/models/setup.sh
fi
echo 'List checkpoints with ./run.sh bench models available'
