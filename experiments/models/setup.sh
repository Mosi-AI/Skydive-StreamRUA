#!/usr/bin/env bash
# Isolate Qwen4 from the reference Qwen3.5 Transformers version.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
source tools/env.sh
export UV_CACHE_DIR="${UV_CACHE_DIR:-$STREAMRUA_HOME/uv}"
export UV_PYTHON_INSTALL_DIR="$STREAMRUA_HOME/python" UV_CONCURRENT_DOWNLOADS=2 UV_HTTP_TIMEOUT=300
target="$STREAMRUA_HOME/q4"
mkdir -p "$STREAMRUA_HOME"
if [[ ! -x "$target/bin/python" ]]; then
    uv python install --no-bin 3.11.18
    uv venv --python 3.11.18 --managed-python "$target"
fi
"$target/bin/python" -B -c 'import sys; assert sys.version_info[:3] == (3, 11, 18)'
uv pip install --python "$target/bin/python" --index-url "${STREAMRUA_PYPI:-https://pypi.org/simple}" -r experiments/models/qwen4-requirements.txt
uv pip check --python "$target/bin/python"
CUDA_VISIBLE_DEVICES= "$target/bin/python" -B - <<'PY'
import accelerate
import torch
import transformers
from transformers import Qwen4MoeForConditionalGeneration
print("Qwen4",transformers.__version__,"Torch",torch.__version__,"Accelerate",accelerate.__version__)
PY
