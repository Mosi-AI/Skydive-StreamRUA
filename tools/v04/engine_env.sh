# Source only from a v0.4 process. Do not install into the historical model venv.
export STREAMRUA_VLLM_PY="${STREAMRUA_VLLM_PY:-$STREAMRUA_HOME/vllm/bin/python}"
export STREAMRUA_SGLANG_PY="${STREAMRUA_SGLANG_PY:-$STREAMRUA_HOME/sglang/bin/python}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$STREAMRUA_HOME/cache}"
export HF_HOME="${HF_HOME:-$STREAMRUA_HOME/cache/hf}" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$STREAMRUA_HOME/cache/vllm}"
export VLLM_CONFIG_ROOT="${VLLM_CONFIG_ROOT:-$STREAMRUA_HOME/config/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$STREAMRUA_HOME/cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$STREAMRUA_HOME/cache/inductor}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$STREAMRUA_HOME/cache/torch-extensions}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$STREAMRUA_HOME/cache/flashinfer}"
export TVM_FFI_CACHE_DIR="${TVM_FFI_CACHE_DIR:-$STREAMRUA_HOME/cache/tvm}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$STREAMRUA_HOME/cache/cuda}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_HOST_IP=127.0.0.1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=2
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo TORCHINDUCTOR_COMPILE_THREADS=2
export TOKENIZERS_PARALLELISM=false SGLANG_DISABLE_CUDA_GRAPH_PADDING=1
if [[ -d "$STREAMRUA_HOME/v04-libs" ]]; then
    export LD_LIBRARY_PATH="$STREAMRUA_HOME/v04-libs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
engine_python() {
    local engine_home
    case "$1" in
        sglang) engine_py="$STREAMRUA_SGLANG_PY" ;;
        vllm) engine_py="$STREAMRUA_VLLM_PY" ;;
        transformers)
            engine_py="${STREAMRUA_GATEWAY_PY:-$STREAMRUA_HOME/gateway/bin/python}"
            export STREAMRUA_MODEL_PY="${STREAMRUA_MODEL_PY:-$STREAMRUA_HOME/model/bin/python}"
            if [[ ! -x "$engine_py" || ! -x "$STREAMRUA_MODEL_PY" ]]; then
                echo 'Prepare ./run.sh setup model and ./run.sh v04 setup gateway first' >&2
                exit 2
            fi ;;
        *) echo 'Expected vllm, sglang or transformers' >&2; exit 2 ;;
    esac
    export PATH="${engine_py%/*}:$PATH"
    if [[ "$1" == sglang ]]; then
        # The simulator and engine may have separate private installations.
        # Resolve the venv directory, not its symlink to the Python interpreter.
        if [[ -x "$engine_py" ]]; then
            engine_home=$(cd "$(dirname "$engine_py")/../.." && pwd -P)
            if [[ -x "$engine_home/cuda/bin/nvcc" ]]; then
                export CUDA_HOME="${CUDA_HOME:-$engine_home/cuda}"
            fi
            if [[ "$engine_home" != "$STREAMRUA_HOME" && -d "$engine_home/v04-libs" ]]; then
                export LD_LIBRARY_PATH="$engine_home/v04-libs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            fi
        fi
        if [[ -z "${CUDA_HOME:-}" && -x "$STREAMRUA_HOME/cuda/bin/nvcc" ]]; then
            export CUDA_HOME="$STREAMRUA_HOME/cuda"
        fi
        if [[ -n "${CUDA_HOME:-}" ]]; then
            export PATH="$CUDA_HOME/bin:$PATH"
            export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
    fi
}
