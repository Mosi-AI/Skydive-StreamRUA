"""Optional batched 64x64 FP32 DeltaNet solve for the pinned 4090 environment.

The kernel computes (I - L)^(-1) - I for a strictly lower triangular L.
Each column advances one row at a time. Keep multiplication and addition
separate and match the four accumulator ordering in the pinned Torch sum.
Uses the CUDA runtime compiler from the PyTorch wheel. No file is executed
or loaded from a downloaded checkpoint.
"""

from ctypes import (
    CDLL,
    c_char_p,
    c_int,
    c_uint,
    c_size_t,
    c_void_p,
    byref,
    create_string_buffer,
    cast,
)
from pathlib import Path

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

KERNEL = r"""
extern "C" __global__ void solve(float* __restrict__ buf) {
    __shared__ float a[64][64];
    const int col = threadIdx.x;
    float *tile = buf + blockIdx.x * 4096;
    #pragma unroll 8
    for (int row = 0; row < 64; ++row)
        a[row][col] = tile[row * 64 + col];
    __syncthreads();
    #pragma unroll 1
    for(int row = 1; row < 64; ++row) {
        float v = a[row][col];
        if(col < row) {
            float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
            #pragma unroll
            for(int k = 0; k < 64; k+=4) {
                if (k < row)    p0 = __fadd_rn(p0,__fmul_rn(a[row][k],  a[k][col]));
                if (k+1 < row)  p1 = __fadd_rn(p1,__fmul_rn(a[row][k+1],a[k+1][col]));
                if (k+2 < row)  p2 = __fadd_rn(p2,__fmul_rn(a[row][k+2],a[k+2][col]));
                if (k+3 < row)  p3 = __fadd_rn(p3,__fmul_rn(a[row][k+3],a[k+3][col]));
            }
            v = __fadd_rn(v,__fadd_rn(__fadd_rn(__fadd_rn(p0, p1), p2), p3));
        }
        __syncthreads();
        a[row][col] = v;
        __syncthreads();
    }
    #pragma unroll 8
    for (int row = 1; row < 64; ++row)
        tile[row*64 + col] = a[row][col];
}
"""


def check(status):
    if status:
        raise RuntimeError(f"CUDA status {status}")


def compile_code():
    import nvidia.cuda_nvrtc

    rtc = CDLL(str(Path(nvidia.cuda_nvrtc.__file__).parent / "lib/libnvrtc.so.12"))
    prog = c_void_p()
    check(
        rtc.nvrtcCreateProgram(byref(prog), KERNEL.encode(), b"solve.cu", 0, None, None)
    )
    try:
        opts = (c_char_p * 2)(b"--gpu-architecture=sm_89", b"--fmad=false")
        status = rtc.nvrtcCompileProgram(prog, len(opts), opts)
        size = c_size_t()
        if status:
            check(rtc.nvrtcGetProgramLogSize(prog, byref(size)))
            log = create_string_buffer(size.value)
            check(rtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.value.decode())
        check(rtc.nvrtcGetCUBINSize(prog, byref(size)))
        payload = create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(prog, payload))
        return payload
    finally:
        check(rtc.nvrtcDestroyProgram(byref(prog)))


class Solve:
    def __init__(self):
        self.device = torch.cuda.current_device()
        if torch.cuda.get_device_capability(self.device) != (8, 9):
            raise ValueError("Expected Ada GPU")
        self.driver = CDLL("libcuda.so.1")
        self.module = c_void_p()
        self.function = c_void_p()
        # A worker captures this function into long-lived CUDA graphs.
        # Its single CUDA context owns this module until worker shutdown.
        check(self.driver.cuModuleLoadData(byref(self.module), compile_code()))
        check(
            self.driver.cuModuleGetFunction(byref(self.function), self.module, b"solve")
        )
        self.launch = self.driver.cuLaunchKernel
        self.launch.argtypes = [c_void_p] + [c_uint] * 7 + [c_void_p] * 3
        self.launch.restype = c_int

    def __call__(self, x):
        if (
            x.numel() == 0
            or x.device.type != "cuda"
            or x.device.index != self.device
            or x.dtype != torch.float32
            or x.shape[-2:] != (64, 64)
            or not x.is_contiguous()
            or torch.is_grad_enabled()
        ):
            raise ValueError("Expected contiguous FP32 64x64 CUDA blocks in inference")
        ptr = c_void_p(x.data_ptr())
        params = (c_void_p * 1)(cast(byref(ptr), c_void_p))
        stream = torch.cuda.current_stream(x.device).cuda_stream
        check(
            self.launch(
                self.function,
                x.numel() // 4096,
                1,
                1,
                64,
                1,
                1,
                0,
                stream,
                params,
                None,
            )
        )
        return x


class Fused:
    """Specialize Qwen3.5 chunked gated DeltaNet for our padded workspaces.

    Based on the recurrence in Transformers 5.6.2, torch_chunk_gated_delta_rule.
    Only the triangular solve needs a custom kernel. Normalize in the original
    dtype and accumulate the recurrent state in FP32.
    """

    def __init__(self):
        self.solve = Solve()

    def __call__(
        self,
        q,
        k,
        v,
        g,
        beta,
        *,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    ):
        b, n, h, d = q.shape
        if b != 1 or n % 64 or not use_qk_l2norm_in_kernel or d != v.shape[-1]:
            raise ValueError("Unexpected GatedDeltaNet input")
        dtype = q.dtype
        chunks = n // 64

        def blocks(a):
            return a.transpose(1, 2).contiguous().float().view(b, h, chunks, 64, -1)

        key, query = blocks(l2norm(k)), blocks(l2norm(q)) * (d**-0.5)
        rate, value = blocks(beta), blocks(v)
        decay = blocks(g).squeeze(-1).cumsum(-1)
        factors = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp().tril()
        scaled = rate * key
        weights = -((scaled @ key.mT) * factors).tril(diagonal=-1)
        inv = self.solve(weights)
        inv = inv + torch.eye(64, dtype=torch.float32, device=q.device)
        residual = inv @ (value * rate)
        update = inv @ (scaled * decay.exp().unsqueeze(-1))
        state = (
            torch.zeros((b, h, d, d), dtype=torch.float32, device=q.device)
            if initial_state is None
            else initial_state
        )
        result = torch.empty_like(value)
        for j in range(chunks):
            kj, qj, dj = key[:, :, j], query[:, :, j], decay[:, :, j]
            delta = residual[:, :, j] - update[:, :, j] @ state
            local = ((qj @ kj.mT) * factors[:, :, j]) @ delta
            result[:, :, j] = (qj * dj.exp().unsqueeze(-1)) @ state + local
            if j < chunks - 1 or output_final_state:
                end = dj[..., -1:]
                damped = kj * (end - dj).exp().unsqueeze(-1)
                state = state * end.exp().unsqueeze(-1) + damped.mT @ delta
        y = result.reshape(b, h, n, d).transpose(1, 2).contiguous().to(dtype)
        return y, state if output_final_state else None
