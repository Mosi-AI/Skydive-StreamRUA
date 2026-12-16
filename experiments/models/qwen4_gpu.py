"""Accelerated Qwen4-MoE inference for the pinned, single-request 4090 layout.

The text decoder uses one CUDA graph per ten-layer partition. Every graph has
its own private recurrent and attention state. Token IDs still pass through the
upstream CPU-backed n-gram embedding. Grouped expert GEMMs and the independent
image-patch projection change BF16 reduction order. Compare greedy choices and
programs, without assuming bitwise equal hidden activations or logits.
"""

from contextlib import contextmanager
from copy import copy, deepcopy
from types import MethodType

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped(
    x,
    weight,
    out,
    ends,
    n: tl.constexpr,
    k: tl.constexpr,
    m_tile: tl.constexpr,
    n_tile: tl.constexpr,
    k_tile: tl.constexpr,
):
    # Pad the launch grid by one tile per expert. Consecutive experts may
    # occupy parts of the same row tile. Each program writes only its rows.
    tile = tl.program_id(1)
    expert = tl.arange(0, 256)
    boundaries = tl.load(ends + expert)
    group = tl.sum(((boundaries // m_tile + expert) < tile).to(tl.int32), axis=0)
    if group >= 256:
        return
    start = tl.load(ends + group - 1, mask=group > 0, other=0)
    stop = tl.load(ends + group)
    base = (tile - group) * m_tile
    if base >= stop or base + m_tile <= start:
        return
    rows = base + tl.arange(0, m_tile)
    valid = (rows >= start) & (rows < stop)
    cols = tl.program_id(0) * n_tile + tl.arange(0, n_tile)
    acc = tl.full((m_tile, n_tile), 0, tl.float32)
    for chunk in range(0, k, k_tile):
        inner = chunk + tl.arange(0, k_tile)
        inputs = tl.load(
            x + rows[:, None] * k + inner[None, :], mask=valid[:, None], other=0
        )
        weights = tl.load(weight + group * n * k + cols[:, None] * k + inner[None, :])
        acc = tl.dot(inputs, tl.trans(weights), acc)
    tl.store(out + rows[:, None] * n + cols[None, :], acc, mask=valid[:, None])


@triton.jit
def _single(
    x,
    weight,
    out,
    ids,
    shared: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    n_tile: tl.constexpr,
):
    # Index only the eight routed experts. No 3-D gather of projection weights.
    p = tl.program_id(1)
    group = tl.load(ids + p).to(tl.int32)
    cols = tl.program_id(0) * n_tile + tl.arange(0, n_tile)
    inner = tl.arange(0, k)
    inputs = tl.load(x + (0 if shared else p * k) + inner)
    weights = tl.load(weight + group * n * k + cols[:, None] * k + inner[None, :])
    acc = tl.sum(inputs[None, :].to(tl.float32) * weights.to(tl.float32), axis=1)
    tl.store(out + p * n + cols, acc)


def _mm(x, weight, ends):
    _, n, k = weight.shape
    result = x.new_empty(x.shape[0], n)
    grid = (n // 128, triton.cdiv(x.shape[0], 32) + 256)
    _grouped[grid](
        x.contiguous(),
        weight,
        result,
        ends,
        n,
        k,
        32,
        128,
        64,
        num_warps=4,
        num_stages=3,
    )
    return result


def _mv(x, weight, ids):
    _, n, k = weight.shape
    result = x.new_empty(ids.numel(), n)
    tile = 4 if k == 2048 else 8
    grid = (n // tile, ids.numel())
    _single[grid](
        x.contiguous(), weight, result, ids, x.shape[0] == 1, n, k, tile, num_warps=4
    )
    return result


def _experts(module, hidden_states, top_k_index, top_k_weights):
    count, active = top_k_index.shape
    with torch.cuda.device(hidden_states.device):
        if count == 1:
            ids = top_k_index.contiguous()
            gates = _mv(hidden_states, module.gate_up_proj, ids)
            rows = _mv(module._apply_gate(gates), module.down_proj, ids)
        else:
            routed, perm = torch.sort(top_k_index.reshape(-1))
            histogram = torch.histc(routed.int(), bins=256, min=0, max=255)
            ends = torch.cumsum(histogram, 0, dtype=torch.int32)
            gates = _mm(hidden_states[perm // active], module.gate_up_proj, ends)
            values = _mm(module._apply_gate(gates), module.down_proj, ends)
            rows = torch.empty_like(values)
            rows[perm] = values
    return (
        (rows.view(count, active, -1) * top_k_weights.unsqueeze(-1))
        .sum(1)
        .to(hidden_states.dtype)
    )


def _project(patch, hidden_states):
    # The processor already made non-overlapping 2 x 16 x 16 RGB patches.
    # A convolution with the entire patch as kernel and stride has one row
    # of output per patch. Use the original weights and bias in that order.
    weight = patch.proj.weight.flatten(1)
    x = hidden_states.reshape(-1, weight.shape[-1]).to(weight)
    return torch.nn.functional.linear(x, weight, patch.proj.bias)


@contextmanager
def _temporary_forwards(overrides):
    """Change only this idle worker's modules for the duration of capture."""
    previous = {}
    try:
        for module, forward in overrides:
            previous[module] = module.__dict__.get("forward")
            module.forward = forward
        yield
    finally:
        for module, forward in previous.items():
            if forward is None:
                del module.forward
            else:
                module.forward = forward


class _Partition:
    """Decode one unpadded token on ten consecutive, resident decoder layers."""

    def __init__(self, model, device, cache, length, rope, capacity):
        self.device = torch.device("cuda", device)
        self.model = model
        self.net = model.model.language_model
        self.indices = range(10 * device, 10 * device + 10)
        self.cache = copy(cache)
        self.cache.layers = [None] * 40
        self.cache.update = self.update
        self.hidden = torch.zeros(1, 1, 8192, device=self.device, dtype=torch.bfloat16)
        self.position = torch.empty(1, dtype=torch.long, device=self.device)
        self.rope = tuple(t.to(self.device) for t in rope)
        self.slots = torch.arange(capacity, device=self.device).view(1, 1, -1)
        self.kv = {}
        self.linear = []
        overrides = []
        for i in self.indices:
            source = cache.layers[i]
            if hasattr(source, "keys"):
                self.kv[i] = tuple(
                    t.new_empty((1, t.shape[1], capacity, t.shape[3]))
                    for t in (source.keys, source.values)
                )
                overrides.append((self.net.layers[i].self_attn.indexer, self._visible))
            else:
                self.cache.layers[i] = deepcopy(source)
                self.linear.append(i)
        if device == 0:
            self.ple = self.hidden.new_zeros((1, 1, 2048))
            overrides.append((self.net.layers[1].ple.ple_embedding, self._embedding))
        with torch.cuda.device(self.device), _temporary_forwards(overrides):
            current = torch.cuda.current_stream(self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self.seed(cache, length)
                for _ in range(2):
                    self._forward()
                self.seed(cache, length)
            current.wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self._forward()

    def seed(self, cache, length):
        """Discard all state from warmup, the last request or an aborted decode."""
        self.position.fill_(length)
        for i, pair in self.kv.items():
            src = cache.layers[i]
            for dest, data in zip(pair, (src.keys, src.values), strict=True):
                dest[:, :, length:].zero_()
                dest[:, :, :length].copy_(data)
        for i in self.linear:
            src = cache.layers[i]
            dest = self.cache.layers[i]
            for label in ("conv_states", "recurrent_states"):
                for state, tensor in getattr(src, label).items():
                    if tensor is not None:
                        getattr(dest, label)[state].copy_(tensor)
            dest.cumulative_length_linear.copy_(src.cumulative_length_linear)

    def update(self, key, value, layer_idx, *args, **kwargs):
        k, v = self.kv[layer_idx]
        k.index_copy_(2, self.position, key)
        v.index_copy_(2, self.position, value)
        return k, v

    def _visible(self, *args, **kwargs):
        return self.selection

    def _embedding(self, *args, **kwargs):
        return self.ple

    def _forward(self):
        x = self.hidden
        position = tuple(t.index_select(1, self.position) for t in self.rope)
        # The entire decode is shorter than the indexer's token budget. Every
        # previous token, including the tail, is visible to this one query.
        # Padded future slots use the stock indexer's sentinel.
        self.selection = torch.where(self.slots <= self.position, self.slots, -1)
        for i in self.indices:
            # Bypass Route's transfer hook. All inputs already live on this GPU.
            x = self.net.layers[i].forward(
                x, position_embeddings=position, cache=self.cache
            )
        if self.device.index == 3:
            x = self.model.lm_head(self.net.hyper_connection_mixer(x)).argmax(dim=-1)
        self.position.add_(1)
        return x

    def run(self, x):
        self.hidden.copy_(x)
        self.graph.replay()
        return self.output


class Decode:
    """One reusable decode workspace per worker. Only text prompts are eligible."""

    capacity = 1024

    def __init__(self, model):
        self.model = model
        self.net = model.model.language_model
        self.partitions = None

    def seed(self, cache, length):
        if self.partitions is None:
            positions = torch.arange(self.capacity, device=self.model.device)[None]
            rope = self.net.rotary_emb(self.net.embed_tokens.weight, positions)
            self.partitions = [
                _Partition(self.model, i, cache, length, rope, self.capacity)
                for i in range(4)
            ]
        for p in self.partitions:
            p.seed(cache, length)

    def next(self, token, cache):
        x = self.net.embed_tokens(token).repeat(1, 1, 4)
        # The n-gram lookup is CPU-backed. Its mutable token history lives in
        # state 2 of the request-local prefill cache. Only the selected embedding
        # is copied to the graph. PLE's convolution state 1 lives in the graph.
        feature = self.net.layers[1].ple.ple_embedding(token, cache)
        self.partitions[0].ple.copy_(feature)
        for p in self.partitions:
            x = p.run(x)
        return x


def install(model):
    """Only the separately pinned GPU checkpoint can use these fixed shapes."""
    net = model.model.language_model
    text = net.config
    patch = model.model.visual.patch_embed
    if not (
        len(net.layers) == 40
        and tuple(text.ple_layer_ids) == (2,)
        and text.hidden_size == 2048
        and text.hc_count == 4
        and text.indexer_budget >= Decode.capacity
        and text._attn_implementation == "sdpa"
        and text.num_experts_per_tok == 8
        and patch.proj.kernel_size == patch.proj.stride == (2, 16, 16)
        and patch.proj.padding == (0, 0, 0)
        and patch.proj.dilation == (1, 1, 1)
        and patch.proj.groups == 1
        and model.device == torch.device("cuda:0")
        and not model.training
    ):
        raise RuntimeError("Unexpected GPU model configuration")
    for layer in net.layers:
        e = layer.mlp.experts
        if (
            e.gate_up_proj.shape != (256, 1024, 2048)
            or e.down_proj.shape != (256, 2048, 512)
            or any(
                w.dtype != torch.bfloat16 or not w.is_contiguous()
                for w in (e.gate_up_proj, e.down_proj)
            )
            or e._is_expert_parallel
            or e.has_bias
            or e.is_transposed
        ):
            raise RuntimeError("Unexpected expert shape or routing")
        e.forward = MethodType(_experts, e)
    patch.forward = MethodType(_project, patch)
    model.arm_decoder.graph = Decode(model)
