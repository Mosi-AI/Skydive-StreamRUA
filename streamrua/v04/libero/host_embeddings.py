"""Move the untied Qwen3.5 input table off the GPU without quantizing weights.

The language head stays on the GPU. One generated integer already reaches the
host on every greedy decode step. Use that exact ID for a synchronous row copy
before the next graph replay. All prefills and fallback calls use normal lookup.
"""

from __future__ import annotations

import torch
from torch import nn

from ...decode import Decoder, _Step


class HostInput(nn.Module):
    def __init__(self, original):
        super().__init__()
        if not isinstance(original, nn.Embedding) or original.max_norm is not None:
            raise ValueError("Expected an ordinary frozen input embedding")
        self.weight = original.weight.detach().to(device="cpu")
        self.padding_idx = original.padding_idx
        self.num_embeddings, self.embedding_dim = self.weight.shape
        self.row = original.weight.new_empty(1, 1, self.embedding_dim)
        self.slot = None
        self.loaded = False
        self.staged_rows = 0
        self.dynamic_rows = 0

    def stage(self, slot, token):
        if not 0 <= token < self.num_embeddings:
            raise IndexError("Generated token outside the vocabulary")
        # Weight dtype is unchanged. The copy completes on the current stream
        # before replay reads the fixed CUDA address, including during warmup.
        self.row[0, 0].copy_(self.weight[token])
        self.slot = slot
        self.loaded = True
        self.staged_rows += 1

    def forward(self, input_ids):
        # Only this exact static decoder tensor can consume the staged row.
        # A one-token prefill or dynamic fallback is a different tensor.
        if input_ids is self.slot and self.loaded:
            return self.row
        if input_ids.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Unexpected embedding source during graph capture")
        self.dynamic_rows += input_ids.numel()
        return nn.functional.embedding(
            input_ids.cpu(), self.weight, self.padding_idx
        ).to(input_ids.device)


class HostStep(_Step):
    def __init__(self, model, capacity):
        super().__init__(model, capacity)
        self.embedding = model.get_input_embeddings()
        if not isinstance(self.embedding, HostInput):
            raise TypeError("Expected a host input table")

    def seed(self, prefill, length, token):
        super().seed(prefill, length, token)
        self.embedding.stage(self.token, token)

    def next_token(self):
        token = super().next_token()
        self.embedding.stage(self.token, token)
        return token


class HostDecoder(Decoder):
    """The standard static decoder with an explicit token-embedding input slot."""

    def __init__(self, model, *, graph=True, capacity=16384):
        super().__init__(model, graph=graph, capacity=capacity)
        original = model.get_input_embeddings()
        if original.weight.data_ptr() == model.lm_head.weight.data_ptr():
            raise ValueError("Input embeddings are tied to the output head")
        self.embedding = HostInput(original)
        model.set_input_embeddings(self.embedding)
        if model.get_input_embeddings() is not self.embedding:
            raise ValueError("Failed to install input embedding table")

    def _start(self, prefill, length, token, needed):
        if needed > self.capacity:
            self.step = None
            self.capacity = ((needed + 255) // 256) * 256
        if self.step is None:
            self.step = HostStep(self.model, self.capacity)
            if self.graph:
                self.step.capture(prefill, length, token)
        self.step.seed(prefill, length, token)
