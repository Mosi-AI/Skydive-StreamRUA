"""Prompt lookup with greedy, causal verification by the same motion model.

A proposal can only copy a continuation found in this request's token history.
It cannot supply an action. Each emitted token is the unconstrained argmax of
Fast-RUA. Rollback selects the convolution and recurrent state immediately
after the last accepted input. Rejected KV slots are masked until overwritten.

This adapter targets the pinned Qwen3.5 layout in Transformers 5.6.2 only.
"""

from __future__ import annotations
from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.cache_utils import StaticLayer

if __package__:
    from .decode import Decoder, _Step
else:
    from decode import Decoder, _Step


def propose(history, count):
    """Longest repeated suffix, preferring the most recent occurrence."""
    for size in range(min(12, len(history) - 1), 0, -1):
        target = history[-size:]
        for start in range(len(history) - size - 1, -1, -1):
            if history[start] == target[0] and history[start : start + size] == target:
                return history[start + size : start + size + count]
    return []


def confirmed(draft, predictions):
    """Accept up to and including the first correction by the verifier."""
    if len(predictions) <= len(draft):
        raise ValueError("Missing verifier output")
    for i, proposed in enumerate(draft):
        if predictions[i] != proposed:
            return predictions[: i + 1]
    return predictions[: len(draft) + 1]


class _History:
    def __init__(self, layer, cache):
        self.layer = layer
        self.cache = cache
        self.conv = cache.conv_states.clone()
        self.states = []

    def convolve(self, x, weight, bias, activation, **unused):
        # Use the stock single-token convolution with a longer time axis.
        # Keep a view for each possible accepted prefix.
        self.inputs = torch.cat((self.conv[..., 1:], x), dim=-1)
        return self.layer.causal_conv1d_update(x, self.conv, weight, bias, activation)

    def advance(self, q, k, v, g, beta, **unused):
        # A multi-token prefill would discard the existing recurrent state.
        # Advance in order with the same cache dtype conversion at each step.
        current = self.cache.recurrent_states
        out = []
        for i in range(q.shape[1]):
            y, state = self.layer.recurrent_gated_delta_rule(
                *(x[:, i : i + 1] for x in (q, k, v, g, beta)),
                initial_state=current,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            current = state.to(current.dtype)
            self.states.append(current)
            out.append(y)
        return torch.cat(out, dim=1), current

    def accept(self, n):
        span = self.cache.conv_states.shape[-1]
        self.cache.conv_states.copy_(self.inputs[..., n - 1 : n - 1 + span])
        self.cache.recurrent_states.copy_(self.states[n - 1])


@contextmanager
def _verify(layers, cache, states):
    originals = []
    states.clear()
    try:
        for layer in layers:
            if not hasattr(layer, "linear_attn"):
                continue
            mod = layer.linear_attn
            history = _History(mod, cache.layers[mod.layer_idx])
            states.append(history)
            originals.append((mod, mod.causal_conv1d_fn, mod.chunk_gated_delta_rule))
            mod.causal_conv1d_fn = history.convolve
            mod.chunk_gated_delta_rule = history.advance
        yield
    finally:
        for mod, conv, rule in originals:
            mod.causal_conv1d_fn = conv
            mod.chunk_gated_delta_rule = rule


class _Block(_Step):
    def __init__(self, model, capacity, width):
        super().__init__(model, capacity)
        self.width = width
        self.inputs = self.token.new_zeros((1, width))
        self.output = self.inputs.new_empty(width)
        self.offsets = torch.arange(width, device=self.device)
        self.slots = torch.arange(capacity, device=self.device)
        self.states = []

    def request(self, prompt, token):
        self.history = prompt + [token]
        self.pending = []
        self.stats = dict(
            width=self.width, blocks=0, proposed=0, matched=0, confirmed=0
        )

    def forward(self):
        language = self.model.model.language_model
        # At position j a verifier can read the full prompt, the previous
        # accepted tokens, and block inputs through j. Never a future draft.
        for entry in self.cache.layers:
            if isinstance(entry, StaticLayer):
                entry.cumulative_length.copy_(self.index)
        future = self.slots[None, :] > (self.index + self.offsets)[:, None]
        mask = self.mask.new_zeros((1, 1, self.width, len(self.slots)))
        mask.masked_fill_(future, float("-inf"))
        with _verify(language.layers, self.cache, self.states):
            result = language(
                input_ids=self.inputs,
                attention_mask=mask,
                position_ids=self.positions + self.offsets,
                past_key_values=self.cache,
                use_cache=True,
            )
        self.output.copy_(self.model.lm_head(result.last_hidden_state)[0].argmax(-1))

    def next_token(self):
        if self.pending:
            return self.pending.pop(0)
        draft = propose(self.history, self.width - 1)
        block = [self.history[-1], *draft] + [0] * (self.width - 1 - len(draft))
        self.inputs.copy_(torch.tensor(block, dtype=torch.long))
        if self.graph is not None:
            self.graph.replay()
        elif self.device.type == "cpu":
            with sdpa_kernel(SDPBackend.MATH):
                self.forward()
        else:
            self.forward()
        verified = confirmed(draft, self.output.tolist())
        # n accepted predictions consume the known input plus n-1 matching
        # draft tokens. The last verified prediction starts the next block.
        n = len(verified)
        for state in self.states:
            state.accept(n)
        self.index.add_(n)
        self.positions.add_(n)
        self.stats["blocks"] += 1
        self.stats["proposed"] += len(draft)
        self.stats["matched"] += n - 1
        self.stats["confirmed"] += n
        self.history.extend(verified)
        self.pending = verified[1:]
        return verified[0]


class LookupDecoder(Decoder):
    def __init__(self, model, width=6, **options):
        super().__init__(model, **options)
        if type(width) is not int or not 2 <= width <= 8:
            raise ValueError("Expected a verifier width from 2 to 8")
        self.width = width
        self.request_tokens = None

    def _start(self, prefill, length, token, needed):
        needed += self.width - 1
        if needed > self.capacity:
            self.step = None
            self.capacity = ((needed + 255) // 256) * 256
        if self.step is None:
            self.step = _Block(self.model, self.capacity, self.width)
            if self.graph:
                self.step.capture(prefill, length, token)
        self.step.seed(prefill, length, token)
        self.step.request(self.request_tokens, token)

    @torch.inference_mode()
    def generate(self, batch, *args, **kwargs):
        self.request_tokens = batch["input_ids"][0].tolist()
        try:
            result = super().generate(batch, *args, **kwargs)
            if self.step is not None and result["backend"] in ("static", "cuda_graph"):
                result["lookup"] = dict(self.step.stats)
            return result
        finally:
            self.request_tokens = None
            if self.step is not None:
                self.step.history = []
                self.step.pending = []
