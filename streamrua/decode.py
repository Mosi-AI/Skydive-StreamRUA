"""Greedy decoding for the pinned Transformers Qwen3.5 hybrid.

Each worker has one Decoder. All mutable token state starts afresh on every
request. Text-only callers may share the exact immutable system prefix.
"""

from __future__ import annotations

from time import monotonic_ns

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.cache_utils import StaticCache, StaticLayer


class _Step:
    """Device-resident, fixed-shape inputs and state for one text token."""

    def __init__(self, model, capacity):
        self.model = model
        self.device = model.device
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.token = torch.empty((1, 1), dtype=torch.long, device=self.device)
        self.index = self.token.new_empty(1)
        self.positions = self.token.new_empty((3, 1, 1))
        self.mask = torch.empty(
            (1, 1, 1, capacity), dtype=model.dtype, device=self.device
        )
        self.graph = None

    def seed(self, prefill, length, token):
        """Overwrite the entire previous request, including unused KV tails."""
        for dest, src in zip(
            self.cache.layers, prefill.past_key_values.layers, strict=True
        ):
            if isinstance(dest, StaticLayer):
                if not dest.is_initialized:
                    dest.lazy_initialization(src.keys, src.values)
                for buf, data in ((dest.keys, src.keys), (dest.values, src.values)):
                    buf[:, :, :length].copy_(data)
                    buf[:, :, length:].zero_()
                dest.cumulative_length.fill_(length)
            else:
                # The linear layers cache a rolling convolution and a recurrent matrix.
                dest.has_previous_state = False
                dest.update_conv_state(src.conv_states)
                dest.update_recurrent_state(src.recurrent_states)

        self.token.fill_(token)
        self.index.fill_(length)
        # Physical KV slots count all visual tokens. Text RoPE starts at the
        # compressed multimodal offset returned by this particular prefill.
        self.positions.fill_(length)
        if prefill.rope_deltas is not None:
            self.positions.add_(prefill.rope_deltas)
        self.mask.fill_(float("-inf"))
        self.mask[..., :length].zero_()

    def forward(self):
        # The 4-D mask bypasses the dynamic mask builder. For a single new
        # query all cached keys plus the current slot are visible.
        self.mask.index_fill_(3, self.index, 0.0)
        output = self.model.model.language_model(
            input_ids=self.token,
            attention_mask=self.mask,
            position_ids=self.positions,
            past_key_values=self.cache,
            use_cache=True,
        )
        self.token.copy_(self.model.lm_head(output.last_hidden_state).argmax(dim=-1))
        self.index.add_(1)
        self.positions.add_(1)

    def capture(self, prefill, length, token):
        # Stock torch GatedDeltaNet creates intermediate tensors without a
        # device argument. Allocate those directly on the capture device.
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream(device=self.device)
            current = torch.cuda.current_stream(self.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream), torch.device(self.device):
                for _ in range(3):
                    self.seed(prefill, length, token)
                    self.forward()
                self.seed(prefill, length, token)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream), torch.device(self.device):
                self.forward()
            self.graph = graph

    def next_token(self):
        if self.graph is not None:
            self.graph.replay()
        elif self.device.type == "cpu":
            # On torch 2.7 CPU, HF's unmasked GQA uses the math kernel. The
            # explicit 4-D mask otherwise selects a different BF16 reduction.
            with sdpa_kernel(SDPBackend.MATH):
                self.forward()
        else:
            self.forward()
        # Read exactly one scalar outside capture, before notifying the consumer.
        return self.token.item()


class Decoder:
    """Serial requests, batch size one, no padding, no sampling or logits filters."""

    def __init__(self, model, *, graph=True, capacity=1024):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.model = model.eval()
        self.capacity = capacity
        self.graph = graph and model.device.type == "cuda"
        self.step = None
        self.fallback = None
        self.actor_cache = None

    def _start(self, prefill, length, token, needed):
        if needed > self.capacity:
            self.step = None
            self.capacity = ((needed + 255) // 256) * 256
        if self.step is None:
            self.step = _Step(self.model, self.capacity)
            if self.graph:
                self.step.capture(prefill, length, token)
        # Discard warm-up/capture mutations even on the very first request.
        self.step.seed(prefill, length, token)

    @torch.inference_mode()
    def generate(
        self, batch, limit=180, stop_ids=(), on_token=None, *, fixed_tokens=None
    ):
        """Return generated IDs and host arrival times, including the stopping token.

        on_token(id, monotonic_ns) may return True to stop. Its exceptions propagate.
        An accelerator failure disables the fast path for this worker and records
        the cause. The original DynamicCache remains available for recovery.
        """
        prompt = batch["input_ids"]
        if prompt.ndim != 2 or prompt.shape[0] != 1 or not prompt.shape[1]:
            raise ValueError("Expected one nonempty request")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        mask = batch.get("attention_mask")
        if mask is not None and (mask.shape != prompt.shape or not mask.all()):
            raise ValueError("Only unpadded inputs are supported")
        length = prompt.shape[1]
        self.model.model.rope_deltas = None
        cache = None
        if fixed_tokens is None:
            prefill = self.model(**batch, use_cache=True, logits_to_keep=1)
        else:
            if self.actor_cache is None:
                if __package__:
                    from .actor_cache import ActorCache
                else:
                    from actor_cache import ActorCache
                self.actor_cache = ActorCache(self.model)
            prefill, cache = self.actor_cache.prefill(batch, fixed_tokens)
        token = prefill.logits[0, -1].argmax().item()
        ids, times = [], []
        backend = "prefill"
        consumed = 0
        while True:
            stamp = monotonic_ns()
            ids.append(token)
            times.append(stamp)
            if on_token is not None and on_token(token, stamp):
                reason = "callback"
                break
            if token in stop_ids:
                reason = "stop_id"
                break
            if len(ids) >= limit:
                reason = "limit"
                break
            if self.fallback is None:
                try:
                    if len(ids) == 1:
                        self._start(prefill, length, token, length + limit - 1)
                        backend = "cuda_graph" if self.graph else "static"
                    token = self.step.next_token()
                    continue
                except Exception as exc:
                    self.step = None
                    self.fallback = f"{type(exc).__name__}: {exc}".split("\n")[0][:240]

            # Catch up a pristine dynamic cache to the already emitted prefix.
            # Replaying tokens internally never repeats a callback or a prefill.
            backend = "eager"
            while consumed < len(ids):
                result = self.model(
                    input_ids=prompt.new_full((1, 1), ids[consumed]),
                    past_key_values=prefill.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
                consumed += 1
            token = result.logits[0, -1].argmax().item()
        return dict(
            ids=ids,
            t_ns=times,
            backend=backend,
            fallback=self.fallback,
            cache=cache,
            prompt_tokens=length,
            capacity=self.capacity,
            stop_reason=reason,
        )
