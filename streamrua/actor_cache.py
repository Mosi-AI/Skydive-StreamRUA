"""Reuse only the fixed system turn of a Qwen3.5 arm-program prompt."""

from contextlib import contextmanager, nullcontext
from copy import copy
from functools import partial

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.cache_utils import DynamicCache, DynamicLayer

if __package__:
    from . import program
    from .prefix import _convolve, _TextState
else:
    import program
    from prefix import _convolve, _TextState


def system_tokens(tokenizer):
    """Encode the pinned non-thinking chat template up to the end of SYSTEM.

    Construct this from the constant alone. The Qwen template requires a user
    turn for rendering, so validate the boundary against each actual prompt.
    """
    fixed = f"<|im_start|>system\n{program.SYSTEM.strip()}<|im_end|>\n"
    tokens = tuple(tokenizer.encode(fixed, add_special_tokens=False))
    start, end = tokenizer.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
    if (
        tokens[0] != start
        or tokens[-2] != end
        or tokens.count(start) != 1
        or tokens.count(end) != 1
    ):
        raise ValueError("Expected a single Qwen system turn")
    return tokens


def _continue(rule, recurrent, *args, **kwargs):
    # Unlike the visual one-token policy, greedy generation needs the state
    # after the current request as well as the state after the system turn.
    kwargs.update(initial_state=recurrent, output_final_state=True)
    return rule(*args, **kwargs)


@contextmanager
def _resume(modules, prefix):
    """Resume multi-token DeltaNet layers only for the current prefill."""
    originals = []
    try:
        for module in modules:
            previous = prefix.layers[module.layer_idx]
            rule = module.chunk_gated_delta_rule
            originals.append((module, module.causal_conv1d_fn, rule))
            module.causal_conv1d_fn = partial(_convolve, previous.conv_states)
            module.chunk_gated_delta_rule = partial(
                _continue, rule, previous.recurrent_states
            )
        yield
    finally:
        for module, conv, rule in originals:
            module.causal_conv1d_fn = conv
            module.chunk_gated_delta_rule = rule


class ActorCache:
    """One system snapshot per serial model worker, independent of visual reuse.

    Pass system_tokens(processor.tokenizer) as fixed_tokens. The returned
    prefill has its own complete, mutable DynamicCache for subsequent decoding.
    """

    def __init__(self, model):
        self.model = model
        self.language = model.model.language_model
        self.linear = [
            layer.linear_attn
            for layer in self.language.layers
            if hasattr(layer, "linear_attn")
        ]
        self.reset()

    def reset(self):
        self._prefix = None
        self._tokens = ()
        self._bytes = 0

    def _build(self, ids, mask, tokens, n):
        self.reset()
        state = _TextState(config=self.language.config)
        self.language(
            input_ids=ids.new_tensor([tokens[:n]]),
            attention_mask=mask[:, :n] if mask is not None else None,
            past_key_values=state,
            use_cache=True,
        )
        if state.get_seq_length() != n:
            raise RuntimeError("System prefill did not cover the fixed tokens")
        self._bytes = state.freeze()
        self._prefix, self._tokens = state, tokens

    def _branch(self):
        result = DynamicCache(config=self.language.config)
        for i, layer in enumerate(self._prefix.layers):
            if isinstance(layer, DynamicLayer):
                # DynamicLayer.update replaces both tensors by concatenation.
                # Only the temporary layer objects see the immutable input KV.
                result.layers[i] = copy(layer)
        # Empty linear layers receive the new request's convolution and final
        # recurrent states from the resumed multi-token forward pass.
        return result

    @torch.inference_mode()
    def prefill(self, batch, fixed_tokens):
        if self.model.training or set(batch) - {"input_ids", "attention_mask"}:
            raise ValueError("Expected an eval-mode model and a plain text prompt")
        ids = batch["input_ids"]
        mask = batch.get("attention_mask")
        if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
            raise ValueError("Expected a single nonempty prompt")
        if mask is not None and (mask.shape != ids.shape or not mask.all()):
            raise ValueError("Expected an unpadded prompt")
        if not isinstance(fixed_tokens, tuple) or len(fixed_tokens) < 5:
            raise ValueError("Pass the token tuple from system_tokens()")
        self.model.model.rope_deltas = None
        # Splitting a DeltaNet chunk changes the BF16 accumulation order.
        # Recompute the trailing fragment together with the user turn.
        fixed = len(fixed_tokens)
        n = fixed // 64 * 64
        start = fixed_tokens[0]
        # A separate role must start immediately after this one. Never extend
        # the retained prefix by matching incidental overlap with a new request.
        if (
            not n
            or fixed_tokens.count(start) != 1
            or fixed_tokens.count(fixed_tokens[-2]) != 1
            or tuple(ids[0, : fixed + 1].tolist()) != (*fixed_tokens, start)
        ):
            self.reset()
            reason = "mismatch" if n else "short"
            n = 0
            result = self.model(**batch, logits_to_keep=1, use_cache=True)
        else:
            reason = "hit"
            if fixed_tokens != self._tokens:
                reason = "cold" if self._prefix is None else "tokens"
                self._build(ids, mask, fixed_tokens, n)
            branch = self._branch()
            # Match the CPU unmasked GQA kernel for the offset causal mask.
            backend = (
                sdpa_kernel(SDPBackend.MATH)
                if ids.device.type == "cpu"
                else nullcontext()
            )
            with backend, _resume(self.linear, self._prefix):
                result = self.model(
                    input_ids=ids[:, n:],
                    attention_mask=mask,
                    past_key_values=branch,
                    logits_to_keep=1,
                    use_cache=True,
                )
            # A very short suffix leaves part of the system convolution
            # history in the rolling window used by the next generated token.
            suffix = ids.shape[1] - n
            for module in self.linear:
                if suffix < module.conv_kernel_size:
                    i = module.layer_idx
                    previous = self._prefix.layers[i].conv_states
                    branch.layers[i].conv_states[..., :-suffix].copy_(
                        previous[..., suffix:]
                    )
        return result, {
            "reason": reason,
            "hit": reason == "hit",
            "fixed_tokens": fixed,
            "prefix_tokens": n,
            "reused_tokens": n if reason == "hit" else 0,
            "suffix_tokens": ids.shape[1] - n,
            "state_bytes": self._bytes,
        }
