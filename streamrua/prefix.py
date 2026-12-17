"""One immutable text prefix for one sequential Qwen3.5 inference worker."""

from contextlib import contextmanager
from functools import partial

import torch
from torch.nn import functional as F
from transformers import DynamicCache


class _TextState(DynamicCache):
    """Collect the prefill once. Suffixes may read it but never extend it."""

    frozen = False

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if not self.frozen:
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)
        layer = self.layers[layer_idx]
        return (
            torch.cat((layer.keys, key_states), dim=-2),
            torch.cat((layer.values, value_states), dim=-2),
        )

    def update_conv_state(self, conv_states, layer_idx, **kwargs):
        if self.frozen:
            return self.layers[layer_idx].conv_states
        return super().update_conv_state(conv_states, layer_idx, **kwargs)

    def update_recurrent_state(self, recurrent_states, layer_idx, **kwargs):
        layer = self.layers[layer_idx]
        if not self.frozen:
            # The stock cache casts the recurrence to the convolution dtype.
            # Preserve the FP32 accumulator, including when the model is BF16.
            layer.recurrent_states = recurrent_states.to(torch.float32, copy=True)
            layer.is_recurrent_states_initialized = True
        return layer.recurrent_states

    def has_previous_state(self, layer_idx=None):
        # The stock single-token path updates convolution history in place.
        # Use the same read-only continuation for suffixes of any length.
        if self.frozen and layer_idx is not None:
            return False
        return super().has_previous_state(layer_idx)

    def freeze(self):
        self.frozen = True
        return sum(
            tensor.nbytes
            for layer in self.layers
            for field in ("keys", "values", "conv_states", "recurrent_states")
            if (tensor := getattr(layer, field, None)) is not None
        )


def _convolve(history, x, weight, bias, **kwargs):
    # A depthwise causal convolution needs kernel_size - 1 earlier inputs.
    joined = torch.cat((history[..., 1:], x), dim=-1)
    return F.silu(F.conv1d(joined, weight.unsqueeze(1), bias, groups=x.shape[1]))


def _continue(rule, recurrent, *args, **kwargs):
    kwargs.update(initial_state=recurrent, output_final_state=False)
    return rule(*args, **kwargs)


@contextmanager
def _resume(layers, state):
    """Transformers 5.6.2 starts multi-token DeltaNet prefills from zero."""
    originals = []
    try:
        for module in layers:
            layer = state.layers[module.layer_idx]
            rule = module.chunk_gated_delta_rule
            originals.append((module, module.causal_conv1d_fn, rule))
            module.causal_conv1d_fn = partial(_convolve, layer.conv_states)
            module.chunk_gated_delta_rule = partial(
                _continue, rule, layer.recurrent_states
            )
        yield
    finally:
        for module, conv, rule in originals:
            module.causal_conv1d_fn = conv
            module.chunk_gated_delta_rule = rule


class PrefixCache:
    """Cache complete 64-token text chunks before the first image, up to 128.

    Use one instance per model worker. Calls sharing the model must be serialized.
    All images, remaining tokens and final logits are evaluated on every call.
    """

    def __init__(self, model):
        self.model = model
        self.linear = [
            layer.linear_attn
            for layer in model.model.language_model.layers
            if hasattr(layer, "linear_attn")
        ]
        self.reset()

    def reset(self):
        self._state = None
        self._version = None
        self._tokens = ()
        self._bytes = 0

    @torch.inference_mode()
    def forward(self, batch, version):
        if self.model.training:
            raise ValueError("Prefix reuse requires an eval-mode model")
        ids = batch["input_ids"]
        types = batch["mm_token_type_ids"]
        mask = batch["attention_mask"]
        if (
            ids.ndim != 2
            or ids.shape[0] != 1
            or ids.shape != mask.shape
            or ids.shape != types.shape
        ):
            raise ValueError("Expected a single multimodal sequence")
        # Inspect the token IDs and modality labels in one device transfer.
        tokens, modalities, visible = torch.stack((ids[0], types[0], mask[0])).tolist()
        if not all(visible):
            raise ValueError("Padding is unsupported for prefix reuse")
        start = modalities.index(1)
        length = min(start // 64 * 64, 128)
        prefix = tuple(tokens[:length])
        if not length:
            reason = "short"
        elif self._state is None:
            reason = "cold"
        elif self._version != version:
            reason = "version"
        elif self._tokens != prefix:
            reason = "tokens"
        else:
            reason = "hit"
        if reason != "hit":
            self.reset()

        if not length:
            output = self.model(**batch, logits_to_keep=1, use_cache=False)
        else:
            # Compute the original multimodal positions before slicing, including
            # grid-dependent positions for each fresh camera frame and crop.
            positions, _ = self.model.model.get_rope_index(**batch)
            if self._state is None:
                language = self.model.model.language_model
                state = _TextState(config=language.config)
                language(
                    input_ids=ids[:, :length],
                    attention_mask=mask[:, :length],
                    position_ids=positions[..., :length],
                    past_key_values=state,
                    use_cache=True,
                )
                self._bytes = state.freeze()
                self._state, self._version, self._tokens = state, version, prefix
            suffix = dict(batch)
            suffix.update(
                input_ids=ids[:, length:],
                mm_token_type_ids=types[:, length:],
                position_ids=positions[..., length:],
            )
            with _resume(self.linear, self._state):
                output = self.model(
                    **suffix,
                    logits_to_keep=1,
                    use_cache=True,
                    past_key_values=self._state,
                )
        return output.logits, {
            "hit": reason == "hit",
            "reason": reason,
            "prefix_tokens": length,
            "reused_tokens": length if reason == "hit" else 0,
            "suffix_tokens": ids.shape[1] - length,
            "state_bytes": self._bytes,
        }
