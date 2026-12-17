"""Reuse the previous actor prompt only after matching text, pixels and positions.

This cache contains one prefill. Generated tokens and their recurrent state
never enter the snapshot. A fresh prompt is still built from every observation.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from time import monotonic_ns

import torch
from transformers.cache_utils import DynamicLayer

from ...actor_cache import _resume
from ...prefix import _TextState
from .cache import Prefix


@dataclass
class _Turn:
    seq: int
    owner: int
    keys: tuple
    ids: torch.Tensor
    kinds: torch.Tensor
    positions: torch.Tensor
    state: _TextState


class SessionPrefix(Prefix):
    """A bounded, serial Qwen3.5 cache for consecutive native tool turns."""

    def __init__(self, model, camera):
        super().__init__(model)
        self.camera = camera
        self.previous = self.pending = self.current = None

    def clear_turn(self):
        self.previous = self.pending = None
        self.position_ids = None

    @contextmanager
    def request(self, seq, owner, keys, report):
        if self.current is not None or self.pending is not None:
            raise RuntimeError("Overlapping prompts in a serial cache")
        if self.previous and (
            self.previous.seq + 1 != seq or self.previous.owner != owner
        ):
            self.clear_turn()
        self.current = (seq, owner, tuple(keys), report)
        try:
            yield
        except BaseException:
            self.clear_turn()
            raise
        finally:
            self.current = None

    def finish(self, reply):
        # Eager fallback can mutate the returned dynamic prefill. A static
        # step always copies it first. Never retain the fallback state.
        report = reply["report"]
        valid = (
            reply["complete"]
            and not reply["cancelled"]
            and "envelope_error" not in report
            and report["backend"] in ("cuda_graph", "static")
        )
        self.previous = self.pending if valid else None
        self.pending = None

    def positions(self, ids, batch):
        self.position_ids = super().positions(ids, batch)
        return self.position_ids

    def _branch(self, state=None):
        # Keep DeltaNet's FP32 accumulator for the next chunk. Attention
        # layers append by concatenation and may share the immutable KV data.
        source = self._prefix if state is None else state
        branch = _TextState(config=self.language.config)
        for i, layer in enumerate(source.layers):
            if isinstance(layer, DynamicLayer):
                branch.layers[i] = copy(layer)
        return branch

    def _match(self, batch, keys):
        previous = self.previous
        if previous is None:
            return "cold"
        n = previous.ids.shape[1]
        ids = batch["input_ids"]
        if ids.shape[1] - n < max([2, *(m.conv_kernel_size for m in self.linear)]):
            return "short"
        if keys[: len(previous.keys)] != previous.keys or not all(
            k in self.camera.images for k in previous.keys
        ):
            return "image"
        if not torch.equal(previous.ids, ids[:, :n]):
            return "text"
        if not torch.equal(previous.kinds, batch["mm_token_type_ids"][:, :n]):
            return "modality"
        positions = self.positions(ids, batch)
        if not torch.equal(previous.positions, positions[..., :n]):
            return "position"
        if previous.state.get_seq_length() != n:
            raise ValueError("The retained prefill was modified")
        return "hit"

    def _extend(self, batch, report, keys):
        prior = self.previous
        n = prior.ids.shape[1]
        m = len(prior.keys)
        suffix = dict(
            batch,
            input_ids=batch["input_ids"][:, n:],
            mm_token_type_ids=batch["mm_token_type_ids"][:, n:],
            position_ids=self.position_ids[..., n:],
            past_key_values=self._branch(prior.state),
        )
        for key in prior.keys:
            self.camera.images.move_to_end(key)
        if m < len(keys):
            skip = sum(t * h * w for (t, h, w), _, _ in prior.keys)
            suffix["pixel_values"] = batch["pixel_values"][skip:]
            suffix["image_grid_thw"] = batch["image_grid_thw"][m:]
        else:
            del suffix["pixel_values"], suffix["image_grid_thw"]
            report.update(
                vision_batches=[],
                image_hits=0,
                images_encoded=0,
                vision_queued_ns=monotonic_ns(),
            )
        with self.camera.apply(keys[m:], report), _resume(self.linear, prior.state):
            result = self.model(**suffix, use_cache=True, logits_to_keep=1)
        report["image_hits"] += m
        return result, {
            "hit": True,
            "prefix_tokens": n,
            "reused_tokens": n,
            "state_bytes": sum(
                t.nbytes
                for layer in prior.state.layers
                for k in ("keys", "values", "conv_states", "recurrent_states")
                if (t := getattr(layer, k, None)) is not None
            ),
        }

    @torch.inference_mode()
    def prefill(self, batch, fixed_tokens):
        if self.current is None:
            raise ValueError("Missing session cache request")
        seq, owner, keys, report = self.current
        ids = batch["input_ids"]
        kinds = batch["mm_token_type_ids"]
        mask = batch["attention_mask"]
        if ids.shape != kinds.shape or ids.shape != mask.shape or not mask.all():
            raise ValueError("Expected an unpadded multimodal prompt")
        reason = self._match(batch, keys)
        prior = self.previous if reason == "hit" else None
        report["session_prefix"] = {
            "reason": reason,
            "from_seq": prior.seq if prior else None,
            "tokens": prior.ids.shape[1] if prior else 0,
            "images": len(prior.keys) if prior else 0,
            "processed": [digest for _, _, digest in keys],
        }
        if prior is None:
            self.previous = None
            with self.camera.apply(keys, report):
                output, cache = super().prefill(batch, fixed_tokens)
        else:
            output, cache = self._extend(batch, report, keys)
        if output.past_key_values.get_seq_length() != ids.shape[1]:
            raise ValueError("Session cache length mismatch")
        self.pending = _Turn(
            seq, owner, keys, ids, kinds, self.position_ids, output.past_key_values
        )
        return output, cache
