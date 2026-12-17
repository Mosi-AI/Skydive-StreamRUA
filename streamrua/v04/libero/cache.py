"""Exact input checks for Qwen3.5 visual reuse and hybrid language states.

The cache belongs to one serial policy worker. The only text shared between
requests is a verified prefix ending *before* the first visual placeholder.
Only one fixed checkpoint, processor and attention configuration live here.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from hashlib import sha256
from time import monotonic_ns

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

from ...actor_cache import ActorCache, _resume


class CameraCache:
    """LRU of actual vision embeddings. Do not use filenames or scene IDs as keys."""

    def __init__(self, model, capacity=16, *, stable_vision=False):
        self.encoder = model.model
        # Packed BF16 kernels may round differently for different image batch sizes.
        # Isolate each miss when the caller needs one consistent shape per image.
        self.stable_vision = stable_vision
        self.capacity = capacity
        self.images = OrderedDict()

    @staticmethod
    def keys(batch):
        pixels = batch["pixel_values"]
        grid = batch["image_grid_thw"].tolist()
        if pixels.device.type != "cpu" or not pixels.is_contiguous():
            raise ValueError("Expected a contiguous CPU processor result")
        start = 0
        rows = []
        for t, h, w in grid:
            stop = start + t * h * w
            raw = pixels[start:stop].view(torch.uint8).numpy()
            rows.append(((t, h, w), str(pixels.dtype), sha256(raw).hexdigest()))
            start = stop
        if start != pixels.shape[0]:
            raise ValueError("Image grid and patch buffer disagree")
        return rows

    @contextmanager
    def apply(self, keys, report):
        fn = self.encoder.get_image_features

        def encode(pixel_values, image_grid_thw, **kwargs):
            if kwargs != {"return_dict": True}:
                raise ValueError("Unexpected Qwen vision arguments")
            sizes = [t * h * w for (t, h, w), _, _ in keys]
            patches = pixel_values.split(sizes, dim=0)
            missing, outputs = [], []
            for i, key in enumerate(keys):
                if key in self.images:
                    self.images.move_to_end(key)
                    outputs.append(self.images[key])
                else:
                    outputs.append(None)
                    missing.append(i)
            groups = [missing] if missing else []
            if self.stable_vision:
                groups = [[i] for i in missing]
            for group in groups:
                new = fn(
                    torch.cat([patches[i] for i in group]),
                    image_grid_thw[group],
                    return_dict=True,
                ).pooler_output
                for i, features in zip(group, new, strict=True):
                    # A slice into a much larger camera batch would retain the entire batch.
                    outputs[i] = self.images[keys[i]] = features.clone()
                    if len(self.images) > self.capacity:
                        self.images.popitem(last=False)
            report.update(
                vision_batches=[len(g) for g in groups],
                image_hits=len(keys) - len(missing),
                images_encoded=len(missing),
                vision_queued_ns=monotonic_ns(),
            )
            return BaseModelOutputWithPooling(pooler_output=tuple(outputs))

        self.encoder.get_image_features = encode
        try:
            yield
        finally:
            self.encoder.get_image_features = fn


class Prefix(ActorCache):
    """Resume all DeltaNet layers and ordinary attention at the same chunk boundary."""

    def positions(self, ids, batch):
        self.model.model.rope_deltas = None
        return self.model._prepare_position_ids_for_generation(ids, dict(batch))

    @torch.inference_mode()
    def prefill(self, batch, fixed_tokens):
        ids = batch["input_ids"]
        mask = batch["attention_mask"]
        kinds = batch["mm_token_type_ids"]
        if ids.shape != mask.shape or ids.shape != kinds.shape or not mask.all():
            raise ValueError("Incomplete or padded multimodal prompt")
        # Keep the boundary marker and the final partial DeltaNet block with
        # the suffix to preserve the 64-token recurrence grouping.
        n = len(fixed_tokens)
        if n < 64 or n % 64 or n >= int(kinds[0].nonzero()[0].item()):
            raise ValueError("Unexpected image boundary")
        tokens = tuple(ids[0, :n].tolist())
        if tokens != fixed_tokens:
            raise ValueError("Prompt was changed after tokenization")
        hit = tokens == self._tokens
        if not hit:
            self._build(ids, mask, tokens, n)
        positions = self.positions(ids, batch)
        suffix = dict(
            batch,
            input_ids=ids[:, n:],
            mm_token_type_ids=kinds[:, n:],
            position_ids=positions[..., n:],
            past_key_values=self._branch(),
        )
        with _resume(self.linear, self._prefix):
            result = self.model(**suffix, use_cache=True, logits_to_keep=1)
        if result.past_key_values.get_seq_length() != ids.shape[1]:
            raise ValueError("Incomplete suffix prefill")
        return result, {
            "hit": hit,
            "prefix_tokens": n,
            "reused_tokens": n if hit else 0,
            "state_bytes": self._bytes,
        }
