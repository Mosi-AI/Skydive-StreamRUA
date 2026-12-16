"""One text-only prefill per independent, sequential camera worker.

Static decoding copies KV, convolution and recurrent states into private
buffers. Eager fallback can mutate the source. Lease the snapshot for just
one generation and keep it only after a clean static decode. Never store
generated tokens, image embeddings, or a model's completed answer here.
"""

from __future__ import annotations


class DialoguePrefill:
    def __init__(self, base):
        self.base = base
        self.scope = None
        self.entry = self.borrowed = None

    def select(self, scope):
        if self.scope != scope or scope is None:
            self.entry = self.borrowed = None
            self.scope = scope

    def prefill(self, batch, fixed_tokens):
        # Decoder.generate has also checked the mask shape. Reject cross-modal
        # and padded requests even when all their text IDs happen to match.
        ids = batch["input_ids"]
        mask = batch.get("attention_mask")
        if (
            self.scope is None
            or set(batch) - {"input_ids", "attention_mask"}
            or ids.ndim != 2
            or ids.shape[0] != 1
            or mask is not None
            and (ids.shape != mask.shape or not mask.all())
            or self.base.model.training
        ):
            self.entry = self.borrowed = None
            raise ValueError(
                "A dialogue prefill requires one unpadded text request in scope"
            )
        key = (self.scope, fixed_tokens, tuple(ids[0].tolist()))
        last, self.entry = self.entry, None
        self.borrowed = None
        count = len(key[2])
        if last is not None and key == last[0]:
            self.borrowed = last
            _, result, prior = last
            if result.past_key_values.get_seq_length() != count:
                self.borrowed = None
                raise RuntimeError("Stale dialogue state")
            return result, dict(
                prior,
                reason="dialogue",
                hit=True,
                prefix_tokens=count,
                reused_tokens=count,
                suffix_tokens=0,
                dialogue_reused=count,
            )
        result, meta = self.base.prefill(batch, fixed_tokens)
        if result.past_key_values.get_seq_length() != count:
            raise RuntimeError("Incomplete text prefill")
        if meta["reason"] not in ("short", "mismatch"):
            self.borrowed = (key, result, dict(meta))
        return result, dict(meta, dialogue_reused=0)

    def finish(self, result):
        self.entry = None
        if (
            result
            and result["backend"] in ("cuda_graph", "static")
            and not result["fallback"]
        ):
            self.entry = self.borrowed
        self.borrowed = None
