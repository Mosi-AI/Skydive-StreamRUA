"""Fast decoding for a single dense camera worker. No state crosses workers.

The default reuses fixed text prefixes. In history mode, identical text
resolution prompts in the same turn can also reuse their complete prefill.
All image tokens and output tokens are computed afresh.
"""

from __future__ import annotations

from . import policy
from .history import DialoguePrefill
from ..actor_cache import ActorCache
from ..decode import Decoder


class ToolCache(ActorCache):
    """Same hybrid cache as the assisted agent, with a different fixed boundary."""

    def __init__(self, model, fixed):
        super().__init__(model)
        self.fixed = fixed

    def _matches(self, ids, fixed_tokens):
        n = len(self.fixed)
        return (
            fixed_tokens == self.fixed
            and ids.shape[1] > n
            and tuple(ids[0, :n].tolist()) == self.fixed
        )


class Engine:
    def __init__(self, model, processor, reuse=True, *, lookup=False, history=False):
        self.tok = processor.tokenizer
        self.model = model
        self.prefix = {}
        self.decoder = Decoder(model)
        self.motion_decoder = self.decoder
        if lookup:
            from ..lookahead import LookupDecoder

            self.motion_decoder = LookupDecoder(model, 6)
        self.graph = self.vision = None
        if model.device.type == "cuda":
            from ..graph import install
            from ..vision_graph import VisionGraph

            self.graph = install(model)
            self.vision = VisionGraph(model).install()
        if reuse:
            for instruction in [
                policy.ARM,
                policy.MOTION,
                policy.TRANSFER,
                policy.RESOLVE,
            ]:
                # Discard the trailing token to avoid a BPE merge with the
                # variable suffix. ActorCache rounds down to a 64-token block.
                fixed = tuple(
                    self.tok.encode(
                        "<|im_start|>user\n" + instruction, add_special_tokens=False
                    )[:-1]
                )
                if len(fixed) >= 64:
                    self.prefix[instruction] = (fixed, ToolCache(model, fixed))

        self.dialogue = None
        if history:
            if policy.RESOLVE not in self.prefix:
                raise ValueError("History requires a verified static prefix")
            self.dialogue = DialoguePrefill(self.prefix[policy.RESOLVE][1])

    def decode(self, batch, prompt, stream, limit, image=False):
        fixed = cache = None
        if not image:
            hit = next(
                (v for k, v in self.prefix.items() if prompt.startswith(k)), None
            )
            if hit is not None:
                fixed, cache = hit
                # Some processor revisions include all-zero modality types.
                # Only operate on the verified unpadded text-only input.
                other = set(batch) - {"input_ids", "attention_mask"}
                if (
                    other == {"mm_token_type_ids"}
                    and not batch["mm_token_type_ids"].any()
                ):
                    batch = {k: v for k, v in batch.items() if k not in other}
                elif other:
                    fixed = cache = None
        # The verifier sees tokens from this request only. Text resolution,
        # visual checks and transfer plans continue decoding one token at a time.
        motion = not image and prompt.startswith((policy.ARM, policy.MOTION))
        decoder = self.motion_decoder if motion else self.decoder
        text_repeat = (
            self.dialogue is not None
            and self.dialogue.scope is not None
            and cache is self.dialogue.base
            and not image
        )
        decoder.actor_cache = self.dialogue if text_repeat else cache
        stop = self.model.generation_config.eos_token_id
        stops = (
            (stop,)
            if isinstance(stop, int)
            else tuple(stop or (self.tok.eos_token_id,))
        )
        result = None
        try:
            result = decoder.generate(
                batch,
                limit=limit,
                on_token=stream.token,
                stop_ids=stops,
                fixed_tokens=fixed,
            )
        finally:
            if text_repeat:
                self.dialogue.finish(result)
        stream.end()
        return result.pop("ids"), dict(
            backend=result["backend"],
            fallback=result["fallback"],
            cache=result["cache"],
            **({"lookup": result["lookup"]} if "lookup" in result else {}),
            delta_calls=self.graph.calls if self.graph else 0,
            vision_calls=self.vision.calls if self.vision else 0,
            vision_failure=self.vision.failure if self.vision else None,
        )
