"""Causal prompt lookup with a short, episode-local history of model replies.

Only the CPU proposer can see the extra token IDs. The unmodified processor
batch goes to the target model. No segment of a draft is executable until the
target model has verified it and the normal streaming parser has accepted it.
"""

from __future__ import annotations

from hashlib import sha256
from struct import pack

HISTORY_TOKENS = 4096


class ReplyHistory:
    """A resident serial worker starts each physical episode at request 1."""

    def __init__(self, width):
        if type(width) is not int or not 2 <= width <= 8:
            raise ValueError("Expected a verification width from 2 to 8")
        self.width = width
        self.seq = 0
        self.tokens = []

    def start(self, request):
        seq = request["seq"]
        if seq == 1:
            self.tokens.clear()
            self.seq = 0
        if type(seq) is not int or seq != self.seq + 1:
            raise ValueError("Unexpected request order in lookup history")
        self.seq = seq
        # The policy tools belong to the robot phase only. Never pass history
        # to the transcript resolver or to the independent camera reviewer.
        tokens = self.tokens if request["tools"] else []
        source = {
            "width": self.width,
            "tokens": len(tokens),
            "sha256": sha256(pack(f"<{len(tokens)}I", *tokens)).hexdigest(),
        }
        return tokens, source

    def finish(self, request, reply):
        if (
            request["tools"]
            and reply["complete"]
            and not reply["cancelled"]
            and "envelope_error" not in reply["report"]
        ):
            # Keep the EOS between completed replies. A cancelled or truncated
            # generation, including its unverified tail, contributes nothing.
            if not reply["ids"] or any(
                type(token) is not int or not 0 <= token < 2**32 for token in reply["ids"]
            ):
                raise ValueError("Invalid model token for lookup history")
            self.tokens = (self.tokens + reply["ids"])[-HISTORY_TOKENS:]

    def verify(self, request, reply):
        """Rebuild the proposal source from recorded prior outputs, in order."""
        _, expected = self.start(request)
        report = reply["report"]
        if report.get("lookup_history") != expected:
            raise ValueError("Lookup history differs from prior model replies")
        stats = report.get("lookup")
        if report["backend"] in ("static", "cuda_graph"):
            if not stats or any(
                type(stats.get(field)) is not int or stats[field] < 0
                for field in ("width", "blocks", "proposed", "matched", "confirmed")
            ):
                raise ValueError("Missing verifier statistics")
            # A block can include verified predictions after EOS, the token
            # limit or cancellation. Only reply['ids'] reached the observer.
            blocks, verified = stats["blocks"], stats["confirmed"]
            emitted = len(reply["ids"]) - 1  # The first token comes from prefill.
            if not (
                stats["width"] == self.width
                and 1 <= blocks <= emitted <= verified < emitted + self.width
                and stats["matched"] <= stats["proposed"] <= blocks * (self.width - 1)
                and verified == blocks + stats["matched"]
            ):
                raise ValueError("Inconsistent verifier statistics")
        elif stats is not None:
            raise ValueError("Verifier statistics without block decoding")
        self.finish(request, reply)


def decoder(model, width, capacity):
    """Reuse the pinned Qwen3.5 block verifier. Only its lookup corpus changes."""
    from ...lookahead import LookupDecoder

    class SessionDecoder(LookupDecoder):
        def generate(self, batch, *, previous, **options):
            self.previous = previous
            try:
                return super().generate(batch, **options)
            finally:
                self.previous = None

        def _start(self, prefill, length, token, needed):
            # The target prefill has already run. request_tokens is a private
            # Python list for n-gram lookup, never an input to the language model.
            self.request_tokens.extend(self.previous)
            super()._start(prefill, length, token, needed)

    return SessionDecoder(model, width=width, graph=True, capacity=capacity)
