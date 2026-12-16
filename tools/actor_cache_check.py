"""Offline CPU comparison of cached and full arm-program generation.

Use the model environment and pass --processor-dir pointing at the local
Fast-RUA-4B-SFT tokenizer and configuration. No checkpoint tensors are loaded.
Run --tokens 48 to stress longer continuations. BF16 reduction order can change
a close greedy choice. Any difference is retained in JSON and exits with code 1.
Use --dtype float32 to repeat the same prompts with higher-precision arithmetic.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import transformers
from streamrua import program
from streamrua.actor_cache import system_tokens
from streamrua.decode import Decoder
from tools.decode_check import tiny
from transformers import AutoTokenizer


def request(tokenizer, selected, held=None, x=86):
    measurements = {
        "ee": [19, -33, 201],
        "cartons": [
            {"center": [x, 19, 115], "home": [86, 19, 115]},
            {"center": [221, -93, 115], "home": [221, -93, 115]},
        ],
        "basket": [98, 52, 155],
    }
    q = {"measurements": measurements, "held": held}
    text = program.compile_text(SimpleNamespace(tokenizer=tokenizer), q, selected)
    return tokenizer(text, return_tensors="pt")


def tensors(cache):
    for layer in cache.layers:
        for name in ("keys", "values", "conv_states", "recurrent_states"):
            value = getattr(layer, name, None)
            if value is not None:
                yield value


@torch.inference_mode()
def check(processor_dir, tokens, dtype):
    if tokens < 8:
        raise ValueError("Use at least eight tokens to exercise the recurrent state")
    tok = AutoTokenizer.from_pretrained(processor_dir, local_files_only=True)
    model = tiny(processor_dir, "cpu")
    if dtype == "float32":
        model.float()
    decoder = Decoder(model, graph=False)
    fixed = system_tokens(tok)
    assert len(fixed) >= 64
    initial = request(tok, "1")
    reports = []

    def advance(result, token):
        return model(
            input_ids=torch.tensor([[token]]),
            past_key_values=result.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )

    def run(name, batch, reason, system=fixed):
        length = batch["input_ids"].shape[1]
        baseline = decoder.generate(batch, limit=tokens)
        assert baseline["backend"] == "static", baseline
        reference = model(**batch, use_cache=True, logits_to_keep=1)
        lengths, outputs = [], []

        def observe(module, args, kwargs):
            x = kwargs.get("input_ids")
            lengths.append((x if x is not None else kwargs["inputs_embeds"]).shape[1])

        def record_prefill(module, args, result):
            outputs.append(result)

        # A preceding visual decision may have left an unrelated M-RoPE delta.
        model.model.rope_deltas = torch.tensor([[-17]])
        with (
            model.model.language_model.register_forward_pre_hook(
                observe, with_kwargs=True
            ),
            model.register_forward_hook(record_prefill),
        ):
            decoded = decoder.generate(batch, limit=tokens, fixed_tokens=system)
        assert decoded["backend"] == "static", decoded
        (output,) = outputs
        stats = decoded["cache"]
        assert output.rope_deltas is None
        assert stats["reason"] == reason and stats["hit"] == (reason == "hit")
        n = len(system) // 64 * 64 if reason != "mismatch" else 0
        assert stats["prefix_tokens"] == n and stats["suffix_tokens"] == length - n
        assert stats["reused_tokens"] == (n if reason == "hit" else 0)
        prefills = [n, length - n] if n and not stats["hit"] else [length - n]
        assert lengths == prefills + [1] * (tokens - 1)
        cache = output.past_key_values
        assert cache.get_seq_length() == length
        error = (reference.logits.float() - output.logits.float()).abs().max().item()
        state_error = max(
            (a.float() - b.float()).abs().max().item()
            for a, b in zip(
                tensors(reference.past_key_values), tensors(cache), strict=True
            )
        )
        # BF16 reductions may have different order on a shorter prefix.
        # Keep the actual discrepancies and require exact generated IDs below.
        assert error < 0.01 and state_error < 0.05, (name, error, state_error)

        # Exercise both consumers of a prefill, including Decoder's recovery route.
        static = decoded["ids"]
        eager, discrepancy = [], None
        for i, expected in enumerate(baseline["ids"]):
            if i:
                output = advance(output, eager[-1])
            eager.append(output.logits[0, -1].argmax().item())
            if discrepancy is None and not (expected == static[i] == eager[i]):
                # Compare scores at the same history. Later tokens may already
                # be conditioned on different choices and cannot diagnose a tie.
                for token in eager[:i]:
                    reference = advance(reference, token)
                candidates = sorted({expected, static[i], eager[i]})
                discrepancy = {
                    "candidates": candidates,
                    "uncached_eager_logits": reference.logits[
                        0, -1, candidates
                    ].tolist(),
                    "cached_eager_logits": output.logits[0, -1, candidates].tolist(),
                }
        matches = [
            a == b == c for a, b, c in zip(baseline["ids"], static, eager, strict=True)
        ]
        assert len(matches) == tokens
        # Any write-through into the shared system snapshot would break the next call.
        for tensor in tensors(cache):
            tensor.fill_(float("nan"))
        reports.append(
            {
                "case": name,
                "ids": static,
                "uncached_ids": baseline["ids"],
                "eager_ids": eager,
                "matching_positions": sum(matches),
                "first_difference": matches.index(False) + 1
                if not all(matches)
                else None,
                "first_difference_scores": discrepancy,
                "max_logit_error": error,
                "max_state_error": state_error,
                **stats,
            }
        )

    run("initial", initial, "cold")
    run("new_choice", request(tok, "2"), "hit")
    run("new_position", request(tok, "1", x=-103), "hit")
    run("swap_in_hand", request(tok, "2", held=1), "hit")
    run("return_home", request(tok, "3", held=1), "hit")

    def interrupt(module, args):
        raise InterruptedError("Synthetic interruption after the first decoder layer")

    with model.model.language_model.layers[1].register_forward_pre_hook(interrupt):
        try:
            decoder.generate(initial, limit=tokens, fixed_tokens=fixed)
        except InterruptedError:
            pass
        else:
            raise AssertionError("The interruption did not reach the decoder")
    run("after_interruption", initial, "hit")
    assert reports[-1]["ids"] == reports[0]["ids"]
    decoder.actor_cache.reset()
    run("after_reset", initial, "cold")

    # Even a common user prefix is never eligible for cross-request reuse.
    extended = tuple(initial["input_ids"][0, : len(fixed) + 8].tolist())
    run("reject_user_extension", initial, "mismatch", extended)
    run("rebuild", initial, "cold")
    with patch.object(program, "SYSTEM", program.SYSTEM + " Check all coordinates."):
        updated = system_tokens(tok)
        assert updated != fixed
        changed = request(tok, "1")
        run("revised_system", changed, "tokens", updated)
        run("stale_system", changed, "mismatch", fixed)
    run("original_again", initial, "cold")
    assert reports[-1]["ids"] == reports[0]["ids"]

    # A new decoder has no shared state, even if it uses the same model.
    other = Decoder(model, graph=False)
    independent = other.generate(initial, limit=tokens, fixed_tokens=fixed)
    assert independent["cache"]["reason"] == "cold"
    assert independent["ids"] == reports[0]["ids"]

    # Interrupt a mutated static decoder, then catch up from the dynamic
    # prefill. A client must still receive each generated token exactly once.
    next_token = decoder.step.next_token
    delivered = []

    def fail_after_step():
        token = next_token()
        if len(delivered) == 2:
            raise RuntimeError("Synthetic decode failure")
        return token

    with patch.object(decoder.step, "next_token", fail_after_step):
        recovered = decoder.generate(
            initial,
            limit=tokens,
            fixed_tokens=fixed,
            on_token=lambda token, stamp: delivered.append(token),
        )
    assert recovered["backend"] == "eager"
    assert "Synthetic decode failure" in recovered["fallback"]
    assert recovered["ids"] == reports[0]["ids"] == delivered
    differences = [row["case"] for row in reports if row["first_difference"]]
    return {
        "model": "tiny random Qwen3_5ForConditionalGeneration",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "tokenizer": type(tok).__name__,
        "device": str(model.device),
        "dtype": str(model.dtype),
        "tokens_per_call": tokens,
        "matching_positions": sum(c["matching_positions"] for c in reports),
        "positions": len(reports) * tokens,
        "different_sequences": differences,
        "recovery_verified": True,
        "independent_decoder_verified": True,
        "calls": reports,
        "verified": not differences,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processor-dir",
        type=Path,
        default=os.getenv("STREAMRUA_WEIGHTS", ROOT / ".local/Fast-RUA-4B-SFT"),
    )
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = check(**vars(parser.parse_args()))
    print(json.dumps(report, indent=2))
    if not report["verified"]:
        raise SystemExit(1)
