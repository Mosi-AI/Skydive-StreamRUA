"""Offline CPU check of prefix reuse with a tiny random Qwen3.5 vision model.

From the checkout, run .local/model/bin/python -B tools/cache_check.py.
No checkpoint, tokenizer, image files or simulator are needed.
"""

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from streamrua.prefix import PrefixCache
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration


def tiny_model():
    config = Qwen3_5Config(
        image_token_id=250,
        video_token_id=251,
        vision_start_token_id=252,
        vision_end_token_id=253,
        attn_implementation="sdpa",
        text_config={
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "num_hidden_layers": 8,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "pad_token_id": 0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [3, 3, 2],
            },
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 64,
        },
    )
    return Qwen3_5ForConditionalGeneration(config).eval()


def synthetic(first_image, wide=False):
    """Three images interleaved with text, including unequal spatial grids."""
    grid = torch.tensor([[1, 4, 8 if wide else 6], [1, 2, 4], [1, 4, 2]])
    patches = grid.prod(-1)
    tokens = torch.randint(1, 240, (first_image - 1,)).tolist()
    for count in patches.tolist():
        tokens += [252] + [250] * (count // 4) + [253, 6]
    tokens += torch.randint(1, 240, (67,)).tolist()
    ids = torch.tensor([tokens])
    return {
        "input_ids": ids,
        "mm_token_type_ids": ids.eq(250).int(),
        "attention_mask": torch.ones_like(ids),
        "image_grid_thw": grid,
        "pixel_values": torch.randn(int(patches.sum()), 3 * 2 * 2 * 2),
    }


@torch.inference_mode()
def check(dtype):
    torch.manual_seed(42)
    model = tiny_model().to(dtype=dtype)
    cache = PrefixCache(model)
    batch = synthetic(85)
    reports = []

    def generate():
        return model.generate(**batch, do_sample=False, max_new_tokens=3)

    original = generate()

    def compare(name, inputs, version, reason, prefix):
        reference = model(**inputs, logits_to_keep=1, use_cache=False).logits
        lengths, images = [], []

        def record_language(module, args, kwargs):
            x = kwargs.get("input_ids")
            lengths.append((x if x is not None else kwargs["inputs_embeds"]).shape[1])

        def record_pixels(module, args):
            images.append(args[0].shape[0])

        language = model.model.language_model
        with (
            language.register_forward_pre_hook(record_language, with_kwargs=True),
            model.model.visual.register_forward_pre_hook(record_pixels),
        ):
            result, stats = cache.forward(inputs, version)

        hit = reason == "hit"
        suffix = inputs["input_ids"].shape[1] - prefix
        assert result.shape == (1, 1, 256)
        assert stats["reason"] == reason and stats["hit"] == hit
        assert stats["prefix_tokens"] == prefix and stats["suffix_tokens"] == suffix
        assert stats["reused_tokens"] == (prefix if hit else 0)
        assert (stats["state_bytes"] > 0) == bool(prefix)
        assert lengths == ([prefix, suffix] if prefix and not hit else [suffix])
        assert images == [len(inputs["pixel_values"])]
        error = (reference.float() - result.float()).abs().max().item()
        tolerance = 1e-5 if dtype == torch.float32 else 0.01
        torch.testing.assert_close(reference, result, rtol=0, atol=tolerance, msg=name)
        reports.append(
            {
                "case": name,
                "max_abs_error": error,
                "argmax_equal": reference.argmax().item() == result.argmax().item(),
                **stats,
            }
        )
        return result

    baseline = compare("miss", batch, 1, "cold", 64)
    compare("repeat", batch, 1, "hit", 64)
    fresh = dict(batch, pixel_values=torch.randn_like(batch["pixel_values"]))
    changed = compare("new_pixels", fresh, 1, "hit", 64)
    image_delta = (changed.float() - baseline.float()).abs().max().item()
    assert image_delta > 1e-5
    wide = synthetic(85, wide=True)
    wide["input_ids"][:, :64] = batch["input_ids"][:, :64]
    compare("new_grid", wide, 1, "hit", 64)
    restored = compare("original_again", batch, 1, "hit", 64)
    torch.testing.assert_close(restored, baseline, rtol=0, atol=0)

    # Interrupt after the first DeltaNet layer has consumed the prefix. Normal
    # generation and the next cached call must both survive the failure.
    def interrupt(module, args):
        raise InterruptedError("Synthetic interruption")

    with model.model.language_model.layers[1].register_forward_pre_hook(interrupt):
        try:
            cache.forward(batch, 1)
        except InterruptedError:
            pass
        else:
            raise AssertionError("The test interruption did not reach the decoder")
    assert torch.equal(original, generate())
    compare("after_interruption", batch, 1, "hit", 64)

    edited = dict(batch, input_ids=batch["input_ids"].clone())
    edited["input_ids"][0, -1] += 1
    compare("new_suffix", edited, 1, "hit", 64)
    edited["input_ids"][0, 12] += 1
    compare("new_prefix", edited, 1, "tokens", 64)
    compare("new_version", edited, 2, "version", 64)
    compare("older_version", edited, 1, "version", 64)
    cache.reset()
    compare("explicit_reset", edited, 1, "cold", 64)
    compare("short", synthetic(63), 2, "short", 0)
    long = synthetic(201)
    compare("capped", long, 2, "cold", 128)
    compare("capped_hit", long, 2, "hit", 128)
    exact = synthetic(64)
    compare("aligned", exact, 2, "tokens", 64)
    compare("aligned_hit", exact, 2, "hit", 64)
    assert torch.equal(original, generate())
    return {
        "dtype": str(dtype),
        "max_abs_error": max(row["max_abs_error"] for row in reports),
        "all_argmax_equal": all(row["argmax_equal"] for row in reports),
        "new_image_max_logit_change": image_delta,
        "ordinary_generation_unchanged": True,
        "checks": reports,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps([check(torch.float32), check(torch.bfloat16)], indent=2))
