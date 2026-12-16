"""Compare cached greedy decoding with Transformers on a tiny random Qwen3.5.

Run with the model environment and the local 4B processor files. No checkpoint
tensors are loaded. The CPU test covers state management, not CUDA capture.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from time import monotonic_ns

import torch
import transformers
from PIL import Image
from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamrua.decode import Decoder


def tiny(processor_dir, device):
    torch.manual_seed(23)
    cfg = AutoConfig.from_pretrained(processor_dir, local_files_only=True)
    cfg.tie_word_embeddings = False
    cfg.text_config.update(
        dict(
            tie_word_embeddings=False,
            hidden_size=96,
            intermediate_size=160,
            num_hidden_layers=4,
            layer_types=["linear_attention", "full_attention"] * 2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
        )
    )
    cfg.text_config.rope_parameters.update(
        mrope_section=[3, 3, 2], partial_rotary_factor=0.5
    )
    cfg.vision_config.update(
        dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=96,
            num_position_embeddings=256,
        )
    )
    return (
        Qwen3_5ForConditionalGeneration(cfg)
        .eval()
        .to(device=device, dtype=torch.bfloat16)
    )


def request(processor, names, text, device):
    images = []
    for name in names:
        with Image.open(ROOT / "docs/media" / f"D01-v1-{name}.png") as f:
            images.append(f.convert("RGB"))
    content = [dict(type="image", image=im) for im in images]
    content.append(dict(type="text", text=text))
    prompt = processor.apply_chat_template(
        [dict(role="user", content=content)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    batch = processor(text=[prompt], images=images, return_tensors="pt").to(device)
    assert batch["image_grid_thw"].shape[0] == len(names)
    assert batch["mm_token_type_ids"].any()
    return batch


def buffers(step):
    return [
        getattr(layer, attr)
        for layer in step.cache.layers
        for attr in ("keys", "values", "conv_states", "recurrent_states")
        if getattr(layer, attr, None) is not None
    ]


@torch.inference_mode()
def check(processor_dir, device, tokens):
    if tokens < 5:
        raise ValueError("Use at least five tokens for recovery testing")
    model = tiny(processor_dir, device)
    processor = AutoProcessor.from_pretrained(processor_dir, local_files_only=True)
    batches = {
        "short": request(processor, ["crop-1"], "请拿牛奶。", device),
        "long": request(
            processor,
            ["scene", "crop-1", "crop-2"],
            "把橙汁放回原位，改拿牛奶。",
            device,
        ),
    }
    references, deltas = {}, {}
    for name, batch in batches.items():
        prompt = batch["input_ids"].shape[1]
        result = model.generate(
            **batch,
            max_new_tokens=tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=0,
        )
        references[name] = result[0, prompt:].tolist()
        deltas[name] = model.model.rope_deltas.item()
        assert len(references[name]) == tokens and len(set(references[name])) > 1
    assert deltas["short"] != deltas["long"] and all(v < 0 for v in deltas.values())

    report = dict(
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        device=device,
        dtype=str(model.dtype),
        model="tiny random Qwen3_5ForConditionalGeneration",
        references=references,
        rope_deltas=deltas,
        calls=[],
    )
    # The first request exactly fills its allocation, then a longer one grows it.
    decoder = Decoder(
        model, capacity=batches["short"]["input_ids"].shape[1] + tokens - 1
    )
    expected = "cuda_graph" if device == "cuda" else "static"

    def run(name, backend=expected, until=None, stop_ids=()):
        events = []

        def callback(token, stamp):
            events.append((token, stamp))
            return len(events) == until

        begin = monotonic_ns()
        output = decoder.generate(
            batches[name], limit=tokens, stop_ids=stop_ids, on_token=callback
        )
        assert output["backend"] == backend, output
        ids, times = output["ids"], output["t_ns"]
        want = references[name]
        count = until or next(
            (i + 1 for i, t in enumerate(want) if t in stop_ids), tokens
        )
        assert len(ids) == count
        for i, token in enumerate(ids):
            if token != want[i]:
                raise AssertionError(
                    f"{name} token {i + 1} was {token}, expected {want[i]}"
                )
        assert events == list(zip(ids, times, strict=True))
        assert begin <= times[0] and times[-1] <= monotonic_ns()
        assert all(a < b for a, b in zip(times, times[1:]))
        reason = "callback" if until else "stop_id" if stop_ids else "limit"
        assert output["stop_reason"] == reason
        report["calls"].append(dict(name=name, **output))
        return output

    run("short")
    run("long")
    static = buffers(decoder.step)
    addresses = [t.data_ptr() for t in static]
    assert len(addresses) == 8
    # Poison every previously allocated KV, convolution and recurrent state.
    # A later, shorter request must overwrite even the masked tail.
    for state in static:
        state.fill_(float("nan"))
    run("short")
    assert all(torch.isfinite(t).all() for t in static)
    run("long")
    assert addresses == [t.data_ptr() for t in buffers(decoder.step)]
    run("short", until=3)
    run("long", backend="prefill", stop_ids=(references["long"][0],))
    next_id = next(t for t in references["short"] if t != references["short"][0])
    run("short", stop_ids=(next_id,))

    # An application exception must propagate without triggering recovery.
    def rejected(token, stamp):
        if token == next_id:
            raise RuntimeError("consumer stopped")

    try:
        decoder.generate(batches["short"], limit=tokens, on_token=rejected)
    except RuntimeError as exc:
        assert str(exc) == "consumer stopped"
    else:
        raise AssertionError("Expected a consumer exception")
    assert decoder.fallback is None
    run("short")

    # Force failure after a successful token and a second cache mutation.
    original = decoder.step.next_token
    counter = 0

    def faulty():
        nonlocal counter
        token = original()
        counter += 1
        if counter == 2:
            raise RuntimeError("injected test failure")
        return token

    decoder.step.next_token = faulty
    recovered = run("long", backend="eager")
    assert counter == 2 and "injected test failure" in recovered["fallback"]
    run("short", backend="eager")
    report["verified"] = True
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--processor-dir",
        type=Path,
        default=os.getenv("STREAMRUA_WEIGHTS", ROOT / ".local/Fast-RUA-4B-SFT"),
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--tokens", type=int, default=48)
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(check(**vars(args)), indent=2))
