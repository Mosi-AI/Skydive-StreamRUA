"""Identify the native Qwen3.5 Gated DeltaNet implementations on the worker."""

from __future__ import annotations

from importlib.metadata import version

DISTRIBUTIONS = ("flash-linear-attention", "fla-core", "causal-conv1d", "triton")
OPERATIONS = (
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "recurrent_gated_delta_rule",
)


def precision_options(args):
    """Keep existing launches byte-compatible unless online conversion is requested."""
    fp8 = getattr(args, "fp8", False)
    if fp8 is False:
        return {}
    if fp8 is not True or args.model != "4b" or args.backend != "vllm":
        raise ValueError("--fp8 requires --backend vllm --model 4b")
    return {"tuning": {"fp8": True}}


def verify_precision(config, checkpoint):
    """Tie the load-time conversion to a BF16 source and the worker receipt."""
    if config.get("fp8", False) is False:
        if "quantization" in checkpoint or "quantization_mode" in checkpoint:
            raise ValueError("Unexpected online quantization")
        return {}
    if not (
        config["fp8"] is True
        and config.get("model") == "4b"
        and config.get("backend") == checkpoint.get("backend") == "vllm"
        and str(checkpoint.get("dtype")).removeprefix("torch.") == "bfloat16"
        and isinstance(checkpoint.get("shards"), dict)
        and checkpoint["shards"]
        and checkpoint.get("quantization") == "fp8"
        and checkpoint.get("quantization_mode") == "online"
    ):
        raise ValueError("Invalid FP8 conversion receipt")
    return {"quantization": "fp8", "quantization_mode": "online"}


def bindings(language, functions, gated_norm):
    """Only accept the actual installed functions on every linear-attention layer."""
    expected = language.config.layer_types.count("linear_attention")
    layers = [
        layer.linear_attn for layer in language.layers if hasattr(layer, "linear_attn")
    ]
    if not layers or len(layers) != expected:
        raise RuntimeError("Incomplete Gated DeltaNet layer inventory")
    if set(functions) != set(OPERATIONS) or not all(map(callable, functions.values())):
        raise RuntimeError("Incomplete fused linear attention kernels")
    for layer in layers:
        if not isinstance(layer.norm, gated_norm) or any(
            getattr(layer, field, None) is not function
            for field, function in functions.items()
        ):
            raise RuntimeError("Gated DeltaNet fell back to another implementation")
    return len(layers)


def inspect(language):
    """Call after CUDA admission. Importing Triton operations can require a GPU."""
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from fla.modules import FusedRMSNormGated
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
    )

    count = bindings(
        language,
        {
            "causal_conv1d_fn": causal_conv1d_fn,
            "causal_conv1d_update": causal_conv1d_update,
            "chunk_gated_delta_rule": chunk_gated_delta_rule,
            "recurrent_gated_delta_rule": fused_recurrent_gated_delta_rule,
        },
        FusedRMSNormGated,
    )
    return {
        "layers": count,
        "distributions": {package: version(package) for package in DISTRIBUTIONS},
    }


def verify(config, checkpoint):
    """An installed package alone cannot demonstrate the requested fast path."""
    receipt = checkpoint.get("fused_linear")
    if not config.get("fused_linear"):
        if receipt is not None:
            raise ValueError("Unexpected fused linear attention receipt")
        return {}
    if not (
        config["fused_linear"] is True
        and config.get("backend") in ("cached", "graph", "eager")
        and config.get("attention") == checkpoint.get("attention") == "sdpa"
        and isinstance(receipt, dict)
        and config.get("model") in ("4b", "9b")
        # Both pinned SFT models have 24 linear and 8 full attention layers.
        and type(receipt.get("layers")) is int
        and receipt["layers"] == 24
        and isinstance(receipt.get("distributions"), dict)
        and set(receipt["distributions"]) == set(DISTRIBUTIONS)
        and all(isinstance(v, str) and v for v in receipt["distributions"].values())
    ):
        raise ValueError("Invalid fused linear attention receipt")
    return {"fused_linear_layers": receipt["layers"]}
