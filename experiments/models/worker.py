"""Optional worker. The production 4B checkpoint path is never used here."""

import os
from pathlib import Path
import sys
import time

from streamrua.devices import confirm_idle
from streamrua.model import announce, configure_qwen35, lookup_width, serve
from .identity import Profile


def start(key, folder):
    lookup_width(key)
    start_time = time.monotonic()
    import torch
    import transformers

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    profile = Profile(key)
    metadata = {}
    confirm_idle(profile.shards)
    if torch.cuda.device_count() != profile.shards or any(
        "4090" not in torch.cuda.get_device_name(i) for i in range(profile.shards)
    ):
        raise RuntimeError("Bind a complete group of idle RTX 4090s by UUID")
    if key == "9b":
        if transformers.__version__ != "5.6.2":
            raise RuntimeError("Use the 4B inference environment for 9B")
        processor = transformers.AutoProcessor.from_pretrained(
            folder, local_files_only=True
        )
        model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            folder,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            local_files_only=True,
            attn_implementation="sdpa",
        ).eval()
        configure_qwen35(model, processor)
    else:
        if transformers.__version__ != "5.26.0":
            raise RuntimeError("Use the separate Qwen4 inference environment")
        from .qwen4 import processor_at
        from .moe import load, system_tokens

        processor = processor_at(folder)
        model = load(folder)
        backend = os.environ.get("STREAMRUA_QWEN4_BACKEND", "graph")
        if backend not in ("stock", "graph"):
            raise ValueError("STREAMRUA_QWEN4_BACKEND must be stock or graph")
        if backend == "graph":
            from .qwen4_gpu import install

            install(model)
        metadata["qwen4_backend"] = backend
        reuse = os.environ.get("STREAMRUA_ACTOR_PREFIX", "off")
        if reuse not in ("off", "reuse"):
            raise ValueError("STREAMRUA_ACTOR_PREFIX must be off or reuse")
        if reuse == "reuse":
            model.actor_tokens = system_tokens(processor.tokenizer)
    return announce(
        model,
        processor,
        profile.name,
        profile.sha256,
        start_time,
        shard_sha256=profile.weights,
        devices=os.environ["CUDA_VISIBLE_DEVICES"].split(","),
        resident_mib=[
            round(torch.cuda.memory_allocated(i) / 2**20, 2)
            for i in range(profile.shards)
        ],
        **metadata,
    )


if __name__ == "__main__":
    serve(*start(sys.argv[1], Path(sys.argv[2])))
