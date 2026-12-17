"""Optional asynchronous native text and image backends. No simulator access."""

from __future__ import annotations

import os
import subprocess
from copy import deepcopy

from .contexts import ENV, attest
from .devices import confirm_idle, worker_slot


def select_indices(cards):
    """vLLM 0.18 parses visible devices as ordinal numbers during import.

    Never guess: require PCI order to agree with the manager's original UUID
    selection before even importing the CUDA backend.
    """
    table = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,pci.bus_id",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = [tuple(map(str.strip, line.split(","))) for line in table.splitlines()]
    ordered = sorted(rows, key=lambda row: row[2])
    if (
        not rows
        or len({x[2] for x in rows}) != len(rows)
        or any(
            not row[0].isdecimal() or int(row[0]) != i for i, row in enumerate(ordered)
        )
        or any(ordered[int(c["index"])][1] != c["uuid"] for c in cards)
    ):
        raise RuntimeError("Engine requires an unambiguous physical PCI order")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(c["index"] for c in cards)


def recheck(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(c["uuid"] for c in args.cards)
    confirm_idle(len(args.gpus))
    select_indices(args.cards)


def capture_sizes(capacity, ngram=None):
    """vLLM verifies each n-token draft and a bonus token in a single decode."""
    if not 1 <= capacity <= 4 or (ngram is not None and not 1 <= ngram <= 8):
        raise ValueError("Unexpected concurrency or draft length")
    return [(1 + (ngram or 0)) * i for i in sorted({1, min(2, capacity), capacity})]


class Vllm:
    def __init__(self, args):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        self.options = {
            "model": str(args.weights),
            "worker_cls": "streamrua.v04.vllm_worker.CheckedWorker",
            "dtype": "bfloat16",
            "max_model_len": args.context,
            "trust_remote_code": False,
            "load_format": "safetensors",
            "tensor_parallel_size": len(args.gpus),
            "enforce_eager": not args.graph,
            "gpu_memory_utilization": args.fraction,
            "enable_prefix_caching": not args.cold,
            "max_num_seqs": getattr(args, "capacity", 4),
            "max_num_batched_tokens": 4096,
            "enable_chunked_prefill": True,
            "limit_mm_per_prompt": {
                "image": getattr(args, "max_images", 8),
                "video": 0,
            },
            "mm_processor_cache_gb": 0 if args.cold else 1,
            "disable_custom_all_reduce": True,
            "disable_log_stats": False,
            "seed": 0,
        }
        if getattr(args, "fp8", False):
            # Benchmark-only, online conversion. Never rewrite the supplied
            # checkpoint or use a reduced-precision run as a BF16 control.
            self.options["quantization"] = "fp8"
        if args.graph:
            self.options.update(
                cudagraph_capture_sizes=capture_sizes(
                    self.options["max_num_seqs"], args.ngram
                )
            )
        if args.attention:
            self.options["attention_backend"] = args.attention.upper()
        if args.ngram:
            # The hybrid attention's speculative path loads Triton kernels on
            # its first draft. Keep that region outside vLLM's CUDA capture.
            if args.graph:
                self.options["compilation_config"] = {"cudagraph_mode": "PIECEWISE"}
            self.options.update(
                speculative_config={
                    "method": "ngram",
                    "num_speculative_tokens": args.ngram,
                    "prompt_lookup_max": 5,
                    "prompt_lookup_min": 2,
                }
            )
        recheck(args)
        os.environ["STREAMRUA_BOOT_UUIDS"] = ",".join(c["uuid"] for c in args.cards)
        # EngineArgs mutates nested speculative_config by injecting model
        # objects. Keep our public options JSON exact and serializable.
        self.client = AsyncLLM.from_engine_args(
            AsyncEngineArgs(**deepcopy(self.options))
        )

    async def stream(self, q, uid, limit):
        from vllm import SamplingParams

        stream = self.client.generate(
            {
                "prompt": q["prompt"],
                **({"multi_modal_data": {"image": q["images"]}} if q["images"] else {}),
            },
            SamplingParams(temperature=0, max_tokens=limit, skip_special_tokens=False),
            uid,
        )
        complete = False
        try:
            async for item in stream:
                part = item.outputs[0]
                if not part.token_ids:
                    continue
                complete = item.finished
                yield {
                    "raw": part.text,
                    "token_ids": list(part.token_ids),
                    "n": len(part.token_ids),
                    "finish": part.finish_reason,
                    "prompt_tokens": len(item.prompt_token_ids or []),
                    "input_ids": item.prompt_token_ids,
                    "cached_tokens": getattr(item, "num_cached_tokens", None),
                }
        finally:
            if not complete:
                await self.client.abort(uid)
            await stream.aclose()

    def close(self):
        self.client.shutdown()


def checked_scheduler(server_args, port_args, gpu_id, tp_rank, *rest):
    """SGLang 0.5.10's scheduler target runs inside each spawned TP process."""
    if (
        not os.environ.get(ENV)
        or gpu_id != tp_rank
        or server_args.pp_size != 1
        or server_args.dp_size != 1
    ):
        raise RuntimeError("Unexpected SGLang worker assignment")
    uid, _ = worker_slot(tp_rank, server_args.tp_size)
    # The front end can already have a context on rank zero. Require an
    # exact match to all existing claims before touching this device.
    attest(uid, gpu_id)
    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(server_args, port_args, gpu_id, tp_rank, *rest)


class Sglang:
    def __init__(self, args):
        guarded = bool(os.environ.get(ENV))
        if guarded:
            recheck(args)
            os.environ["STREAMRUA_BOOT_UUIDS"] = ",".join(c["uuid"] for c in args.cards)
            # Tokenization and configuration can query CUDA on the first
            # device before the scheduler starts. Account for this PID too.
            attest(args.cards[0]["uuid"], 0)
        from sglang.srt.entrypoints.engine import Engine

        self.options = {
            "model_path": str(args.weights),
            "trust_remote_code": False,
            "dtype": "bfloat16",
            "load_format": "safetensors",
            "tp_size": len(args.gpus),
            "context_length": args.context,
            "mem_fraction_static": args.fraction,
            "disable_radix_cache": args.cold,
            "max_running_requests": 4,
            "disable_cuda_graph": not args.graph,
            "cuda_graph_max_bs": 4,
            "disable_piecewise_cuda_graph": True,
            "chunked_prefill_size": 4096,
            "disable_custom_all_reduce": True,
            "attention_backend": args.attention or "triton",
            "sampling_backend": "pytorch",
            "enable_multimodal": True,
            "random_seed": 0,
            "log_level": "info",
        }
        if guarded:

            class GuardedEngine(Engine):
                run_scheduler_process_func = staticmethod(checked_scheduler)

            self.client = GuardedEngine(**self.options)
        else:
            recheck(args)
            self.client = Engine(**self.options)

    async def stream(self, q, uid, limit):
        stream = await self.client.async_generate(
            prompt=q["prompt"],
            image_data=q["images"] or None,
            sampling_params={
                "temperature": 0,
                "max_new_tokens": limit,
                "skip_special_tokens": False,
            },
            stream=True,
            rid=uid,
        )
        complete = False
        try:
            async for item in stream:
                m = item["meta_info"]
                reason = m.get("finish_reason")
                complete = bool(reason)
                yield {
                    "raw": item["text"],
                    "token_ids": item.get("output_ids"),
                    "n": m["completion_tokens"],
                    "finish": reason.get("type")
                    if isinstance(reason, dict)
                    else reason,
                    "prompt_tokens": m["prompt_tokens"],
                    "cached_tokens": m.get("cached_tokens"),
                }
        finally:
            if not complete:
                self.client.tokenizer_manager.abort_request(uid)
            await stream.aclose()

    def close(self):
        self.client.shutdown()
