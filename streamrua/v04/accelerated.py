"""Model-only Fast-RUA worker with a private, cancellable socket protocol.

Every public token and streamed Python prefix comes from the model tokenizer.
No tool, simulator, user fixture or task selector runs in this process.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os
import socket
import sys
import tempfile
import traceback
from contextlib import aclosing, suppress
from pathlib import Path
from time import monotonic_ns as now
from types import SimpleNamespace

from ..bench.hf import _checkpoint
from ..bench.weights import _verify, canonical, manifest
from ..devices import inventory
from .devices import confirm_idle
from .engines import Sglang, Vllm, select_indices
from .libero.transport import chat_inputs, decode_reply, motion_prefix
from .tool_deltas import Arguments

ACCELERATED = frozenset(
    {
        canonical(alias)
        for alias in (
            "4b",
            "9b",
            "27b-sft",
            "27b-real",
            "27b-rl",
            "qwen-2b",
            "qwen-0.8b",
        )
    }
)


def precision(model_id, backend, tuning):
    """Only a launch option can change precision, never an inference request."""
    if tuning is None:
        return {}
    if not isinstance(tuning, dict) or type(tuning.get("fp8", False)) is not bool:
        raise ValueError("Expected a boolean fp8 launch flag")
    if not tuning.get("fp8"):
        return {}
    if canonical(model_id) != canonical("4b") or backend != "vllm":
        raise ValueError(
            "Online FP8 is experimental and requires vLLM with Fast-RUA 4B"
        )
    # The original BF16 files, hashes and compute dtype remain unchanged.
    return {"quantization": "fp8", "quantization_mode": "online"}


def preferences():
    """Keep model data local and all internal communication on loopback."""
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        GLOO_SOCKET_IFNAME="lo",
        NCCL_SOCKET_IFNAME="lo",
        TORCHINDUCTOR_COMPILE_THREADS="2",
        MAX_JOBS="2",
    )
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)


async def until_cancelled(stream, stop):
    """Interrupt a prefill as well as a pending decode. Drain all owned tasks."""
    async with aclosing(stream):
        cancelled = asyncio.create_task(stop.wait())
        pending = None
        try:
            while not stop.is_set():
                pending = asyncio.create_task(anext(stream))
                done, _ = await asyncio.wait(
                    (pending, cancelled), return_when=asyncio.FIRST_COMPLETED
                )
                if pending not in done:
                    break
                try:
                    yield pending.result()
                except StopAsyncIteration:
                    break
                pending = None
        finally:
            for job in (cancelled, pending):
                if job and not job.done():
                    job.cancel()
                    with suppress(asyncio.CancelledError, StopAsyncIteration):
                        await job


def tokenizer_view(folder, files):
    """Expose the pinned tokenizer.json backend to Transformers 4 workers.

    Fast-RUA 27B-RL names a Transformers 5 class. Keep its own serialized
    normalizer, pre-tokenizer, BPE, added tokens and chat template. Do not
    substitute the SFT tokenizer, whose split expression differs.
    """
    cfg = json.loads((folder / "tokenizer_config.json").read_text())
    if cfg.get("tokenizer_class") != "Qwen3_5Tokenizer":
        raise ValueError("Expected a Transformers 5 Qwen3.5 tokenizer")
    if not {"tokenizer.json", "tokenizer_config.json"}.issubset(files):
        raise ValueError("Serialized tokenizer is required")
    tmp = tempfile.TemporaryDirectory(prefix="streamrua-tokenizer-")
    try:
        view = Path(tmp.name)
        for name in files:
            if not name or Path(name).name != name or name == "..":
                raise ValueError("Expected a flat model manifest")
            if name == "tokenizer_config.json":
                # vLLM's multimodal processor checks the Python wrapper class.
                # The fast wrapper still reads the original tokenizer.json.
                cfg["tokenizer_class"] = "Qwen2TokenizerFast"
                (view / name).write_text(json.dumps(cfg, ensure_ascii=False))
            else:
                (view / name).symlink_to((folder / name).resolve(strict=True))
    except BaseException:
        tmp.cleanup()
        raise
    return tmp


async def finish_chat(
    request,
    raw,
    emitted,
    complete,
    finish,
    prompt_tokens,
    completion_tokens,
    stop,
    send,
):
    """Apply the same complete tool envelope and token accounting in every backend."""
    msg = decode_reply(raw, complete=complete and bool(request["tools"]))
    if msg.get("tool_calls") and any(
        call["function"]["name"]
        not in {tool["function"]["name"] for tool in request["tools"]}
        for call in msg["tool_calls"]
    ):
        raise ValueError("Model returned an undeclared tool")
    if not msg["content"].startswith(emitted):
        raise ValueError("Final text disagrees with the emitted prefix")
    suffix = msg["content"][len(emitted) :]
    if suffix and not stop.is_set():
        await send({"kind": "delta", "content": suffix})
    return {
        "kind": "result",
        "message": msg,
        "cancelled": stop.is_set(),
        "reason": "tool_calls" if msg.get("tool_calls") else finish,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class Native:
    def __init__(self, model_id, weights, backend, attention="sdpa", *, tuning=None):
        model_id = canonical(model_id)
        conversion = precision(model_id, backend, tuning)
        if backend not in ("vllm", "sglang") or model_id not in ACCELERATED:
            raise ValueError(
                "Expected a supported Qwen3.5 checkpoint and serving backend"
            )
        if attention != "sdpa":
            raise ValueError(
                "Select the engine's own attention kernel when using a serving backend"
            )
        preferences()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        confirm_idle(len(visible))
        seen = inventory()
        cards = [seen[uid] for uid in visible]
        if len(cards) not in (1, 2, 4):
            raise ValueError("Expected one, two or four allocated GPUs")
        if "27b-" in model_id and len(cards) < 4:
            raise ValueError(
                "The BF16 27B configuration requires four RTX 4090 devices"
            )
        select_indices(cards)
        folder = Path(weights)
        _checkpoint(folder)
        spec = manifest(model_id)
        for name, rec in spec["files"].items():
            _verify(folder / name, rec)

        from transformers import AutoTokenizer

        self.view = None
        if model_id == canonical("27b-rl") and importlib.metadata.version(
            "transformers"
        ).startswith("4."):
            self.view = tokenizer_view(folder, spec["files"])
            folder = Path(self.view.name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        generation = folder / "generation_config.json"
        eos = (
            json.loads(generation.read_text())["eos_token_id"]
            if generation.is_file()
            else self.tokenizer.eos_token_id
        )
        self.eos = eos if isinstance(eos, list) else [eos]
        self.backend = backend
        large = (model_id == canonical("9b") and len(cards) == 1) or "27b-" in model_id
        args = SimpleNamespace(
            cards=cards,
            gpus=[c["index"] for c in cards],
            weights=folder,
            context=16384 if large else 24576,
            max_images=10,
            graph=True,
            fraction=0.944 if large else 0.68,
            cold=False,
            attention=None,
            ngram=None,
            capacity=2 if large else 4,
        )
        if tuning:
            for k, v in tuning.items():
                if k not in (
                    "graph",
                    "context",
                    "fraction",
                    "ngram",
                    "capacity",
                    "cold",
                    "fp8",
                ):
                    raise ValueError("Invalid engine option")
                setattr(args, k, v)
        if args.ngram and backend != "vllm":
            raise ValueError("The prompt-lookup option requires vLLM")
        if not (
            1024 <= args.context <= 65536
            and 0.1 <= args.fraction < 1
            and 1 <= args.capacity <= 4
        ):
            raise ValueError("Invalid engine resource limit")
        self.meta = {
            "model": spec["huggingface"],
            "backend": backend,
            "shards": {
                k: v["sha256"]
                for k, v in spec["files"].items()
                if k.endswith(".safetensors")
            },
            "dtype": "bfloat16",
            **conversion,
            "device": cards[0]["name"],
            "eos": self.eos,
            "devices": [c["index"] for c in cards],
            "context": args.context,
            "tensor_parallel": len(cards),
            "fraction": args.fraction,
            "graph": args.graph,
            "attention": "engine-selected",
            "prefix_cache": not args.cold,
            "ngram": args.ngram,
            "tokenizer": type(self.tokenizer).__name__,
            "serialized_tokenizer_view": bool(self.view),
            **{
                k: importlib.metadata.version(k)
                for k in ("torch", "transformers", backend)
            },
        }
        self.engine = (Vllm if backend == "vllm" else Sglang)(args)
        if (
            conversion
            and self.engine.options.get("quantization") != conversion["quantization"]
        ):
            self.engine.close()
            raise ValueError("Engine did not receive the requested quantization")

    async def warmup(self, *, cameras=False):
        """Trigger kernels before accepting a turn. No task, speech or scene inputs."""
        from PIL import Image

        records = []
        batches = [[], [Image.new("RGB", (448, 448), "#808080")]]
        if cameras:
            # Two different image hashes force both through the encoder. Go
            # past one 4096-token chunk without any real speech or scene.
            if self.meta["context"] < 8192:
                raise ValueError("Two-view warmup requires an 8192-token context")
            batches.append(
                [Image.new("RGB", (512, 512), c) for c in ("#777777", "#999999")]
            )
        for i, pictures in enumerate(batches):
            text = "Readiness check."
            if len(pictures) == 2:
                text += " test" * 4608
            content = [{"type": "image"} for _ in pictures] + [
                {"type": "text", "text": text}
            ]
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            started = now()
            output = None
            async with aclosing(
                self.engine.stream(
                    {"prompt": prompt, "images": pictures}, f"ready-{i}", 4
                )
            ) as stream:
                async for output in stream:
                    pass
            if not output or not output.get("token_ids"):
                raise RuntimeError("Engine did not return verifiable warm-up tokens")
            if (
                len(pictures) == 2
                and not 4096 < output.get("prompt_tokens", 0) < self.meta["context"]
            ):
                raise RuntimeError("Expected a long two-view warmup")
            records.append(
                {
                    "images": len(pictures),
                    **(
                        {"prompt_tokens": output["prompt_tokens"]}
                        if len(pictures) == 2
                        else {}
                    ),
                    "tokens": output["n"],
                    "elapsed_ms": round((now() - started) / 1e6, 3),
                }
            )
        self.meta["warmup"] = records

    def close(self):
        try:
            self.engine.close()
        finally:
            if self.view:
                self.view.cleanup()

    def decode(self, ids):
        return self.tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def prepare(self, request):
        messages, images = chat_inputs(request["messages"])
        if len(images) > 10 or not 1 <= request["limit"] <= 2048:
            raise ValueError("Image or token budget exceeded")
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=request["tools"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if prompt.count("<|image_pad|>") != len(images):
            raise ValueError("Prompt images do not match the wire order")
        return {"prompt": prompt, "images": images}

    async def reply(self, request, stop, send):
        """A token time is the host's receipt of the chunk carrying this ID.

        A speculative batch can contain multiple tokens at one timestamp.
        Completed messages use official token IDs including an engine's EOS
        even if the engine's text stream elides that delimiter.
        """
        start = now()
        q = await asyncio.to_thread(self.prepare, request)
        report = {
            "started_ns": start,
            "generation_ns": now(),
            "images": len(q["images"]),
            "backend": self.backend,
            "peak_bytes": None,
            "input_ids": None,
            "prompt_tokens": None,
            "clock": "host_chunk_arrival",
            "cache": None,
        }
        ids, times, pieces = [], [], []
        finish = prefix = None
        chunks = 0
        emitted = ""
        preview = Arguments() if request.get("tool_deltas") else None
        if not stop.is_set():
            stream = self.engine.stream(q, str(request["seq"]), request["limit"])
            async with aclosing(until_cancelled(stream, stop)) as output:
                async for item in output:
                    arrive = now()
                    if stop.is_set():
                        break
                    chunks += 1
                    observed = item["token_ids"]
                    if (
                        observed is None
                        or observed[: len(ids)] != ids
                        or item["n"] != len(observed)
                    ):
                        raise RuntimeError(
                            "Non-cumulative or unverifiable token stream"
                        )
                    finish = item["finish"]
                    report.update(
                        prompt_tokens=item.get("prompt_tokens"),
                        input_ids=item.get("input_ids"),
                        cache={"cached_tokens": item.get("cached_tokens")},
                    )
                    if request.get("api"):
                        ids = list(observed)
                        if preview is not None:
                            part = preview.update(self.decode(ids))
                            if part:
                                await send({"kind": "argument", "part": part})
                        elif not request["tools"]:
                            plain = self.decode(
                                ids[:-1] if ids and ids[-1] in self.eos else ids
                            ).rstrip("\ufffd")
                            if not plain.startswith(emitted):
                                raise ValueError("Unstable token stream")
                            if len(plain) > len(emitted):
                                await send(
                                    {"kind": "delta", "content": plain[len(emitted) :]}
                                )
                                emitted = plain
                        continue
                    for token in observed[len(ids) :]:
                        ids.append(token)
                        times.append(arrive)
                        piece = self.decode([token])
                        pieces.append(piece)
                        await send({"kind": "token", "token": token, "ns": arrive})
                        if "\n" in piece and not stop.is_set():
                            if request.get("live") or request.get("anticipate_sam"):
                                await send({"kind": "partial", "raw": self.decode(ids)})
                            if request.get("stream") and prefix is None:
                                prefix = motion_prefix(self.decode(ids))
                                if prefix is not None:
                                    await send(
                                        {
                                            "kind": "prefix",
                                            "code": prefix,
                                            "ns": now(),
                                            "tokens": len(ids),
                                        }
                                    )
        report.update(done_ns=now(), finish_reason=finish, chunks=chunks)
        raw = self.decode(ids)
        complete = bool(ids) and not stop.is_set() and finish == "stop"
        if request.get("api"):
            if preview and preview.emitted and not complete and not stop.is_set():
                raise ValueError("Incomplete streamed tool call")
            return await finish_chat(
                request,
                raw,
                emitted,
                complete,
                finish,
                report["prompt_tokens"] or 0,
                len(ids),
                stop,
                send,
            )
        try:
            message = decode_reply(raw, complete=complete)
        except ValueError as exc:
            report["envelope_error"] = str(exc)
            message = {"role": "assistant", "content": raw}
        return {
            "kind": "reply",
            "report": report,
            "prompt": q["prompt"],
            "raw": raw,
            "message": message,
            "complete": complete,
            "cancelled": stop.is_set(),
            "ids": ids,
            "times": times,
            "pieces": pieces,
        }


async def exchange(engine, reader, send, *, parallel=1, api=False):
    """Keep cancellation off the inference path, even during image prefill."""
    slots = asyncio.Semaphore(parallel)
    active = {}
    ended = asyncio.Event()
    faults = []

    async def process(request, seq, stop):
        async def publish(packet):
            await send(dict(packet, seq=seq))

        try:
            async with slots:
                reply = await engine.reply(request, stop, publish)
                if not api:
                    reply["report"]["cancel_seen_ns"] = getattr(stop, "seen", None)
                await publish(reply)
        except Exception as exc:  # noqa: BLE001 - isolate errors at the worker boundary
            if api:
                # Reject a bad request without disclosing worker details or
                # breaking other active streams on the same GPU.
                await publish({"kind": "error", "reason": "Model request failed"})
            else:
                faults.append(exc)
                ended.set()
        finally:
            active.pop(seq, None)

    async def receive():
        try:
            while line := await reader.readline():
                request = json.loads(line)
                seq = request["seq"]
                if request.get("cancel"):
                    if seq in active:
                        signal = active[seq][0]
                        if not signal.is_set():
                            signal.seen = now()
                            signal.set()
                    continue
                if seq in active or len(active) >= 16:
                    raise ValueError("Invalid worker sequence or queue size")
                stop = asyncio.Event()
                request["api"] = api
                active[seq] = stop, asyncio.create_task(process(request, seq, stop))
        finally:
            ended.set()

    pump = asyncio.create_task(receive())
    try:
        await ended.wait()
    finally:
        if not pump.done():
            pump.cancel()
        for event, _ in active.values():
            event.set()
        await asyncio.gather(
            *(task for _, task in active.values()), return_exceptions=True
        )
        with suppress(asyncio.CancelledError):
            await pump
    if faults:
        raise faults[0]


async def serve(fd):
    channel = socket.socket(fileno=fd)
    reader, writer = await asyncio.open_connection(sock=channel, limit=24 << 20)

    async def send(data):
        writer.write(
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode() + b"\n"
        )
        await writer.drain()

    engine = None
    try:
        options = json.loads(await reader.readline())
        api = options.pop("api", False)
        warm = options.pop("warmup", True)
        cameras = options.pop("warm_cameras", False)
        if cameras and (not warm or not api or options.get("backend") != "vllm"):
            raise ValueError("Two-view warmup requires a vLLM API worker")
        parallel = options.pop("parallel", 1)
        if not 1 <= parallel <= (4 if api else 1):
            raise ValueError("Invalid parallelism")
        if options.get("backend") == "transformers":
            if not api or parallel != 1:
                raise ValueError(
                    "The Transformers API uses one active decode per replica"
                )
            from .transformers_api import TransformersAPI

            engine = TransformersAPI(**options)
        else:
            engine = Native(**options)
        if cameras:
            await engine.warmup(cameras=True)
        elif warm:
            await engine.warmup()
        await send({"kind": "ready", **engine.meta})
        await exchange(engine, reader, send, parallel=parallel, api=api)
    except Exception as error:
        traceback.print_exc()
        with suppress(ConnectionError):
            await send(
                {
                    "kind": "error",
                    "reason": f"{type(error).__name__}: {str(error)[:500]}",
                }
            )
        raise
    finally:
        writer.close()
        if engine:
            engine.close()


if __name__ == "__main__":
    asyncio.run(serve(int(sys.argv[1])))
