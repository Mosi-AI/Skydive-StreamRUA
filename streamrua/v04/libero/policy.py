"""Isolated resident model process. No simulator modules, scoring or fixture data."""

from __future__ import annotations

import json
import os
import queue
import socket
import sys
import threading
import traceback
from contextlib import nullcontext
from pathlib import Path
from time import monotonic_ns as now

from ...bench.hf import _checkpoint
from ...bench.weights import _verify, manifest
from ...devices import confirm_idle
from ..contexts import attest
from .transport import chat_inputs, decode_reply, motion_prefix


class Engine:
    def __init__(
        self,
        model_id,
        weights,
        backend,
        attention="sdpa",
        host_embeddings=False,
        stable_vision=False,
        session_lookup=0,
        session_prefix=False,
        fused_linear=False,
    ):
        import torch
        import transformers

        from ...decode import Decoder
        from .cache import CameraCache, Prefix

        if backend not in {"eager", "graph", "cached"} or model_id not in {"4b", "9b"}:
            raise ValueError("This native worker supports 4B and 9B only")
        if attention not in {"sdpa", "flash_attention_2"}:
            raise ValueError("Unsupported attention implementation")
        if fused_linear and attention != "sdpa":
            raise ValueError("Use native SDPA with fused linear attention")
        if stable_vision and backend != "cached":
            raise ValueError("Independent vision encoding requires the cached backend")
        if session_prefix and (
            backend != "cached" or attention != "sdpa" or host_embeddings
        ):
            raise ValueError("Session prefix requires cached SDPA and GPU embeddings")
        if host_embeddings and (model_id != "9b" or backend != "cached"):
            raise ValueError("Host inputs require the native cached 9B model")
        self.history = None
        if session_lookup:
            from .session_lookup import ReplyHistory

            if backend != "cached" or attention != "sdpa" or host_embeddings:
                raise ValueError("Session lookup requires cached SDPA and GPU embeddings")
            self.history = ReplyHistory(session_lookup)
        folder = Path(weights)
        _checkpoint(folder)
        spec = manifest(model_id)
        for name, entry in spec["files"].items():
            _verify(folder / name, entry)
        torch.set_num_threads(2)
        local = {"local_files_only": True, "trust_remote_code": False}
        self.processor = transformers.AutoProcessor.from_pretrained(folder, **local)
        confirm_idle(1)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one isolated GPU")
        attest(os.environ["CUDA_VISIBLE_DEVICES"], 0)
        self.model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            folder,
            device_map={"": "cuda:0"},
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation=attention,
            **local,
        ).eval()
        self.backend = backend
        self.cached = backend == "cached"
        self.host_input = None
        if host_embeddings:
            from .host_embeddings import HostDecoder

            self.decoder = HostDecoder(self.model, graph=True, capacity=16384)
            self.host_input = self.decoder.embedding
            torch.cuda.empty_cache()
        elif session_lookup:
            from .session_lookup import decoder

            self.decoder = decoder(self.model, session_lookup, capacity=16384)
        else:
            self.decoder = Decoder(self.model, graph=True, capacity=16384)
        self.turn_cache = None
        if self.cached:
            self.camera = CameraCache(self.model, stable_vision=stable_vision)
            if session_prefix:
                from .session_prefix import SessionPrefix

                self.turn_cache = SessionPrefix(self.model, self.camera)
            self.decoder.actor_cache = self.turn_cache or Prefix(self.model)
        eos = self.model.generation_config.eos_token_id
        self.stops = eos if isinstance(eos, list) else [eos]
        self.meta = {
            "model": spec["huggingface"],
            "shards": {
                name: item["sha256"]
                for name, item in spec["files"].items()
                if name.endswith(".safetensors")
            },
            "backend": backend,
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "dtype": str(self.model.dtype),
            "attention": attention,
            "input_embedding_device": "cpu" if host_embeddings else "cuda",
            "stable_vision": stable_vision,
            "session_lookup": session_lookup,
            "session_prefix": session_prefix,
            "input_embedding_bytes": self.model.get_input_embeddings().weight.nbytes,
            "device": torch.cuda.get_device_name(0),
            "eos": self.stops,
        }
        if attention == "flash_attention_2":
            from importlib.metadata import version

            self.meta["flash_attn"] = version("flash-attn")
        if fused_linear:
            from . import kernels

            self.meta["fused_linear"] = kernels.inspect(self.model.model.language_model)

    def reply(self, request, stop, send):
        import torch

        messages, images = chat_inputs(request["messages"])
        tokenizer = self.processor.tokenizer
        report = {"started_ns": now(), "images": len(images)}
        options = {}
        if self.history is not None:
            options["previous"], report["lookup_history"] = self.history.start(request)
        if self.host_input is not None:
            staged, dynamic = self.host_input.staged_rows, self.host_input.dynamic_rows
        prompt = self.processor.apply_chat_template(
            messages,
            tools=request["tools"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        batch = self.processor(
            text=[prompt], images=images or None, return_tensors="pt"
        )
        tokens, cm = None, nullcontext()
        if self.cached and images:
            keys = self.camera.keys(batch)
            cm = self.camera.apply(keys, report)
            # Stop before the first user message so edits can reuse the
            # invariant system prefix despite a different history and pictures.
            ids = batch.input_ids[0].tolist()
            marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
            boundary = min(
                ids.index(marker),
                int(batch.mm_token_type_ids[0].nonzero()[0].item()) - 1,
            )
            n = boundary // 64 * 64
            if n and request["tools"]:
                tokens = tuple(ids[:n])
        if self.turn_cache is not None:
            if tokens:
                cm = self.turn_cache.request(
                    request["seq"], request["cache_owner"], keys, report
                )
            else:
                self.turn_cache.clear_turn()
        report["input_ids"] = batch.input_ids[0].tolist()
        report["prompt_tokens"] = len(report["input_ids"])
        limit = request["limit"]
        if report["prompt_tokens"] + limit > getattr(self, "context", 24576):
            raise ValueError("Conversation exceeds the configured memory budget")
        batch = batch.to(self.model.device)
        ids, times = [], []

        prefix = None

        def emit(token, ns):
            nonlocal prefix
            ids.append(token)
            times.append(ns)
            send({"kind": "token", "token": token, "ns": ns})
            if (
                (
                    request.get("live")
                    or request.get("anticipate_sam")
                    or request.get("stream")
                    and prefix is None
                )
                and not stop.is_set()
                and "\n" in tokenizer.decode([token], skip_special_tokens=False)
            ):
                raw = tokenizer.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                if request.get("live") or request.get("anticipate_sam"):
                    send({"kind": "partial", "raw": raw})
                if request.get("stream") and prefix is None:
                    prefix = motion_prefix(raw)
                    if prefix is not None:
                        send(
                            {
                                "kind": "prefix",
                                "code": prefix,
                                "ns": now(),
                                "tokens": len(ids),
                            }
                        )
            return stop.is_set()

        class Observe:
            first = True

            def put(self, value):
                if self.first:
                    self.first = False
                else:
                    emit(int(value.item()), now())

            def __call__(self, *args, **kwargs):
                return stop.is_set()

            def end(self):
                pass

        report["generation_ns"] = now()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), cm:
            if stop.is_set():
                report["backend"] = "cancelled_before_prefill"
            elif self.backend == "eager":
                observer = Observe()
                full = self.model.generate(
                    **batch,
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=limit,
                    streamer=observer,
                    stopping_criteria=[observer],
                )
                if full[0, report["prompt_tokens"] :].tolist() != ids:
                    raise ValueError(
                        "HF token observer disagrees with the final sequence"
                    )
                report["backend"] = "hf_generate"
            else:
                result = self.decoder.generate(
                    batch,
                    limit=limit,
                    stop_ids=self.stops,
                    on_token=emit,
                    fixed_tokens=tokens,
                    **options,
                )
                if result.pop("ids") != ids or result.pop("t_ns") != times:
                    raise ValueError(
                        "Decoder observer disagrees with the final sequence"
                    )
                report.update(result)
        # Only cancellations observed before the terminal point can have
        # stopped generation. A cancellation during detokenization is too late.
        cancelled = (
            stop.is_set()
            and len(ids) < limit
            and (not ids or ids[-1] not in self.stops)
        )
        report["cancel_seen_ns"] = getattr(stop, "seen_ns", None)
        report["done_ns"] = now()
        report["peak_bytes"] = torch.cuda.max_memory_allocated()
        if self.host_input is not None:
            report["host_dynamic_rows"] = self.host_input.dynamic_rows - dynamic
            report["host_staged_rows"] = self.host_input.staged_rows - staged
        decode = lambda values: tokenizer.decode(
            values, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        raw = decode(ids)
        complete = bool(ids) and ids[-1] in self.stops and not cancelled
        try:
            message = decode_reply(raw, complete=complete)
        except ValueError as exc:
            report["envelope_error"] = str(exc)
            message = {"role": "assistant", "content": raw}
        reply = {
            "kind": "reply",
            "report": report,
            "prompt": prompt,
            "raw": raw,
            "message": message,
            "complete": complete,
            "cancelled": cancelled,
            "ids": ids,
            "times": times,
            "pieces": [decode([i]) for i in ids],
        }
        if self.history is not None:
            self.history.finish(request, reply)
        if self.turn_cache is not None:
            self.turn_cache.finish(reply)
        return reply


def main():
    # The descriptor is inherited by this child only. No service port or file
    # path controlled by a model is exposed to the host.
    sock = socket.socket(fileno=int(sys.argv[1]))
    source = sock.makefile("rb")
    jobs = queue.Queue()
    cancelled = {}
    lock = threading.Lock()

    def send(data):
        sock.sendall(
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode() + b"\n"
        )

    def receive():
        try:
            for line in source:
                request = json.loads(line)
                seq = request["seq"]
                with lock:
                    if request.get("cancel"):
                        if seq in cancelled and not cancelled[seq].is_set():
                            cancelled[seq].seen_ns = now()
                            cancelled[seq].set()
                    else:
                        cancelled[seq] = threading.Event()
                        jobs.put((request, cancelled[seq]))
        finally:
            with lock:
                for stop in cancelled.values():
                    stop.set()
            jobs.put(None)

    try:
        engine = Engine(**json.loads(source.readline()))
        send({"kind": "ready", **engine.meta})
        threading.Thread(target=receive, daemon=True).start()
        while (item := jobs.get()) is not None:
            request, stop = item
            seq = request["seq"]

            def respond(data, seq=seq):
                send(dict(data, seq=seq))

            respond(engine.reply(request, stop, respond))
            with lock:
                cancelled.pop(seq)
    except Exception as exc:
        traceback.print_exc()
        send({"kind": "error", "reason": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        source.close()
        sock.close()


if __name__ == "__main__":
    main()
