"""Single-observation, offline Hugging Face image-to-text inference."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import queue
import subprocess
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic_ns

from . import MAX_COMPLETION_TOKENS, weights


def _checkpoint(path):
    """Never let an index select pickle weights or files outside the snapshot."""
    if (path / "adapter_config.json").exists():
        raise ValueError("Use a complete local VLM, not an adapter")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(
            Path(name).name != name or not name.endswith(".safetensors")
            for name in shards
        ):
            raise ValueError(f"Unsafe safetensors index in {path}")
    elif not (path / "model.safetensors").is_file():
        raise ValueError(f"A safetensors checkpoint is required at {path}")


def _input_info(batch):
    ids = batch["input_ids"][0].tolist()
    result = {
        "tokens_in": len(ids),
        "input_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "pixel_values_shape": list(batch["pixel_values"].shape),
    }
    if "image_grid_thw" in batch:
        result["image_grid_thw"] = batch["image_grid_thw"].tolist()
    return result


def _split(delta):
    """A token can include multiple line breaks and part of the next line."""
    while "\n" in delta:
        line, _, delta = delta.partition("\n")
        yield line + "\n"
    if delta:
        yield delta


class _Tokens:
    """HF streamer and stopping criterion for a single unpadded chat."""

    def __init__(self, tokenizer, cancel, closed, turn):
        self.tokenizer = tokenizer
        self.cancel = cancel
        self.closed = closed
        self.turn = turn
        self.events = queue.SimpleQueue()
        self.stop = threading.Event()
        self.consumed = threading.Event()
        self.prompt = True
        self.sent = ""

    def __call__(self, *args, **kwargs):
        return self.cancel.is_set() or self.stop.is_set() or self.closed.is_set()

    def put(self, value):
        # generate() sends the full input_ids before the first prediction.
        if self.prompt:
            self.prompt = False
            return
        for token in value.reshape(-1).tolist():
            if self():
                return
            self.turn["token_ns"].append(monotonic_ns())
            self.turn["ids"].append(token)
            self._emit(final=False)

    def _emit(self, final):
        # Decode in context so byte-level tokens split across UTF-8 boundaries
        # and tokens with a leading space survive without any word buffering.
        text = self.tokenizer.decode(
            self.turn["ids"],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        self.emit(text, final)

    def emit(self, text, final):
        if not final:
            text = text.rstrip("\ufffd")
        if not text.startswith(self.sent):
            raise ValueError("Tokenizer changed an already emitted text prefix")
        for delta in _split(text[len(self.sent) :]):
            if self():
                break
            self.consumed.clear()
            self.events.put(delta)
            # Do not let a fast producer run past a consumer cancelling at a
            # newline. close() can also stop a suspended iterator.
            while not self() and not self.consumed.wait(0.02):
                pass
        self.sent = text

    def end(self):
        if self.turn["ids"] and not self():
            self._emit(final=True)


def _image_batch(processor, prompt, path):
    from PIL import Image

    # No filenames, EXIF, scene metadata or earlier turns enter the chat.
    content = [{"type": "image"}, {"type": "text", "text": prompt}]
    template = getattr(processor, "chat_template", None)
    template_options = (
        {"enable_thinking": False}
        if isinstance(template, str) and "enable_thinking" in template
        else {}
    )
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        **template_options,
    )
    with Image.open(path) as source, source.convert("RGB") as rgb:
        rgb.info.clear()
        return processor(text=[text], images=[rgb], return_tensors="pt")


# Direct transformer stacks only. Avoid hooks on projections, experts and
# Qwen3-VL's deepstack mergers. Unknown architectures keep token-level stops.
_BLOCK_STACKS = (
    "visual.blocks",
    "vision_tower.encoder.layer",
    "vision_model.encoder.layers",
    "language_model.layers",
    "text_model.layers",
)


@contextmanager
def _interruptible_forward(model, stream):
    """Interrupt only this request, between completed vision or decoder blocks."""
    import torch

    class Cancelled(Exception):
        pass

    def before_block(_module, _args):
        if stream():
            raise Cancelled

    seen = set()
    with ExitStack() as hooks:
        for path in _BLOCK_STACKS:
            stack = getattr(model, "model", None)
            for field in path.split("."):
                stack = getattr(stack, field, None)
            if stack is None or not isinstance(stack, torch.nn.ModuleList):
                continue
            for block in stack:
                if len(seen) >= 256:
                    break
                if id(block) not in seen:
                    seen.add(id(block))
                    hooks.callback(block.register_forward_pre_hook(before_block).remove)
        try:
            yield
        except Cancelled:
            # Only our private hook can raise this request-local exception.
            # Real model errors propagate even when cancellation races a failure.
            stream.stop.set()


class HF:
    """Load one local model. Reuse weights, never a previous request's KV cache."""

    def __init__(self, model: str, device: str = "cpu", **kwargs):
        self._closed = threading.Event()
        self._state = threading.Lock()
        self._worker = None
        self._q4 = None
        self._model = self._processor = None
        self.turn = {}
        model = os.fspath(model)
        self.device = device
        if "max_new_tokens" in kwargs and "max_tokens" in kwargs:
            raise TypeError("Specify only one token limit")
        self.limit = kwargs.pop("max_new_tokens", kwargs.pop("max_tokens", MAX_COMPLETION_TOKENS))
        dtype = kwargs.pop("dtype", "bfloat16")
        threads = kwargs.pop("threads", None)
        verify = kwargs.pop("verify", False)
        if kwargs:
            raise TypeError(f"Unsupported HF options: {sorted(kwargs)}")
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if threads is not None and (type(threads) is not int or threads < 1):
            raise ValueError("threads must be a positive integer")
        path = weights.resolve(model)
        key = weights.ALIASES.get(model.lower())
        if key:
            weights.check(key, metadata_only=not verify)
        elif verify:
            raise ValueError(
                "No pinned manifest for a local directory. Supply a model alias to verify."
            )
        _checkpoint(path)
        config = json.loads((path / "config.json").read_text())
        self.metadata = {
            "provider": "hf",
            "model": key or str(path),
            "requested_model": model,
            "path": str(path),
            "device": device,
            "max_new_tokens": self.limit,
            "model_type": config.get("model_type"),
            "trust_remote_code": False,
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
        }
        if key:
            spec = weights.manifest(key)
            shards = {
                n: s["sha256"]
                for n, s in spec["files"].items()
                if n.endswith(".safetensors")
            }
            digest = (
                next(iter(shards.values()))
                if len(shards) == 1
                else hashlib.sha256(
                    json.dumps(shards, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
            )
            self.metadata.update(
                repository=spec["modelscope"],
                revision=spec["revision"],
                huggingface=spec["huggingface"],
                hf_revision=spec["hf_revision"],
                shard_sha256=shards,
                weights_sha256=digest,
                verification="sha256" if verify else "metadata_sha256_and_shard_sizes",
            )
        else:
            self.metadata["verification"] = "local_unpinned"
        if (
            config.get("model_type") == "qwen4_moe"
            and (path / "tiktoken.model").is_file()
        ):
            if device != "cpu" or str(dtype) not in (
                "bfloat16",
                "bf16",
                "torch.bfloat16",
            ):
                raise ValueError("Use CPU BF16 for the Fast-RUA Qwen4 35B checkpoint")
            self._q4 = _Qwen4(path, threads or 8)
            self.metadata.update(self._q4.meta)
        else:
            self._load(path, dtype, threads)

    def _load(self, path, dtype, threads):
        import torch
        import transformers

        if threads is not None:
            torch.set_num_threads(threads)
        dtype = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
        }.get(dtype, dtype)
        if dtype not in (torch.bfloat16, torch.float32, torch.float16):
            raise ValueError("Use bfloat16, float32 or float16")
        options = {"local_files_only": True, "trust_remote_code": False}
        self._processor = transformers.AutoProcessor.from_pretrained(path, **options)
        self._model = transformers.AutoModelForImageTextToText.from_pretrained(
            path,
            **options,
            use_safetensors=True,
            dtype=dtype,
            device_map={"": self.device},
        ).eval()
        tokenizer = self._processor.tokenizer
        # Some Qwen releases only set end-of-text in the model config while
        # the chat tokenizer uses a separate end-of-turn token.
        eos = self._model.generation_config.eos_token_id
        stops = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        stops.append(tokenizer.eos_token_id)
        self._stops = list(dict.fromkeys(x for x in stops if x is not None))
        self.metadata.update(
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            processor=type(self._processor).__name__,
            architecture=type(self._model).__name__,
            dtype=str(self._model.dtype),
            threads=torch.get_num_threads(),
            eos_token_id=self._stops,
        )

    def _generate(self, prompt, image, stream):
        try:
            if self._q4 is not None:
                self._q4.generate(prompt, image, self.limit, stream)
                return
            import torch

            with torch.inference_mode():
                if stream():
                    return
                batch = _image_batch(self._processor, prompt, image)
                stream.turn.update(_input_info(batch))
                if not stream():
                    with _interruptible_forward(self._model, stream):
                        self._model.generate(
                            **batch.to(self.device),
                            do_sample=False,
                            top_k=None,
                            top_p=None,
                            temperature=None,
                            num_beams=1,
                            use_cache=True,
                            max_new_tokens=self.limit,
                            streamer=stream,
                            stopping_criteria=[stream],
                            eos_token_id=self._stops or None,
                            pad_token_id=self._processor.tokenizer.pad_token_id,
                        )
        except BaseException as error:  # noqa: BLE001 - re-raised by the iterator
            stream.events.put(error)
        finally:
            stream.events.put(None)

    def stream(
        self, prompt: str, image: Path, cancel: threading.Event
    ) -> Iterator[str]:
        with self._state:
            if self._closed.is_set():
                raise RuntimeError("HF is closed")
            if self._worker is not None:
                raise RuntimeError("One active request per HF instance")
            self.turn = {"ids": [], "token_ns": [], "status": "cancelled"}
            if cancel.is_set():
                return
            self.turn["status"] = "running"
            tokenizer = None if self._q4 else self._processor.tokenizer
            stream = _Tokens(tokenizer, cancel, self._closed, self.turn)
            worker = threading.Thread(
                target=self._generate, args=(prompt, image, stream), daemon=True
            )
            worker.start()
            self._worker = worker
        try:
            while True:
                item = stream.events.get()
                if isinstance(item, BaseException):
                    self.turn["status"] = "error"
                    raise item
                if stream():
                    return
                if item is None:
                    self.turn["status"] = "completed"
                    ids = self.turn["ids"]
                    if ids and ids[-1] in self.metadata["eos_token_id"]:
                        self.turn["finish_reason"] = "eos"
                    elif len(ids) >= self.limit:
                        self.turn["finish_reason"] = "length"
                    else:
                        self.turn["finish_reason"] = "stop"
                    return
                yield item
                stream.consumed.set()
        finally:
            stream.stop.set()
            stream.consumed.set()
            worker.join()
            with self._state:
                if self.turn["status"] == "running":
                    self.turn["status"] = "cancelled"
                self._worker = None

    def close(self):
        with self._state:
            if self._closed.is_set():
                return
            self._closed.set()
            if self._worker is not None:
                self._worker.join()
                if self.turn["status"] == "running":
                    self.turn["status"] = "cancelled"
            if self._q4:
                self._q4.close()
            self._model = self._processor = None
        gc.collect()
        if self.device.startswith("cuda"):
            import torch

            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()


def _qwen4_python():
    """Follow the runtime selection used by tools/setup_bench_hf.sh."""
    override = os.getenv("STREAMRUA_BENCH_Q4_PY")
    if override:
        return Path(override).expanduser().absolute()
    local = Path(__file__).resolve().parents[2] / ".local"
    private = Path(os.getenv("STREAMRUA_HOME") or local) / "q4/bin/python"
    if os.access(private, os.X_OK):
        return private.absolute()
    return Path.home() / "local/streamrua/options/q4/bin/python"


class _Qwen4:
    """Keep Qwen4's newer Transformers and torch out of the dense runtime."""

    def __init__(self, path, threads):
        for name, entry in weights.manifest("35b")["files"].items():
            if not name.endswith(".safetensors"):
                weights._verify(path / name, entry)
        runtime = _qwen4_python()
        if not runtime.is_file():
            raise FileNotFoundError(f"Missing isolated Qwen4 Python {runtime}")
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            PYTHONNOUSERSITE="1",
            PYTHONPATH="",
            TIKTOKEN_CACHE_DIR="",
        )
        self.process = subprocess.Popen(
            [str(runtime), "-Bu", "-m", "streamrua.bench.hf"],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf8",
        )
        try:
            self.send(json.dumps({"folder": str(path), "threads": threads}))
            self.meta = self.recv()
        except BaseException:
            self.close()
            raise

    def send(self, line):
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def recv(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(
                f"Qwen4 worker disconnected (exit {self.process.poll()})"
            )
        return json.loads(line)

    def generate(self, prompt, image, limit, stream):
        if stream():
            return
        self.send(json.dumps([prompt, str(Path(image).resolve()), limit]))
        text = ""
        while (record := self.recv()) is not None:
            if isinstance(record, dict):
                if "error" in record:
                    raise RuntimeError(record["error"])
                stream.turn.update(record)
                self.send("stop" if stream() else "next")
                continue
            token, stamp, text = record
            if not stream():
                stream.turn["ids"].append(token)
                stream.turn["token_ns"].append(stamp)
                stream.emit(text, final=False)
            self.send("stop" if stream() else "next")
        if not stream():
            stream.emit(text, final=True)

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


class _Qwen4Image:
    """Single-image Qwen4 chat using the data files only. No checkpoint Python."""

    def __init__(self, path):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
        from transformers import Qwen2VLImageProcessor

        cfg = json.loads((path / "tokenizer_config.json").read_text())
        visual = json.loads((path / "processor_config.json").read_text())
        self.images = Qwen2VLImageProcessor.from_dict(visual["image_processor"])
        self.base = load_tiktoken_bpe(str(path / "tiktoken.model"))
        self.special = {
            v["content"]: int(k) for k, v in cfg["added_tokens_decoder"].items()
        }
        self.codec = tiktoken.Encoding(
            name="qwen4",
            pat_str=cfg["pretokenize_regex"],
            mergeable_ranks=self.base,
            special_tokens=self.special,
        )
        self.eos = json.loads((path / "generation_config.json").read_text())[
            "eos_token_id"
        ]

    def ids(self, prompt, count):
        def control(text):
            return self.codec.encode(text, allowed_special="all")

        header = control(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\n<|vision_start|>"
        )
        trailer = control("<|im_end|>\n<|im_start|>assistant\n<think></think>")
        image = [self.special["<|image_pad|>"]] * count + [
            self.special["<|vision_end|>"]
        ]
        return header + image + self.codec.encode_ordinary(prompt) + trailer

    def batch(self, prompt, image):
        import torch
        from PIL import Image

        with Image.open(image) as source, source.convert("RGB") as rgb:
            rgb.info.clear()
            batch = self.images(images=[rgb], return_tensors="pt")
        count = int(batch["image_grid_thw"].prod()) // self.images.merge_size**2
        ids = torch.tensor([self.ids(prompt, count)], dtype=torch.long)
        batch.update(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            mm_token_type_ids=ids.eq(self.special["<|image_pad|>"]).long(),
        )
        return batch


def _qwen4_model(folder):
    """Map the 41 GB table. Stream expert slices directly into BF16 parameters."""
    import torch
    from safetensors import safe_open

    from experiments.models import moe

    model = moe.empty_model(folder)
    index = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    # Using pread instead of keeping all input tensors resident avoids a second
    # full copy of the expert weights during the projection merge.
    with ExitStack() as stack:
        files = {
            name: stack.enter_context(
                safe_open(folder / name, framework="pt", backend="pread")
            )
            for name in set(index.values())
        }
        headers = {}
        for name, file in files.items():
            for key in file.keys():  # noqa: SIM118 - safe_open has no iterator
                if index.get(key) != name or key in headers:
                    raise ValueError(f"Incorrect tensor index for {key}")
                view = file.get_slice(key)
                headers[key] = {"shape": view.get_shape(), "dtype": view.get_dtype()}
        for name, shape, _, dtype, pieces in moe.layout(model, headers):
            parent, field = name.rsplit(".", 1)
            module = model.get_submodule(parent)
            if name.endswith(moe.TABLE):
                (filename,) = {index[key] for _, key in pieces}
                tensor, translate = moe.mapped_table(folder / filename, shape, pieces)
                module.register_forward_pre_hook(translate)
            else:
                tensor = torch.empty(
                    shape, dtype=torch.bfloat16 if dtype == "BF16" else torch.long
                )
                for dest, key in pieces:
                    tensor[dest].copy_(files[index[key]].get_tensor(key))
            if field in module._parameters:
                tensor = torch.nn.Parameter(tensor, requires_grad=False)
            setattr(module, field, tensor)
    if any(t.is_meta for t in model.state_dict().values()):
        raise RuntimeError("Qwen4 model contains uninitialized tensors")
    return model.eval()


def _qwen4_worker():
    """Run only project code and installed libraries in the isolated Qwen4 Python."""
    import sys

    import torch
    import transformers

    from experiments.models.moe import Decoder

    def send(record):
        print(json.dumps(record), flush=True)

    config = json.loads(sys.stdin.readline())
    torch.set_num_threads(config["threads"])
    folder = Path(config["folder"])
    processor = _Qwen4Image(folder)
    model = _qwen4_model(folder)
    decoder = Decoder(model)
    send(
        {
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "processor": "Qwen2VLImageProcessor + tiktoken",
            "architecture": type(model).__name__,
            "dtype": str(model.dtype),
            "threads": torch.get_num_threads(),
            "eos_token_id": processor.eos,
        }
    )
    for request in sys.stdin:
        prompt, image, limit = json.loads(request)
        tokens = []

        def emit(token, stamp, tokens=tokens):
            if token < len(processor.base):
                tokens.append(token)
            send([token, stamp, processor.codec.decode(tokens)])
            return sys.stdin.readline() != "next\n"

        try:
            with torch.inference_mode():
                batch = processor.batch(prompt, image)
                send(_input_info(batch))
                if sys.stdin.readline() == "next\n":
                    decoder.generate(
                        batch, limit=limit, stop_ids=processor.eos, on_token=emit
                    )
                del batch
            send(None)
        except (ValueError, RuntimeError, OSError) as error:
            send({"error": str(error)})


if __name__ == "__main__":
    _qwen4_worker()
