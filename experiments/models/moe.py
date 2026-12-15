"""Stream the pinned BF16 Qwen4 MoE into four layer partitions.

The checkpoint has a duplicated language prefix, independent expert matrices
and 128 row shards of the n-gram table. Map every source exactly once and fail
on any unexpected name or shape. The host reads only selected table rows from
a private file mapping and sends those vectors to the first GPU.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
from time import monotonic_ns

LANG = "model.language_model."
LAYERS = LANG + "layers."
TABLE = "ple.ple_embedding.ngram_embedding.weight"


def placement(name):
    if name.endswith(TABLE):
        return "cpu"
    if name.startswith(LAYERS):
        layer = int(name.removeprefix(LAYERS).split(".", 1)[0])
        if not 0 <= layer < 40:
            raise ValueError("Unexpected decoder depth")
        return "cuda:" + str(layer // 10)
    if name.startswith((LANG + "hyper_connection_mixer.", "lm_head.")):
        return "cuda:3"
    if name.startswith(("model.visual.", LANG + "embed_tokens.", LANG + "rotary_emb.")):
        return "cuda:0"
    raise ValueError("No placement for " + name)


def parts(name, shape):
    """Yield exact destination slices with their source names and shapes."""
    key = LANG + name if name.startswith(LANG) else name
    if key.endswith(TABLE):
        if shape[0] % 128:
            raise ValueError("Uneven embedding shards")
        size = shape[0] // 128
        for i in range(128):
            yield (
                (slice(i * size, (i + 1) * size),),
                key.removesuffix("weight") + f"shard_{i}.weight",
                (size, shape[1]),
            )
    elif ".experts." in key:
        prefix, suffix = key.split(".experts.")
        count, rows, cols = shape
        for i in range(count):
            stem = prefix + f".experts.{i}."
            if suffix == "gate_up_proj" and rows % 2 == 0:
                split = rows // 2
                yield (i, slice(0, split)), stem + "gate_proj.weight", (split, cols)
                yield (i, slice(split, rows)), stem + "up_proj.weight", (split, cols)
            elif suffix == "down_proj":
                yield (i,), stem + "down_proj.weight", (rows, cols)
            else:
                raise ValueError("Unknown expert projection")
    else:
        yield (), key, tuple(shape)


def layout(model, headers):
    """Check the complete mapping before allocating parameter memory."""
    seen = set()
    jobs = []
    for name, tensor in model.state_dict().items():
        shape = tuple(tensor.shape)
        device = placement(name)
        pieces = []
        for index, source, expected in parts(name, shape):
            if source in seen or source not in headers:
                raise ValueError("Duplicate or missing tensor " + source)
            if tuple(headers[source]["shape"]) != expected:
                raise ValueError("Bad shape " + source)
            dtype = (
                "I64"
                if name.endswith(
                    (
                        "layer_multipliers",
                        "ngram_heads_vocab_sizes",
                        "ngram_heads_offsets",
                    )
                )
                else "BF16"
            )
            if headers[source]["dtype"] != dtype:
                raise ValueError("Bad dtype " + source)
            seen.add(source)
            pieces.append((index, source))
        jobs.append((name, shape, device, dtype, pieces))
    if len(seen) != len(headers):
        raise ValueError("Unconsumed checkpoint tensors")
    return jobs


def empty_model(folder):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    if config.model_type != "qwen4_moe" or config.text_config.num_hidden_layers != 40:
        raise ValueError("Incompatible Qwen4 configuration")
    with init_empty_weights():
        model = Qwen4MoeForConditionalGeneration(config)
    return model


def row_offsets(shape, pieces, metadata):
    """Resolve logical shard numbers to byte positions in the verified file.

    In this checkpoint shard 10 follows shard 1. Never infer the file order
    from the spelling of the keys or reshape the file into logical order.
    """
    if len(pieces) != 128 or len(shape) != 2 or shape[0] % 128:
        raise ValueError("Unexpected n-gram table geometry")
    rows = shape[0] // 128
    span = 2 * rows * shape[1]
    source = []
    for i, (index, name) in enumerate(pieces):
        entry = metadata[name]
        left, right = entry["data_offsets"]
        if (
            index != (slice(i * rows, (i + 1) * rows),)
            or tuple(entry["shape"]) != (rows, shape[1])
            or entry["dtype"] != "BF16"
            or left < 0
            or left % 2
            or right - left != span
        ):
            raise ValueError("Invalid n-gram shard")
        source.append(left)
    first = min(source)
    if sorted(source) != [first + i * span for i in range(128)]:
        raise ValueError("Expected contiguous n-gram shards")
    return first, [
        (address - first) // (2 * shape[1]) - i * rows
        for i, address in enumerate(source)
    ]


def mapped_table(file, shape, pieces):
    """Return a BF16 file view and an implicit row permutation for inference.

    The mapping is private and never written to disk. Attach the returned hook
    only to the embedding layer, after validating all shard names and hashes.
    """
    import torch

    with file.open("rb") as src:
        header = int.from_bytes(src.read(8), "little")
        if not 0 < header <= 8 << 20 or header % 2:
            raise ValueError("Invalid safetensors header length")
        metadata = json.loads(src.read(header))
    offset, shifts = row_offsets(shape, pieces, metadata)
    position = (8 + header + offset) // 2
    count = shape[0] * shape[1]
    if (position + count) * 2 > file.stat().st_size:
        raise ValueError("Truncated n-gram table")
    mapped = torch.from_file(
        str(file),
        shared=False,
        size=position + count,
        dtype=torch.bfloat16,
        device="cpu",
    )
    data = mapped.narrow(0, position, count).view(shape)
    shifts = torch.tensor(shifts, dtype=torch.int64, device="cpu")
    rows = shape[0] // len(shifts)

    def translate(module, args):
        del module
        (ids,) = args
        group = torch.div(ids.reshape(-1), rows, rounding_mode="floor")
        return (ids + shifts.index_select(0, group).view_as(ids),)

    return data, translate


def read_weights(model, folder, *, cpu=False):
    import torch
    from safetensors import safe_open
    from .identity import Profile

    sources = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if set(sources.values()) != set(Profile("35b").weights):
        raise ValueError("Unexpected set of shards")
    with ExitStack() as stack:
        files = {
            f: stack.enter_context(safe_open(folder / f, framework="pt", device="cpu"))
            for f in sorted(set(sources.values()))
        }
        headers = {}
        for f, reader in files.items():
            for key in reader.keys():
                if sources.get(key) != f or key in headers:
                    raise ValueError("Mismatched weight index")
                view = reader.get_slice(key)
                headers[key] = dict(shape=view.get_shape(), dtype=view.get_dtype())
        if headers.keys() != sources.keys():
            raise ValueError("Incomplete index")
        jobs = layout(model, headers)
        for name, shape, device, dtype, pieces in jobs:
            path, attr = name.rsplit(".", 1)
            parent = model.get_submodule(path)
            if name.endswith(TABLE):
                locations = {sources[key] for _, key in pieces}
                if len(locations) != 1:
                    raise ValueError("The n-gram table must reside in a single file")
                tensor, hook = mapped_table(folder / locations.pop(), shape, pieces)
                parent.register_forward_pre_hook(hook)
            else:
                tensor = torch.empty(
                    shape,
                    device="cpu" if cpu else device,
                    dtype=torch.bfloat16 if dtype == "BF16" else torch.long,
                )
                for index, key in pieces:
                    tensor[index].copy_(files[sources[key]].get_tensor(key))
            if attr in parent._parameters:
                parent.register_parameter(
                    attr, torch.nn.Parameter(tensor, requires_grad=False)
                )
            else:
                parent.register_buffer(attr, tensor)
    # Restore nonpersistent RoPE tables, preserving the upstream float32 dtype.
    for name, tensor in list(model.named_buffers()):
        target = "cpu" if cpu else placement(name)
        if str(tensor.device) != target:
            path, attr = name.rsplit(".", 1)
            setattr(model.get_submodule(path), attr, tensor.to(target))
    if any(
        str(p.device) != ("cpu" if cpu else placement(n))
        for n, p in model.named_parameters()
    ):
        raise RuntimeError("Incorrect partition after loading weights")


class Route:
    """Copy each mask and positional embedding once per forward and device.

    Each decoder layer owns its own cache tensors. Moving the entire DynamicCache
    to a different GPU at every boundary would defeat that property.
    """

    def __init__(self, device):
        self.device = device
        self.kwargs = {}

    def first(self, module, args, kwargs):
        del module
        self.kwargs = {}
        for k in ("attention_mask", "conv_mask", "position_embeddings"):
            x = kwargs.get(k)
            if x is not None:
                self.kwargs[k] = (
                    tuple(t.to(self.device) for t in x)
                    if isinstance(x, tuple)
                    else x.to(self.device)
                )
        return (args[0].to(self.device), *args[1:]), {**kwargs, **self.kwargs}

    def rest(self, module, args, kwargs):
        del module
        return args, {**kwargs, **self.kwargs}


class Decoder:
    """Use the upstream incremental cache and expose each generated token."""

    def __init__(self, model):
        self.model = model

    def generate(
        self, batch, limit=180, stop_ids=(), on_token=None, *, fixed_tokens=None
    ):
        import torch

        if fixed_tokens is not None or limit < 1 or batch["input_ids"].shape[0] != 1:
            raise ValueError("Expected an uncached, unpadded single prompt")
        ids, times = [], []
        with torch.inference_mode():
            self.model.model.rope_deltas = None
            out = self.model(**batch, use_cache=True, logits_to_keep=1)
            reason = "limit"
            for _ in range(limit):
                tok = int(out.logits[0, -1].argmax().item())
                stamp = monotonic_ns()
                ids.append(tok)
                times.append(stamp)
                if on_token and on_token(tok, stamp):
                    reason = "callback"
                    break
                if tok in stop_ids:
                    reason = "stop_id"
                    break
                if len(ids) < limit:
                    token = batch["input_ids"].new_full((1, 1), tok)
                    out = self.model(
                        input_ids=token,
                        cache=out.cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
        return dict(
            ids=ids,
            t_ns=times,
            backend="qwen4_dynamic",
            fallback=None,
            cache=None,
            prompt_tokens=batch["input_ids"].shape[1],
            capacity=None,
            stop_reason=reason,
        )


def load(folder, *, cpu=False):
    model = empty_model(folder)
    read_weights(model, Path(folder), cpu=cpu)
    if not cpu:
        for i in range(1, 4):
            route = Route(f"cuda:{i}")
            for j in range(10):
                model.model.language_model.layers[10 * i + j].register_forward_pre_hook(
                    route.first if j == 0 else route.rest, with_kwargs=True
                )
    model.streamrua_prefix = "off"
    model.streamrua_structured = True
    model.streamrua_graph = model.vision_batch = model.vision_graph = None
    model.arm_decoder = Decoder(model)
    model.actor_tokens = None
    return model.eval()
