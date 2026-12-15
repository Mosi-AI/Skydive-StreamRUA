"""Check Qwen4 table lookups against individual safetensors slices on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.models.download import default_dir, check
from experiments.models.identity import Profile
from experiments.models.moe import TABLE, mapped_table, parts, LAYERS


def verify(folder):
    import torch
    from safetensors import safe_open

    torch.set_num_threads(1)
    check(folder, "35b", quiet=True)
    weights = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    names = [n for n in weights if ".ngram_embedding.shard_" in n]
    files = {weights[n] for n in names}
    if len(files) != 1 or len(names) != 128:
        raise ValueError("Unexpected n-gram shard set")
    file = folder / files.pop()
    with safe_open(file, framework="pt", device="cpu") as original:
        rows, width = original.get_slice(names[0]).get_shape()
        shape = (128 * rows, width)
        pieces = [(idx, key) for idx, key, _ in parts(LAYERS + "1." + TABLE, shape)]
        begin = time.monotonic_ns()
        weight, lookup = mapped_table(file, shape, pieces)
        layer = torch.nn.Embedding.from_pretrained(weight, freeze=True)
        layer.register_forward_pre_hook(lookup)
        ready = time.monotonic_ns()
        if layer.weight.data_ptr() != weight.data_ptr():
            raise ValueError("Mapping was copied")
        indices = [0, 1, rows // 2, rows - 2, rows - 1]
        g = torch.Generator().manual_seed(17)
        indices += torch.randint(2, rows - 2, (27,), generator=g).tolist()
        expected, ids = [], []
        for i, (_, key) in enumerate(pieces):
            source = original.get_slice(key)
            for n in indices:
                expected.append(source[n : n + 1])
                ids.append(n + i * rows)
        expected = torch.cat(expected)
        ids = torch.tensor(ids).reshape(1, -1, 16)
        for i in (1, ids.shape[1]):
            output = layer(ids[:, :i]).reshape(-1, width)
            if not torch.equal(output, expected[: i * 16]):
                raise ValueError("Lookup differs from reference slices")
        digest = hashlib.sha256(
            expected.view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        return dict(
            model=Profile("35b").name,
            weights_sha256=Profile("35b").sha256,
            torch=torch.__version__,
            shards=len(pieces),
            rows=shape[0],
            dimension=width,
            fixture_rows=len(expected),
            bytes=weight.numel() * weight.element_size(),
            setup_ms=(ready - begin) / 1e6,
            sampled_sha256=digest,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=default_dir("35b"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = json.dumps(verify(args.folder), indent=2)
    if args.output:
        with args.output.open("x") as f:
            print(result, file=f)
    print(result)
