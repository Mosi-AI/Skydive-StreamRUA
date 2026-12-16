"""Check VisionBatch against the pinned local processor, on CPU only.

Optionally pass run directories containing inference.zip. Both methods see
the same decoded images and rendered text. Timings exclude archive I/O, chat
templating, tensor comparisons, device transfer and model execution.
"""

import argparse
import hashlib
import io
import itertools
import json
import math
import os
import sys
import zipfile
from functools import partial
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import transformers
from PIL import Image
from streamrua.model import prompt_for
from streamrua.vision_batch import VisionBatch
from transformers import AutoProcessor


def render(processor, request, text_first, history=()):
    prompt = prompt_for(request)[0]
    parts = [{"type": "text", "text": prompt + "\n"}] if text_first else []
    for label in ("场景全图", "候选1", "候选2"):
        parts.extend([{"type": "text", "text": label}, {"type": "image"}])
    tail = "根据上述要求，只输出对应的一个数字。" if text_first else prompt
    parts.append({"type": "text", "text": tail})
    return processor.apply_chat_template(
        [*history, {"role": "user", "content": parts}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def synthetic(processor, count):
    rng = np.random.default_rng(23)
    history = [
        {"role": "user", "content": "有哪些饮料？"},
        {"role": "assistant", "content": "牛奶和橙汁。"},
    ]
    turns = [
        {"instruction": "把橙汁放进篮子里。"},
        {"instruction": "换成牛奶。", "previous": "把橙汁放进篮子里。"},
        {
            "instruction": "我改主意了，还是要橙汁。",
            "previous": "换成牛奶。",
            "held": 1,
        },
        {"instruction": "继续刚才的任务。", "previous": "拿牛奶。", "paused": True},
        {"instruction": "把手里这盒放回原位。", "grip_check": True},
        {"instruction": "Change to milk 🥛\n再改一次，拿橙汁。", "held": 2},
    ]
    orders = itertools.cycle(itertools.permutations(range(3)))
    for i in range(count):
        images = [
            Image.fromarray(rng.integers(256, size=(h, w, 3), dtype=np.uint8))
            for w, h in ((640, 480), (128, 192), (128, 192))
        ]
        request = turns[i % len(turns)]
        prompts = [
            render(processor, request, first, history if i % 2 else ())
            for first in (False, True)
        ]
        yield i, prompts, [images[j] for j in next(orders)]


def captures(processor, folder):
    with zipfile.ZipFile(folder / "inference.zip") as source:
        for name in sorted(source.namelist()):
            if not name.endswith("/input.json"):
                continue
            root = name.removesuffix("input.json")
            request = json.loads(source.read(name))
            reply = json.loads(source.read(root + "output.json"))
            images = [
                Image.open(io.BytesIO(source.read(root + n))).convert("RGB")
                for n in ("scene.png", "crop-1.png", "crop-2.png")
            ]
            hashes = [hashlib.sha256(im.tobytes()).hexdigest() for im in images]
            assert hashes == reply["rgb_sha256"], (folder, name)
            prompts = [render(processor, request, first) for first in (False, True)]
            prompts[int(reply.get("prefix", "off") != "off")] = reply["prompt"]
            yield request["seq"], prompts, images


def identical(expected, result, label):
    assert type(result) is type(expected) and result.keys() == expected.keys(), label
    assert len(result) == 5, label
    for key, tensor in expected.items():
        other = result[key]
        assert tensor.shape == other.shape and tensor.dtype == other.dtype, (label, key)
        assert tensor.device == other.device and tensor.stride() == other.stride(), (
            label,
            key,
        )
        assert torch.equal(tensor.view(torch.uint8), other.view(torch.uint8)), (
            label,
            key,
        )


def boundaries(processor, vision, text, images):
    def compare(name, prompt, frames, fallback):
        ref = processor(text=[prompt], images=frames, return_tensors="pt")
        backend = processor.image_processor
        with patch.object(backend, "preprocess", wraps=backend.preprocess) as original:
            result = vision(prompt, frames).to("cpu")
            assert original.called == fallback, name
        identical(ref, result, name)
        return result

    # Keep the PIL objects, overwrite their contents, and poison all returned
    # buffers. An identity-keyed cache or a shared output would fail here.
    before = compare("initial", text, images, False)
    for value in before.values():
        value.zero_()
    for i, im in enumerate(images):
        im.paste((255, 127, i), (0, 0, im.width, im.height))
    compare("new pixels", text, images, False)
    compare("new text", text + "换成牛奶。", images, False)
    assert not any(t.count_nonzero() for t in before.values())
    cases = {
        "wrong size": (text, [images[0].resize((320, 240)), *images[1:]]),
        "grayscale": (text, [images[0].convert("L"), *images[1:]]),
        "two images": (text.replace(processor.image_token, "", 1), images[1:]),
        "reserved marker": (text + "<|placeholder|>", images),
        "video marker": (text + processor.video_token, images),
    }
    for name, (prompt, frames) in cases.items():
        compare(name, prompt, frames, True)
    with patch.object(processor.image_processor, "do_normalize", False):
        compare("changed normalization", text, images, True)
    compare("restored", text, images, False)
    return [*cases, "changed normalization"]


def benchmark(processor, vision, samples):
    timings = {"image_first": [], "text_first": []}
    for index, (seq, prompts, images) in enumerate(samples):
        for position, (layout, rows) in enumerate(timings.items()):
            prompt = prompts[position]
            methods = [
                partial(processor, text=[prompt], images=images, return_tensors="pt"),
                partial(vision, prompt, images),
            ]
            # Balance call order separately for both layouts.
            elapsed, batches = [0, 0], [None, None]
            for i in (1, 0) if (index + position) % 2 else (0, 1):
                start = perf_counter_ns()
                batches[i] = methods[i]()
                elapsed[i] = perf_counter_ns() - start
            identical(*batches, (seq, layout))
            rows.append(elapsed)
            del batches
    return timings


def summary(timings):
    def summarize(rows):
        assert rows, "No requests in the supplied archive"
        columns = [sorted(values) for values in zip(*rows)]
        return {
            "requests": len(rows),
            "bitwise_equal_tensors": len(rows) * 5,
            **{
                name: {
                    f"p{q}_ms": values[math.ceil(len(rows) * q / 100) - 1] / 1e6
                    for q in (50, 95)
                }
                for name, values in zip(("processor", "vision_batch"), columns)
            },
        }

    return {layout: summarize(rows) for layout, rows in timings.items()}


@torch.inference_mode()
def check(processor_dir, samples, runs):
    if not __debug__:
        raise RuntimeError("This check needs Python assertions enabled")
    processor = AutoProcessor.from_pretrained(processor_dir, local_files_only=True)
    vision = VisionBatch(processor)
    _, prompts, images = next(synthetic(processor, 1))
    fallbacks = boundaries(processor, vision, prompts[0], images)
    synthetic_times = benchmark(processor, vision, synthetic(processor, samples))
    all_times = {layout: [] for layout in synthetic_times}
    reports = {}
    for run in runs:
        times = benchmark(processor, vision, captures(processor, run))
        reports[run.name] = summary(times)
        for layout, rows in times.items():
            all_times[layout].extend(rows)
    return {
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "processor": type(processor).__name__,
        "isolation_verified": True,
        "fallbacks": fallbacks,
        "synthetic": summary(synthetic_times),
        "all_captures": summary(all_times) if runs else {},
        "captures": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument(
        "--processor-dir",
        type=Path,
        default=os.getenv("STREAMRUA_WEIGHTS", ROOT / ".local/Fast-RUA-4B-SFT"),
    )
    parser.add_argument(
        "--samples", type=int, default=24, help="Synthetic RGB triplets"
    )
    args = parser.parse_args()
    if args.samples < 6:
        parser.error("At least six samples are needed for all image orders")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    print(json.dumps(check(**vars(args)), indent=2))
