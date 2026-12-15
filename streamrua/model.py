"""Isolated, one-device visual tool decoder. No simulation or event script access."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TOKENS = "1234560"
MIN_MARGIN = 1.5


def emit(reply):
    print(json.dumps(reply, ensure_ascii=False, allow_nan=False), flush=True)


def load_model():
    start = time.monotonic()
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Bind one idle RTX 4090 by UUID before starting a worker")
    path = Path(os.environ["STREAMRUA_WEIGHTS"])
    weights = json.loads((ROOT / "requirements/weights.json").read_text())[
        "model.safetensors"
    ]
    if (path / "model.safetensors").stat().st_size != weights["size"]:
        raise ValueError("Local checkpoint size differs from weights.json")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    # Only the Gated DeltaNet recurrence is captured. All visual and text inputs
    # are recomputed. A standard eager path remains available for comparison.
    graph = None
    if os.environ.get("STREAMRUA_EAGER") != "1":
        if __package__:
            from .graph import install
        else:
            from graph import install
        graph = install(model)
    model.streamrua_graph = graph
    ids = [processor.tokenizer.encode(t, add_special_tokens=False) for t in TOKENS]
    if not all(len(row) == 1 for row in ids):
        raise ValueError("Expected one token per choice")
    emit(
        dict(
            kind="ready",
            delta_graph=bool(graph),
            model="Fast-RUA-4B-SFT",
            architecture=type(model).__name__,
            weights_sha256=weights["sha256"],
            torch=torch.__version__,
            transformers=transformers.__version__,
            device=os.environ["CUDA_VISIBLE_DEVICES"],
            dtype=str(model.dtype),
            hardware=torch.cuda.get_device_name(0),
            load_ms=(time.monotonic() - start) * 1000,
        )
    )
    return model, processor, [row[0] for row in ids]


def prompt_for(q):
    if q.get("grip_check"):
        tools = {"1": "候选1", "2": "候选2", "0": "看不清"}
        return (
            f"用户任务：“{q['instruction']}”。现在只做视觉复核。仔细看场景和两张特写，机器人此刻的两指之间实际夹着哪个饮料盒？不推测将要抓的物品。仅输出数字：1 候选1，2 候选2，0 看不清。",
            tools,
        )
    held = q.get("held")
    previous = q.get("previous", "")
    context = f"上次任务：{previous}。" if previous else ""
    context += (
        f"手中夹着候选{held}，若换物，先将它放回原处。" if held else "手中没有物品。"
    )
    tools = {"1": "拿候选1放进篮子", "2": "拿候选2放进篮子"}
    if held:
        other = str(3 - held)
        tools[other] = f"先放回手中物品，再换成候选{other}放进篮子"
        tools["3"] = "只放回原位并结束任务"
    tools["4"] = "暂停"
    if q.get("paused"):
        tools = {"5": "恢复执行之前的任务（继续）", **tools}
    tools["6"] = "用户询问有哪些饮料，列出两种选择，等待答复"
    tools["0"] = "需求不明或其他物品，先询问"
    if q.get("paused"):
        tools.update(
            {
                "1": "新任务：换成候选1",
                "2": "新任务：换成候选2",
                "5": "恢复执行（继续原任务）",
                "4": "维持暂停",
                "6": "询问可选物品",
                "0": "无法识别",
            }
        )
        prefix = "任务已暂停，机械臂保留着之前的篮中放置计划。原计划是" + previous
        return (
            prefix
            + f"最新指令：“{q['instruction']}”。请选择指令类型。只输出编号："
            + "；".join(a + " " + b for a, b in tools.items())
            + "。",
            tools,
        )
    prompt = (
        context
        + f"用户最新指令：“{q['instruction']}”。以最后一次更正为准。仔细看两张特写，需要执行哪个动作？"
        "仅输出一个数字：" + "；".join(k + " " + v for k, v in tools.items()) + "。"
    )
    return prompt, tools


def decide(model, processor, ids, request, images):
    import torch

    start = time.monotonic_ns()
    hashes = [hashlib.sha256(img.tobytes()).hexdigest() for img in images]
    prompt, tools = prompt_for(request)
    content = []
    for label, img in zip(["场景全图", "候选1", "候选2"], images, strict=True):
        content.extend(
            [{"type": "text", "text": label}, {"type": "image", "image": img}]
        )
    content.append({"type": "text", "text": prompt})
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    device = model.device
    with torch.inference_mode():
        batch = processor(text=[text], images=images, return_tensors="pt").to(device)
        torch.cuda.synchronize()
        t0 = time.monotonic_ns()
        if request.get("notify"):
            emit(dict(kind="started", seq=request["seq"], forward_start_ns=t0))
        scores = model(**batch, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        constrained = scores[ids].tolist()
        t1 = time.monotonic_ns()
        raw = int(scores.argmax().item())
    logits = {t: s for t, s in zip(TOKENS, constrained) if t in tools}
    ranked = sorted(tools, key=logits.get, reverse=True)
    margin = logits[ranked[0]] - logits[ranked[1]]
    return dict(
        kind="decision",
        graph_calls=model.streamrua_graph.calls if model.streamrua_graph else 0,
        seq=request["seq"],
        version=request["version"],
        forward_start_ns=t0,
        forward_end_ns=t1,
        instruction=request["instruction"],
        prompt=text,
        tools=tools,
        rgb_sha256=hashes,
        token_count=batch.input_ids.size(1),
        image_grid_thw=batch.image_grid_thw.tolist(),
        token_ids=dict(zip(TOKENS, ids)),
        logits=logits,
        raw_top_id=raw,
        raw_top_text=processor.tokenizer.decode([raw]),
        constrained_token=ranked[0],
        margin=margin,
        min_margin=MIN_MARGIN,
        selected=ranked[0] if margin >= MIN_MARGIN else "0",
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        inference_ms=(time.monotonic_ns() - start) / 1e6,
    )


if __name__ == "__main__":
    model, processor, ids = load_model()
    source = sys.stdin.buffer
    while line := source.readline():
        q = json.loads(line)
        images = [
            Image.frombytes("RGB", (w, h), source.read(3 * w * h))
            for w, h in q["image_sizes"]
        ]
        emit(decide(model, processor, ids, q, images))
