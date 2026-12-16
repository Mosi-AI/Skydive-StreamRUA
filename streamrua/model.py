"""One Fast-RUA replica for visual decisions and streamed arm programs."""

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOKENS = "1234560"
MIN_MARGIN = 1.5


def emit(reply):
    print(json.dumps(reply, ensure_ascii=False, allow_nan=False), flush=True)


def lookup_width(checkpoint="4b"):
    """Only the tested six-token verifier on the pinned dense model is opt-in."""
    setting = os.environ.get("STREAMRUA_LOOKUP", "off")
    if setting == "off":
        return 0
    if checkpoint != "4b" or setting != "6" or os.environ.get("STREAMRUA_EAGER") == "1":
        raise ValueError(
            "STREAMRUA_LOOKUP=6 requires the 4B graph worker. Use off otherwise."
        )
    return 6


def load_model():
    width = lookup_width()
    start = time.monotonic()
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    if __package__:
        from .devices import confirm_idle
    else:
        from devices import confirm_idle
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    path = Path(os.environ["STREAMRUA_WEIGHTS"])
    weights = json.loads((ROOT / "requirements/weights.json").read_text())[
        "model.safetensors"
    ]
    if (path / "model.safetensors").stat().st_size != weights["size"]:
        raise ValueError("Local checkpoint size differs from weights.json")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    confirm_idle(1)
    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Bind one idle RTX 4090 by UUID before starting a worker")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    configure_qwen35(model, processor)
    if width:
        if __package__:
            from .lookahead import LookupDecoder
        else:
            from lookahead import LookupDecoder
        model.arm_decoder = LookupDecoder(model, width)
    return announce(
        model,
        processor,
        "Fast-RUA-4B-SFT",
        weights["sha256"],
        start,
        lookup_width=width,
    )


def configure_qwen35(model, processor):
    # Keep the vision and language accelerators independently switchable.
    graph = None
    eager = os.environ.get("STREAMRUA_EAGER") == "1"
    model.vision_graph = model.vision_batch = None
    for option in ("STREAMRUA_VISION_GRAPH", "STREAMRUA_VISION_BATCH"):
        if os.environ.get(option, "on") not in ("on", "off"):
            raise ValueError(f"{option} must be on or off")
    if not eager:
        if __package__:
            from .graph import install
        else:
            from graph import install
        graph = install(model)
        if os.environ.get("STREAMRUA_VISION_GRAPH", "on") == "on":
            if __package__:
                from .vision_graph import VisionGraph
            else:
                from vision_graph import VisionGraph
            model.vision_graph = VisionGraph(model).install()
        if os.environ.get("STREAMRUA_VISION_BATCH", "on") == "on":
            if __package__:
                from .vision_batch import VisionBatch
            else:
                from vision_batch import VisionBatch
            model.vision_batch = VisionBatch(processor)
    model.streamrua_graph = graph
    layout = os.environ.get("STREAMRUA_PREFIX", "off")
    if layout not in ("off", "full", "reuse"):
        raise ValueError("STREAMRUA_PREFIX must be off, full or reuse")
    model.streamrua_prefix = layout
    actor_prefix = os.environ.get("STREAMRUA_ACTOR_PREFIX", "reuse")
    if actor_prefix not in ("off", "reuse"):
        raise ValueError("STREAMRUA_ACTOR_PREFIX must be off or reuse")
    model.actor_tokens = None
    if actor_prefix == "reuse":
        if __package__:
            from .actor_cache import system_tokens
        else:
            from actor_cache import system_tokens
        model.actor_tokens = system_tokens(processor.tokenizer)
    model.text_snapshot = None


def announce(model, processor, checkpoint, sha256, start, **metadata):
    import torch
    import transformers

    ids = [processor.tokenizer.encode(t, add_special_tokens=False) for t in TOKENS]
    if not all(len(row) == 1 for row in ids):
        raise ValueError("Expected one token per choice")
    emit(
        dict(
            kind="ready",
            delta_graph=bool(model.streamrua_graph),
            fused_delta=bool(model.streamrua_graph and model.streamrua_graph.fused),
            vision_graph=model.vision_graph is not None,
            vision_batch=model.vision_batch is not None,
            prefix=model.streamrua_prefix,
            actor_prefix="reuse" if model.actor_tokens is not None else "off",
            model=checkpoint,
            architecture=type(model).__name__,
            weights_sha256=sha256,
            torch=torch.__version__,
            transformers=transformers.__version__,
            device=os.environ["CUDA_VISIBLE_DEVICES"],
            dtype=str(model.dtype),
            hardware=torch.cuda.get_device_name(0),
            load_ms=(time.monotonic() - start) * 1000,
            **metadata,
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


def image_hashes(buffers):
    return [hashlib.sha256(buf).hexdigest() for buf in buffers]


def decide(model, processor, ids, request, images, *, hash_pool=None):
    import torch

    start = time.monotonic_ns()
    # The worker hashes the exact decoded RGB pixels. Keep PIL and the
    # processor on this thread and give the checksum thread immutable bytes.
    pixels = tuple(img.tobytes() for img in images)
    checking = hash_pool.submit(image_hashes, pixels) if hash_pool else None
    hashes = None if checking else image_hashes(pixels)
    prompt, tools = prompt_for(request)
    layout = getattr(model, "streamrua_prefix", "off")
    content = [] if layout == "off" else [{"type": "text", "text": prompt + "\n"}]
    for label, img in zip(["场景全图", "候选1", "候选2"], images, strict=True):
        content.extend(
            [{"type": "text", "text": label}, {"type": "image", "image": img}]
        )
    content.append(
        {
            "type": "text",
            "text": prompt
            if layout == "off"
            else "根据上述要求，只输出对应的一个数字。",
        }
    )
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    device = model.device
    preprocessor = getattr(model, "vision_batch", None)
    vision = getattr(model, "vision_graph", None)
    with torch.inference_mode():
        if getattr(model, "streamrua_structured", False):
            # Qwen4's processor must see message boundaries. Only keep the
            # rendered string for inspection, never re-tokenize user text.
            batch = processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=False,
            )
        elif preprocessor is not None:
            batch = preprocessor(text, images)
        else:
            batch = processor(text=[text], images=images, return_tensors="pt")
        batch = batch.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.monotonic_ns()
        if request.get("notify"):
            emit(dict(kind="started", seq=request["seq"], forward_start_ns=t0))
        reuse = None
        if layout == "reuse":
            if model.text_snapshot is None:
                if __package__:
                    from .prefix import PrefixCache
                else:
                    from prefix import PrefixCache
                model.text_snapshot = PrefixCache(model)
            if request["seq"] <= getattr(model, "snapshot_seq", -1):
                model.text_snapshot.reset()
            model.snapshot_seq = request["seq"]
            values, reuse = model.text_snapshot.forward(batch, request["version"])
        else:
            values = model(**batch, logits_to_keep=1, use_cache=False).logits
        scores = values[0, -1].float()
        constrained = scores[ids].tolist()
        t1 = time.monotonic_ns()
        raw = int(scores.argmax().item())
    logits = {t: s for t, s in zip(TOKENS, constrained) if t in tools}
    ranked = sorted(tools, key=logits.get, reverse=True)
    margin = logits[ranked[0]] - logits[ranked[1]]
    return dict(
        kind="decision",
        prefix=layout,
        cache=reuse,
        graph_calls=model.streamrua_graph.calls if model.streamrua_graph else 0,
        vision_graph_calls=vision.calls if vision else 0,
        vision_graph_bypassed=vision.bypassed if vision else 0,
        vision_graph_failure=vision.failure if vision else None,
        seq=request["seq"],
        version=request["version"],
        forward_start_ns=t0,
        forward_end_ns=t1,
        instruction=request["instruction"],
        prompt=text,
        tools=tools,
        rgb_sha256=checking.result() if checking else hashes,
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


def requested_version(request, source, send, length=0):
    """Only a version number may enter the decoder from the parent."""
    seq, version = request["seq"], request["version"]
    if length:
        send(dict(kind="motion_prefix", seq=seq, version=version, tokens=length))
    else:
        send(dict(kind="before_motion", seq=seq, version=version))
    status = json.loads(source.readline())
    current = status.get("requested")
    if (
        status.get("seq") != seq
        or type(current) is not int
        or current < version
        or set(status) != {"seq", "requested"}
    ):
        raise ValueError("Invalid request version before the first motion call")
    return current


def before_motion(request, answer, source, send):
    """Give an interactive caller a chance to retire stale visual work."""
    current = requested_version(request, source, send)
    if current == request["version"]:
        return True
    send(dict(answer, cancelled_by=current))
    return False


def serve(model, processor, ids):
    with ThreadPoolExecutor(1, thread_name_prefix="pixel-digest") as hash_pool:
        _serve(model, processor, ids, hash_pool)


def _serve(model, processor, ids, hash_pool):
    from PIL import Image
    from functools import partial

    if __package__:
        from .program import compile_text, stream
    else:
        from program import compile_text, stream
    source = sys.stdin.buffer

    def first_ack(seq):
        # Only an already superseded and never accepted first waypoint may
        # stop the remainder of that program. No replacement tokens enter here.
        ack = json.loads(source.readline())
        if ack.get("ack") != seq or type(ack.get("superseded")) is not bool:
            raise ValueError("Unexpected acknowledgement for waypoint")
        return ack["superseded"]

    while line := source.readline():
        q = json.loads(line)
        images = [
            Image.frombytes("RGB", (w, h), source.read(3 * w * h))
            for w, h in q["image_sizes"]
        ]
        answer = decide(model, processor, ids, q, images, hash_pool=hash_pool)
        if q.get("warm_program"):
            if getattr(model, "arm_decoder", None) is None:
                if __package__:
                    from .decode import Decoder
                else:
                    from decode import Decoder
                model.arm_decoder = Decoder(model)
            # Synthetic calibration only. No warm-up reply can reach a world.
            warm_request = dict(
                held=2,
                measurements=dict(
                    ee=[20, -30, 250],
                    cartons=[{"center": [-60, -40, 75]}, {"home": [90, -40, 75]}],
                    basket=[0, 120, 100],
                ),
            )
            text = compile_text(processor, warm_request, "1")
            batch = processor.tokenizer(text, return_tensors="pt").to(model.device)
            answer["arm_warmup"] = model.arm_decoder.generate(
                batch, limit=3, fixed_tokens=model.actor_tokens
            )
        if "measurements" in q:
            check = None
            if q.get("check_version"):
                if not before_motion(q, answer, source, emit):
                    continue
                check = partial(requested_version, q, source, emit)
            stream(model, processor, q, answer, emit, first_ack, check_pending=check)
        else:
            emit(answer)


if __name__ == "__main__":
    serve(*load_model())
