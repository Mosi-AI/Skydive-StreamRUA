"""Separate model process. Its only inputs are one RGB PNG and a small JSON record.

No simulator package or run directory is required. Text outputs are data.
"""

from __future__ import annotations

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns as now

from PIL import Image

from .policy import (
    motion,
    question,
    validate_goal,
    resolve,
    plan,
    planned_motion,
    check_plan,
)
from ..model import emit


class Lines:
    """HF generation callback. Forward complete lines without waiting for EOS."""

    def __init__(self, tokenizer, send):
        self.tok = tokenizer
        self.send = send
        self.ids = []
        self.times = []
        self.sent = 0
        self.first = True
        self.cut = False

    def put(self, batch):
        if self.first:
            self.first = False
            return
        self.ids.extend(batch.reshape(-1).tolist())
        self.times.extend([now()] * (len(self.ids) - len(self.times)))
        if self.send:
            self.flush(False)

    def token(self, token, stamp):
        self.ids.append(token)
        self.times.append(stamp)
        if self.send:
            self.flush(False)
        return self.cut

    def flush(self, final):
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        pieces = text.split("\n")
        for s in pieces[self.sent : len(pieces) if final else -1]:
            self.sent += 1
            if s.strip():
                self.cut = bool(
                    self.send(
                        dict(
                            line=s.strip(),
                            decoded_ns=self.times[-1],
                            tokens=len(self.ids),
                        )
                    )
                )
                if self.cut:
                    break

    def end(self):
        if self.send and not self.cut:
            self.flush(True)


def generate(
    model, processor, prompt, image=None, on_line=None, limit=12, *, engine=None
):
    import torch

    content = prompt
    if image is not None:
        content = [{"type": "image", "image": image}, {"type": "text", "text": prompt}]
    turns = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        turns, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    opts = {} if image is None else {"images": [image]}
    start = now()
    batch = processor(text=[text], return_tensors="pt", padding=True, **opts).to(
        model.device
    )
    t = processor.tokenizer
    stream = Lines(t, on_line)
    engine = engine or getattr(model, "camera_engine", None)
    extra = {}
    compute = now()
    with torch.inference_mode():
        if engine:
            suffix, extra = engine.decode(
                batch, prompt, stream, limit, image is not None
            )
        else:
            output = model.generate(
                **batch,
                max_new_tokens=limit,
                do_sample=False,
                use_cache=True,
                streamer=stream,
            )
            suffix = output[0, batch.input_ids.size(1) :].tolist()
    end = now()
    if suffix != stream.ids:
        raise RuntimeError("Mismatched token stream")
    if stream.cut:
        extra["cut"] = True
    return dict(
        prompt=text,
        tokens_in=batch.input_ids.shape[1],
        input_ids=batch.input_ids[0].tolist(),
        grid=batch.image_grid_thw.tolist() if image is not None else None,
        ids=suffix,
        text=t.decode(suffix, skip_special_tokens=True),
        start_ns=start,
        compute_ns=compute,
        end_ns=end,
        token_ns=stream.times,
        **extra,
    )


def act(model, p, q, send):
    prompt = (
        planned_motion(q["transfer"], q["hand"])
        if q.get("transfer")
        else motion(q["goal"], q["hand"])
    )
    program = generate(
        model,
        p,
        prompt,
        on_line=lambda line: send(dict(kind="call", **line)),
        limit=160,
    )
    send(dict(kind="motion", **program))


def infer(model, p, q, send):
    if q["task"] == "act":
        return act(model, p, q, send)
    hand = q["hand"]
    messages = q["messages"]
    planned = q.get("strategy") == "planned"
    if q.get("strategy") in ("resolved", "planned") and len(messages) > 1:
        reply = generate(model, p, resolve(messages), limit=48)
        if send(dict(kind="resolve", **reply)):
            return
        request = reply["text"].strip()
        if request == "Q" or not request or "<|" in request:
            raise ValueError("Unclear revision")
        messages = [request]
    image = Image.open(BytesIO(b64decode(q["png"], validate=True))).convert("RGB")
    if sha256(image.tobytes()).hexdigest() != q["rgb"]:
        raise ValueError("Observation mismatch")
    visual = generate(model, p, question(messages, hand), image)
    if send(dict(kind="vision", **visual, rgb=q["rgb"])):
        return
    goal = validate_goal(visual["text"], q["letters"])
    if q["task"] == "check" or goal == "Q":
        return
    transfer = None
    if planned:
        reply = generate(model, p, plan(goal, hand), limit=24)
        if send(dict(kind="plan", **reply)):
            return
        transfer = check_plan(reply["text"], goal, hand)
    if q["task"] == "plan":
        act(model, p, dict(goal=goal, transfer=transfer, hand=hand), send)


def start(gpu, threads, key):
    folder = None
    if key == "9b":
        from experiments.models.download import default_dir, check
        from experiments.models.identity import Profile

        folder = Path(os.environ.get("STREAMRUA_9B", default_dir(key)))
    if not gpu:
        from tools.attribution import cpu_model

        return cpu_model(threads, key, folder)
    import torch
    import transformers
    from ..devices import confirm_idle
    from ..integrity import verify_weights

    path = folder or Path(os.environ["STREAMRUA_WEIGHTS"])
    if folder is not None:
        check(folder, key, quiet=True)
        sha = Profile(key).sha256
    else:
        sha = verify_weights(path)
    torch.set_num_threads(2)
    p = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
    confirm_idle(1)
    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("One idle RTX 4090 required per replica")
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    return (
        model,
        p,
        dict(
            model="Fast-RUA-" + key.upper() + "-SFT",
            device="cuda",
            dtype=str(model.dtype),
            weights_sha256=sha,
            torch=torch.__version__,
            transformers=transformers.__version__,
        ),
    )


def warmup(model, p, role, strategy):
    # No outputs leave this function. Calibrate graph shapes before a world exists.
    prompts = []
    if role != "act":
        prompts.append(
            (question(["Pick one item."], None), Image.new("RGB", (640, 736), "gray"))
        )
        if strategy in ("resolved", "planned"):
            prompts.append((resolve(["选一件物品。", "换成另一件。"]), None))
            if strategy == "planned" and role != "check":
                prompts.append((plan("M U", None), None))
    if role in ("act", "full"):
        text = (
            planned_motion("SEND M U", None)
            if strategy == "planned"
            else motion("M U", None)
        )
        prompts.append((text, None))
    for prompt, image in prompts:
        generate(model, p, prompt, image, limit=3)
    return len(prompts)


class Exchange:
    """Acknowledge a version and optionally supply its original image, never a model choice."""

    def __init__(self, packet):
        self.packet = packet
        self.seq = packet["seq"]
        self.cooperative = packet.get("cooperative", False)
        self.stopped = False

    def __call__(self, item):
        emit(dict(seq=self.seq, at_ns=now(), **item))
        image_due = self.packet.get("early_text", False) and item["kind"] == "resolve"
        if image_due or (
            self.cooperative and item["kind"] in ("resolve", "vision", "plan", "call")
        ):
            answer = json.loads(sys.stdin.readline())
            expected = {"seq", "stop"}
            if image_due and not answer.get("stop"):
                if answer.get("missing"):
                    raise ValueError("Could not prepare the requested image")
                expected.update(("png", "rgb"))
            if (
                answer.get("seq") != self.seq
                or set(answer) != expected
                or type(answer["stop"]) is not bool
                or (answer["stop"] and not self.cooperative)
            ):
                raise ValueError("Invalid version acknowledgement")
            self.stopped = answer["stop"]
            if image_due and not self.stopped:
                self.packet.update(png=answer["png"], rgb=answer["rgb"])
            return self.stopped
        return False


def main():
    t0 = now()
    gpu = sys.argv[1] == "gpu"
    model, p, meta = start(gpu, int(sys.argv[2]), sys.argv[3])
    meta["load_ms"] = round((now() - t0) / 1e6, 3)
    engine, role, strategy = sys.argv[4:7]
    t0 = now()
    if engine in ("stream", "lookup", "history"):
        from .accelerate import Engine

        model.camera_engine = Engine(
            model, p, lookup=engine == "lookup", history=engine == "history"
        )
    if gpu:
        policies = ("planned", "direct") if strategy == "paired" else (strategy,)
        meta["warm_requests"] = sum(
            warmup(model, p, role, policy) for policy in policies
        )
    meta.update(engine=engine, warmup_ms=round((now() - t0) / 1e6, 3))
    emit(dict(kind="ready", **meta))
    for text in sys.stdin:
        q = json.loads(text)
        if engine == "history":
            scope = q.pop("scope", None)
            model.camera_engine.dialogue.select(tuple(scope) if scope else None)
        send = Exchange(q)
        try:
            infer(model, p, q, send)
            send(
                dict(
                    kind="complete",
                    error=None,
                    **({"stopped": True} if send.stopped else {}),
                )
            )
        except (ValueError, RuntimeError) as exc:
            send(dict(kind="complete", error=str(exc)[:240]))


if __name__ == "__main__":
    main()
