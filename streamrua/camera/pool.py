"""Process boundary for the two model calls and background visual checks."""

from __future__ import annotations

from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
import os
from queue import Queue

from ..devices import allocate
from ..evidence import encode, now
from ..pool import Worker


class Process(Worker):
    timeout = 600

    def __init__(self, card, threads, key, engine, role, strategy):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=card["uuid"] if card else "",
            OMP_NUM_THREADS=str(threads),
            MKL_NUM_THREADS=str(threads),
        )
        env.pop("PYTHONPATH", None)
        self.launch(
            [
                env["STREAMRUA_MODEL_PY"],
                "-Bu",
                "-m",
                "streamrua.camera.worker",
                "gpu" if card else "cpu",
                str(threads),
                key,
                engine,
                role,
                strategy,
            ],
            env,
        )

    def request(self, packet, obsolete=None, exposure=None):
        if obsolete is not None:
            packet = dict(packet, cooperative=True)
        self.p.stdin.write((encode(packet) + "\n").encode())
        self.p.stdin.flush()
        while True:
            r = self.read(("resolve", "vision", "plan", "motion", "call", "complete"))
            if r["seq"] != packet["seq"]:
                raise ValueError("Unexpected reply sequence")
            # Publish the reply before waiting for an image. The controller sees
            # the true text completion time even if rendering is still in flight.
            yield r
            image_due = exposure is not None and r["kind"] == "resolve"
            if image_due or (
                obsolete is not None
                and r["kind"] in ("resolve", "vision", "plan", "call")
            ):
                ack = dict(seq=packet["seq"], stop=obsolete() if obsolete else False)
                if image_due and not ack["stop"]:
                    try:
                        image = exposure.result()
                        if obsolete and obsolete():
                            ack["stop"] = True
                        else:
                            ack.update(
                                png=b64encode(image["png"]).decode("ascii"),
                                rgb=image["rgb"],
                            )
                    except Exception:
                        # Consume the worker's error reply to keep the pipe aligned.
                        ack["missing"] = True
                self.p.stdin.write((encode(ack) + "\n").encode())
                self.p.stdin.flush()
            if r["kind"] == "complete":
                return


class Workers:
    def __init__(
        self,
        replicas,
        threads,
        vision="4b",
        actor="4b",
        engine="stock",
        strategy="planned",
    ):
        self.split = vision != actor
        self.roles = roles(replicas, self.split)
        cards = allocate(replicas)[0] if replicas else []
        cards.extend([None] * (len(self.roles) - len(cards)))
        self.events = Queue()
        self.executor = ThreadPoolExecutor(len(cards))
        self.processes = []
        self.busy = {}
        try:
            for role, card in zip(self.roles, cards, strict=True):
                self.processes.append(
                    Process(
                        card,
                        threads,
                        actor if role == "act" else vision,
                        engine,
                        role,
                        strategy,
                    )
                )
            self.meta = []
            for p, role, card in zip(self.processes, self.roles, cards, strict=True):
                placement = (
                    {}
                    if card is None
                    else {"cuda_index": int(card["index"]), "gpu": card["name"]}
                )
                self.meta.append(dict(p.read("ready"), role=role, **placement))
        except BaseException:
            self.close()
            raise

    def free(self, task):
        for role in preference(task):
            if task == "check" and role != "check" and "check" in self.roles:
                continue
            for i, available in enumerate(self.roles):
                if available == role and i not in self.busy:
                    return i
        return None

    def submit(self, index, request, exposure=None, *, obsolete=None):
        if index in self.busy:
            raise ValueError("Worker busy")
        self.busy[index] = request["seq"]

        def receive():
            try:
                data = dict(request)
                later = data.get("early_text", False)
                if later and exposure is None:
                    raise ValueError("Early text requires a paired exposure")
                if exposure is not None and not later:
                    image = exposure.result()
                    data["png"] = b64encode(image["png"]).decode("ascii")
                    data["rgb"] = image["rgb"]
                for event in self.processes[index].request(
                    data, obsolete, exposure if later else None
                ):
                    self.events.put(dict(worker=index, received_ns=now(), **event))
            except Exception as exc:
                self.events.put(
                    dict(
                        worker=index,
                        seq=request["seq"],
                        kind="complete",
                        at_ns=now(),
                        received_ns=now(),
                        error=str(exc),
                    )
                )

        self.executor.submit(receive)

    def collect(self, block=False, interruptible=False):
        event = self.events.get(
            timeout=(0.04 if interruptible else 610) if block else 0
        )
        if event["kind"] == "complete":
            if self.busy.pop(event["worker"]) != event["seq"]:
                raise ValueError("Worker changed request")
        return event

    def close(self):
        # Only these child processes belong to this pool.
        self.executor.shutdown(wait=True)
        for p in self.processes:
            p.close()


def roles(n, split):
    if n not in (0, 1, 2, 3, 4, 6, 8):
        raise ValueError("Invalid worker count")
    if split:
        # With just one GPU the small actor runs on the CPU (step clock).
        return {
            0: ["decide", "act"],
            1: ["decide", "act"],
            2: ["decide", "act"],
            3: ["decide", "act", "check"],
            4: ["decide", "act", "check", "decide"],
            6: ["decide", "act", "check"] * 2,
            8: ["decide", "act", "check", "decide", "act", "check", "decide", "act"],
        }[n]
    if n <= 1:
        return ["full"]
    return ["check"] * (n // 2) + ["full"] * (n - n // 2)


def preference(task):
    return {
        "plan": ["decide", "full"],
        "check": ["check", "decide", "full"],
        "act": ["act"],
    }[task]
