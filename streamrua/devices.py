"""Pick a fixed ordered set of distinct, unused GPUs. Never signal outside jobs."""

import os
import subprocess
import time


def inventory():
    def query(arg):
        return (
            subprocess.check_output(
                ["nvidia-smi", arg, "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            )
            .strip()
            .splitlines()
        )

    names = query(
        "--query-gpu=index,uuid,name,memory.free,memory.used,utilization.gpu,driver_version"
    )
    busy = set(query("--query-compute-apps=gpu_uuid"))
    result = {}
    for line in names:
        idx, uid, name, free, used, util, driver = map(str.strip, line.split(","))
        if all(x.isdigit() for x in (free, used, util)):
            result[uid] = dict(
                index=idx,
                uuid=uid,
                name=name,
                free=int(free),
                used=int(used),
                util=int(util),
                busy=uid in busy,
                driver=driver,
            )
    return result


def eligible(samples, visible=None, order=None):
    visible = None if visible is None else set(visible.split(","))
    selected = []
    for uid, card in samples[-1].items():
        if visible is not None and not visible.intersection([uid, card["index"]]):
            continue
        if order and card["index"] not in order and uid not in order:
            continue
        if all(
            uid in s
            and "RTX 4090" in s[uid]["name"]
            and s[uid]["util"] <= 2
            and s[uid]["free"] >= 17000
            and not s[uid]["busy"]
            and s[uid]["used"] < 512
            for s in samples
        ):
            selected.append(card)
    if order:
        selected.sort(
            key=lambda c: order.index(c["index"] if c["index"] in order else c["uuid"])
        )
    return selected


def allocate(n):
    samples = []
    for i in range(3):
        if i:
            time.sleep(0.5)
        samples.append(inventory())
    requested = (
        os.environ.get("STREAMRUA_GPUS", "").split(",")
        if os.environ.get("STREAMRUA_GPUS") is not None
        else []
    )
    if requested and len(set(requested)) != len(requested):
        raise ValueError("Duplicate device ID")
    cards = eligible(samples, os.environ.get("CUDA_VISIBLE_DEVICES"), requested)
    if len(cards) < n:
        raise RuntimeError(f"Need {n} unused RTX 4090 GPUs, found {len(cards)}")
    return cards[:n], samples


def confirm_idle(count):
    """Recheck UUIDs in the worker immediately before its first CUDA use.

    Processor imports and reading the checkpoint manifest can take seconds
    after the parent's three-sample selection. Never silently switch devices.
    """
    ordered = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    sample = inventory()
    available = {card["uuid"] for card in eligible([sample])}
    if (
        len(ordered) != count
        or len(set(ordered)) != count
        or not available.issuperset(ordered)
    ):
        raise RuntimeError(
            "GPU assignment is missing or no longer idle. Wait for a free device and retry."
        )
