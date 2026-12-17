"""Strict, ordered allocations for BF16 inference. No CUDA runtime in the parent.

Do not inherit an unrestricted mask on a cluster. Both existing environment
masks must permit each physical device. Never substitute another board.
"""

from __future__ import annotations

import os
import subprocess
import time

from ..devices import inventory


def capabilities():
    data = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    records = [line.strip().split(",") for line in data.splitlines()]
    return {
        uid.strip(): int(cap.strip().split(".")[0])
        for uid, cap in records
        if cap.strip().split(".")[0].isdecimal()
    }


def check_ready(identifiers, samples, caps, masks=()):
    """Select a stable set by index or UUID from every sample, in caller order."""
    if len(identifiers) not in (1, 2, 4):
        raise ValueError("Specify exactly one, two or four GPUs")
    result = []
    for identifier in identifiers:
        found = [
            (uid, c)
            for uid, c in samples[-1].items()
            if identifier in (uid, c["index"])
        ]
        if len(found) != 1:
            raise RuntimeError("Missing or ambiguous device identifier")
        uid, card = found[0]
        if any(c["uuid"] == uid for c in result):
            raise ValueError("Duplicate physical GPU")
        if any(
            mask is not None and not {uid, card["index"]}.intersection(mask.split(","))
            for mask in masks
        ):
            raise RuntimeError("Requested GPU outside the inherited allocation")
        if caps.get(uid, 0) < 8:
            raise RuntimeError("BF16 serving requires compute capability 8.0 or later")
        for sample in samples:
            current = sample.get(uid)
            if (
                current is None
                or current["index"] != card["index"]
                or current["uuid"] != uid
                or current["busy"]
                or current["util"] > 2
                or current["used"] >= 512
                or current["free"] < 17000
            ):
                raise RuntimeError("GPU busy, missing or has less than 17000 MiB free")
        result.append(card)
    return result


def allocate(identifiers):
    masks = [os.getenv(name) for name in ("STREAMRUA_GPUS", "CUDA_VISIBLE_DEVICES")]
    samples = []
    for i in range(3):
        if i:
            time.sleep(0.5)
        samples.append(inventory())
    return check_ready(identifiers, samples, capabilities(), masks)


def confirm_idle(count):
    """The launcher has already narrowed the child's mask to verified UUIDs."""
    assignment = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    sample = inventory()
    if len(assignment) != count or not set(assignment).issubset(sample):
        raise RuntimeError("GPU UUID assignment is missing or changed")
    check_ready(assignment, [sample], capabilities())


def worker_slot(rank, size):
    """Resolve one worker to the UUID approved by the launcher."""
    ids = os.getenv("STREAMRUA_BOOT_UUIDS", "").split(",")
    mask = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
    if (
        type(rank) is not int
        or size not in (1, 2, 4)
        or len(ids) != len(set(ids))
        or len(ids) != len(mask)
        or len(ids) != size
        or not 0 <= rank < size
        or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
    ):
        raise RuntimeError("Inconsistent worker placement")
    sample = inventory()
    uid = ids[rank]
    if uid not in sample or sample[uid]["index"] != mask[rank]:
        raise RuntimeError("Worker mask does not match the approved board")
    return uid, sample


def confirm_worker_slot(rank, size):
    """Check only this TP rank. Other ranks may already be loading."""
    uid, sample = worker_slot(rank, size)
    check_ready([uid], [sample], capabilities())
    return uid
