"""Optional CUDA ownership check for Linux containers with remapped PIDs.

Use only for a foreground run on assigned idle GPUs. The driver reports
host PIDs which cannot be inspected or signalled inside a PID namespace.
A starting worker brackets a small reversible allocation with memory
readings. Any ambiguous transition is a failed launch, never a guessed PID.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import time
from pathlib import Path

ENV = "STREAMRUA_CONTEXT_DIR"
WINDOW_NS = 3_000_000_000
# A multiple of the expandable allocator's 20 MiB large segment. Both
# supported allocators must report the same exact rise and fall.
MARKER_MIB = 40


def start_id(pid):
    # Linux procfs field 22. The task name may itself contain a right parenthesis.
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])


def inspect_gpu(uid):
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            uid,
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        timeout=2,
        text=True,
    )
    result = {}
    for row in data.splitlines():
        if row.strip():
            pid, memory = (int(s.strip()) for s in row.split(","))
            if pid <= 0 or memory < 0 or pid in result:
                raise RuntimeError("Ambiguous driver process")
            result[pid] = memory
    return result


def identify(existing, base, peak, freed):
    """Require a single new owner and an exact reversible allocation."""
    fresh = base.keys() - existing
    if (
        len(fresh) != 1
        or not existing <= base.keys()
        or not base.keys() == peak.keys() == freed.keys()
    ):
        raise RuntimeError("Unexpected compute process while creating a context")
    pid = fresh.pop()
    if (peak[pid] - base[pid], peak[pid] - freed[pid]) != (MARKER_MIB, MARKER_MIB):
        raise RuntimeError("Unable to establish ownership of the CUDA context")
    return pid


def attest(uid, rank):
    folder = os.getenv(ENV)
    if not folder:
        return
    import torch

    path = Path(folder)
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise ValueError("Private context directory required")
    existing = set()
    for claim in path.glob("*.json"):
        other = json.loads(claim.read_text())
        if other["uuid"] == uid:
            if other["host"] is None or start_id(other["local"]) != other["birth"]:
                raise RuntimeError("Ambiguous local CUDA ownership")
            existing.add(other["host"])
    if set(inspect_gpu(uid)) != existing:
        raise RuntimeError("Unrelated CUDA activity before device initialization")
    local = os.getpid()
    record = {
        "local": local,
        "birth": start_id(local),
        "uuid": uid,
        "host": None,
        "begin": time.monotonic_ns(),
    }

    def publish():
        tmp = path / f"{local}.tmp"
        with tmp.open("x") as handle:
            json.dump(record, handle)
        tmp.replace(path / f"{local}.json")

    publish()
    torch.cuda.set_device(rank)
    # Torch 2.7 can select device zero without creating its context. Keep
    # this small allocation alive while sampling the independent large pool.
    device = f"cuda:{rank}"
    anchor = torch.empty(1, dtype=torch.uint8, device=device)
    torch.cuda.synchronize(rank)
    base = inspect_gpu(uid)
    if len(base.keys() - existing) != 1 or not existing <= base.keys():
        raise RuntimeError("Unexpected CUDA process at initialization")
    marker = torch.empty(MARKER_MIB * 2**20, dtype=torch.uint8, device=device)
    torch.cuda.synchronize(rank)
    peak = inspect_gpu(uid)
    del marker
    torch.cuda.empty_cache()
    record["host"] = identify(existing, base, peak, inspect_gpu(uid))
    del anchor
    torch.cuda.empty_cache()
    if time.monotonic_ns() - record["begin"] > WINDOW_NS:
        raise RuntimeError("CUDA context identification timed out")
    publish()
    print(f"Verified CUDA process for local rank {rank}", flush=True)
