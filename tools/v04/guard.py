"""End one foreground experiment if a compute process outside its tree appears.

Linux only. This is an additional admission and runtime check. It cannot
reserve hardware. Use the cluster scheduler for exclusive allocations.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

from streamrua.devices import inventory
from streamrua.v04.contexts import ENV, WINDOW_NS, start_id
from streamrua.v04.devices import allocate, capabilities, check_ready


def in_tree(pid: int, root: int, proc=Path("/proc")) -> bool:
    """Workers can create their own sessions. Follow parentage, never just UID."""
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == root:
            return True
        seen.add(pid)
        try:
            status = (proc / str(pid) / "status").read_text()
            line = next(row for row in status.splitlines() if row.startswith("PPid:"))
            pid = int(line.split()[1])
        except (OSError, StopIteration, ValueError, IndexError):
            return False
    return False


def compute_pids(cards):
    response = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        timeout=3,
        text=True,
    )
    uuids = {c["uuid"] for c in cards}
    found = set()
    for row in response.splitlines():
        if not row.strip():
            continue
        name, pid = (s.strip() for s in row.split(","))
        if name in uuids:
            if not pid.isdecimal() or int(pid) < 1:
                raise RuntimeError(
                    "Cannot identify an active process on a selected GPU"
                )
            found.add(int(pid))
    return found


def stop_child(child):
    """Only signal the direct subprocess we created, including on timeout."""
    if child.poll() is not None:
        return
    for sig, grace in ((signal.SIGINT, 8), (signal.SIGTERM, 3)):
        child.send_signal(sig)
        try:
            child.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            pass
    child.kill()
    child.wait()


def verified_contexts(folder, root, uid, owners):
    if not owners:
        return True
    pending = 0
    known = set()
    for path in Path(folder).glob("*.json"):
        record = json.loads(path.read_text())
        if record["uuid"] != uid:
            continue
        pid, host = record["local"], record["host"]
        if not in_tree(pid, root) or start_id(pid) != record["birth"]:
            continue
        if host is None:
            if 0 <= time.monotonic_ns() - record["begin"] <= WINDOW_NS:
                pending += 1
        elif host in known:
            return False
        else:
            known.add(host)
    # Allow at most one new context, within the short initialization
    # interval. The claimant verifies its own allocation before loading.
    return pending <= 1 and len(owners - known) <= pending


def monitor(child, cards, *, interval=0.55, contexts=None, interrupted=None):
    try:
        while child.poll() is None:
            if interrupted:
                raise SystemExit(128 + interrupted[0])
            if contexts is None:
                verified = all(in_tree(pid, child.pid) for pid in compute_pids(cards))
            else:
                verified = all(
                    verified_contexts(
                        contexts, child.pid, card["uuid"], compute_pids([card])
                    )
                    for card in cards
                )
            if child.poll() is None and not verified:
                raise RuntimeError(
                    "Unrelated GPU work detected. Stopping this experiment only."
                )
            try:
                return child.wait(timeout=interval)
            except subprocess.TimeoutExpired:
                pass
        return child.returncode
    finally:
        stop_child(child)


def own_orphans():
    """Become the nearest Linux reaper in this dedicated, single-child CLI.

    Model engines sometimes start independent process sessions. If an engine
    exits during startup, its children are then adopted by this process. No
    global change is made to PID 1 or any other job on the machine.
    """
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    if children.read_text().strip() or len(list(children.parent.parent.iterdir())) != 1:
        raise RuntimeError("GPU guard must start alone, before creating workers")
    libc = ctypes.CDLL(None, use_errno=True)
    # prctl(PR_SET_CHILD_SUBREAPER, 1)
    if libc.prctl(36, 1, 0, 0, 0):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return children


def reap_adopted(children):
    """Only after the foreground child and all synchronous inventory calls exit.

    Use a kernel process handle and verify parental ownership even if a PID
    has been recycled. Never signal a PID from NVML or a whole process group.
    """
    start = time.monotonic()
    notified = set()
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0]:
                continue
        except ChildProcessError:
            return
        elapsed = time.monotonic() - start
        if elapsed > 6:
            raise RuntimeError("A child of this experiment did not finish cleanup")
        sig = signal.SIGKILL if elapsed > 2 else signal.SIGTERM
        for pid in map(int, children.read_text().split()):
            if (pid, sig) in notified:
                continue
            try:
                fd = os.pidfd_open(pid)
                try:
                    if not os.waitpid(pid, os.WNOHANG)[0]:
                        signal.pidfd_send_signal(fd, sig)
                        notified.add((pid, sig))
                finally:
                    os.close(fd)
            except (ChildProcessError, ProcessLookupError):
                pass
        time.sleep(0.04)


def supervise(command, env, cards, contexts=None):
    children = own_orphans()
    interrupted = []

    def request_stop(sig, _):
        if not interrupted:
            interrupted.append(sig)

    # Deferring termination prevents a signal from interrupting fork or
    # cleanup. In particular, Ctrl+C should also stop a detached loader.
    handled = (signal.SIGINT, signal.SIGHUP, signal.SIGTERM)
    previous = {sig: signal.signal(sig, request_stop) for sig in handled}
    try:
        child = subprocess.Popen(command, env=env, start_new_session=True)
        return monitor(child, cards, contexts=contexts, interrupted=interrupted)
    finally:
        try:
            reap_adopted(children)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def admission(ids, seconds):
    cards = allocate(ids)
    until = time.monotonic() + seconds
    hw = capabilities()
    while time.monotonic() < until:
        time.sleep(max(0, min(until - time.monotonic(), 1)))
        for card, current in zip(
            cards, check_ready(ids, [inventory()], hw), strict=True
        ):
            if current["uuid"] != card["uuid"]:
                raise RuntimeError("Physical GPU changed during idle window")
    return cards


def can_attest(command, args):
    """Only workers with an initialization hook can associate a host PID."""
    if command == "profile":
        return True
    if command == "legacy" and args[:1] in (["transformers"], ["v03"]):
        return True
    if command in {"inference", "legacy"}:
        return args[:1] in (["vllm"], ["sglang"])
    return command == "serve" or (command in {"run", "live"} and args[:1] == ["libero"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", required=True, help="Physical indices, e.g. 2,3")
    p.add_argument(
        "--pid-namespace",
        action="store_true",
        help="Require per-worker CUDA memory probes when NVML reports host PIDs",
    )
    p.add_argument(
        "--idle", type=float, default=60, help="Extra idle seconds before launch"
    )
    p.add_argument(
        "command", choices=("run", "live", "serve")
    )
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.pid_namespace and not can_attest(a.command, a.args):
        p.error("PID namespace checking requires v0.4 vLLM, SGLang or native Fast-RUA")
    if not sys.platform.startswith("linux") or not Path("/proc/self/status").is_file():
        p.error("Linux with visible worker PIDs in /proc is required")
    if not 0 <= a.idle <= 3600 or not all(
        v.isascii() and v.isdecimal() and str(int(v)) == v for v in a.gpus.split(",")
    ):
        p.error("Expected an index list and idle interval within 0 to 3600 s")
    cards = admission(a.gpus.split(","), a.idle)
    env = {**os.environ, "STREAMRUA_GPUS": a.gpus, "CUDA_VISIBLE_DEVICES": a.gpus}
    print(f"Monitoring {len(cards)} GPU(s) during {a.command}", flush=True)
    env.pop(ENV, None)
    with (
        tempfile.TemporaryDirectory(prefix="streamrua-context-")
        if a.pid_namespace
        else nullcontext()
    ) as directory:
        if directory:
            env[ENV] = str(Path(directory).resolve())
        raise SystemExit(
            supervise(["./run.sh", "v04", a.command, *a.args], env, cards, directory)
        )


if __name__ == "__main__":
    main()
