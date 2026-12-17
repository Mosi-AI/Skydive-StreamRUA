"""Private workers for native, camera-only model queries. No public network listener."""

from __future__ import annotations

import json
import os
import queue
import signal
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from ...devices import inventory
from ...integrity import digest
from ..devices import capabilities, check_ready
from . import SAM3_SHA256, UPSTREAM, kernels

ROOT = Path(__file__).resolve().parents[3]


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def check_harness(home):
    path = home / "upstream"

    def git(*args):
        return subprocess.check_output(["git", "-C", path, *args], text=True).strip()

    if git("rev-parse", "HEAD") != UPSTREAM or git(
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--",
        "harness",
        "examples/eval",
    ):
        raise ValueError(f"Expected clean Fast-RUA {UPSTREAM}")


def policy_devices(args):
    """Validate physical ordinals before starting any model or simulator."""
    indices = str(args.device).split(",")
    if (
        len(indices) not in (1, 2, 4)
        or len(set(indices)) != len(indices)
        or any(
            not i.isascii() or not i.isdecimal() or str(int(i)) != i for i in indices
        )
    ):
        raise ValueError("Specify 1, 2 or 4 distinct physical GPU indices")
    accelerated = args.backend in ("vllm", "sglang")
    if len(indices) > 1 and not accelerated:
        raise ValueError("Tensor parallelism requires --backend vllm or sglang")
    if args.model.startswith("27b-") and len(indices) != 4:
        raise ValueError("Use four model devices for the 27B checkpoints")
    sam = args.sam3_device
    if getattr(args, "parallel_startup", False) and sam in ("same", "cpu"):
        raise ValueError("--parallel-startup requires an independent SAM3 GPU")
    if sam not in ("cpu", "same") and (
        not sam.isascii()
        or not sam.isdecimal()
        or str(int(sam)) != sam
        or sam in indices
    ):
        raise ValueError("Use 'same' or choose an independent GPU for SAM3")
    return indices


def idle_group(indices, visible=None):
    """The simulator is CPU-only. Respect the caller's original CUDA mask."""
    samples = []
    for _ in range(3):
        if samples:
            time.sleep(0.5)
        samples.append(inventory())
    return check_ready(
        indices, samples, capabilities(), (visible, os.getenv("STREAMRUA_GPUS"))
    )


def idle(device, visible=None):
    if not str(device).isdecimal():
        raise ValueError("Provide a physical GPU index")
    return idle_group([str(device)], visible)[0]


def child_env(device):
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "HOME",
            "PATH",
            "LD_LIBRARY_PATH",
            "LANG",
            "TMPDIR",
            "HF_HOME",
            "XDG_CACHE_HOME",
            "TRITON_CACHE_DIR",
            "MPLCONFIGDIR",
            "NUMBA_CACHE_DIR",
            "PYTORCH_CUDA_ALLOC_CONF",
            "CUDA_CACHE_PATH",
            "TORCH_HOME",
            "VLLM_CACHE_ROOT",
            "TORCHINDUCTOR_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "FLASHINFER_WORKSPACE_BASE",
            "VLLM_CONFIG_ROOT",
            "STREAMRUA_CONTEXT_DIR",
            "CUDA_HOME",
            "TVM_FFI_CACHE_DIR",
            "SGLANG_DISABLE_CUDA_GRAPH_PADDING",
        }
    }
    env.update(
        PYTHONPATH=str(ROOT),
        CUDA_VISIBLE_DEVICES=device,
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    return env


def _close_process_group(proc, grace):
    """Reap workers started with start_new_session. Never inspect or signal other jobs."""
    group = proc.pid

    def signal_group(sig):
        try:
            os.killpg(group, sig)
            return True
        except ProcessLookupError:
            return False

    if grace:
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
    if signal_group(signal.SIGTERM):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            proc.poll()
            if not signal_group(0):
                break
            time.sleep(0.05)
        else:
            signal_group(signal.SIGKILL)
    proc.wait(timeout=10)


class Policy:
    """One serial model, with a separate cancellation channel running during decode."""

    def __init__(self, root, args, card, *, peers=(), startup_abort=None):
        precision = kernels.precision_options(args)
        self.sock, peer = socket.socketpair()
        self.messages = queue.Queue()
        self.seq = 0
        self.proc = None
        self.reader = None
        accelerated = args.backend in ("vllm", "sglang")
        module = (
            "streamrua.v04.accelerated"
            if accelerated
            else "streamrua.v04.libero.policy"
        )
        try:
            group = [card, *peers]
            env = child_env(",".join(g["uuid"] for g in group))
            if len(group) > 1 and os.getenv("NCCL_P2P_DISABLE") == "1":
                env["NCCL_P2P_DISABLE"] = "1"
            _check_starting(startup_abort)
            with (root / "policy.log").open("xb") as log:
                self.proc = subprocess.Popen(
                    [args.model_python, "-Bu", "-m", module, str(peer.fileno())],
                    env=env,
                    pass_fds=(peer.fileno(),),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                    start_new_session=True,
                )
            peer.close()
            self.reader = threading.Thread(target=self._listen, daemon=True)
            self.reader.start()
            self.send(
                {
                    "model_id": args.model,
                    "weights": str(args.weights),
                    "backend": args.backend,
                    "attention": getattr(args, "attention", "sdpa"),
                    **precision,
                    **(
                        {"session_lookup": args.session_lookup}
                        if getattr(args, "session_lookup", 0)
                        else {}
                    ),
                    **{
                        option: True
                        for option in (
                            "host_embeddings",
                            "stable_vision",
                            "session_prefix",
                            "fused_linear",
                        )
                        if getattr(args, option, False)
                    },
                }
            )
            self.meta = self.get(
                timeout=720 if accelerated else 360, startup_abort=startup_abort
            )
            if self.meta.pop("kind") != "ready":
                raise RuntimeError("Missing readiness message")
            kernels.verify_precision(vars(args), self.meta)
            self.meta["gpu"] = card
            if peers:
                if self.meta.get("tensor_parallel") != len(group):
                    raise RuntimeError(
                        "Policy did not start the requested tensor group"
                    )
                self.meta["gpu_group"] = group
            save(root / "checkpoint.json", self.meta)
        except BaseException:
            peer.close()
            self.close(grace=0)
            raise

    def send(self, obj):
        self.sock.sendall(
            json.dumps(obj, ensure_ascii=False, allow_nan=False).encode() + b"\n"
        )

    def _listen(self):
        try:
            with self.sock.makefile("rb") as source:
                for line in source:
                    self.messages.put(json.loads(line))
        finally:
            self.messages.put(
                {"kind": "error", "reason": "Model worker disconnected. See policy.log"}
            )

    def get(self, timeout=0, *, startup_abort=None):
        deadline = time.monotonic() + timeout if startup_abort is not None else None
        while True:
            _check_starting(startup_abort)
            wait = (
                timeout
                if deadline is None
                else min(0.2, max(0, deadline - time.monotonic()))
            )
            try:
                packet = self.messages.get(timeout=wait)
                break
            except queue.Empty:
                if deadline is not None and time.monotonic() < deadline:
                    continue
                if timeout:
                    raise TimeoutError("Model startup timed out") from None
                return None
        if packet["kind"] == "error":
            raise RuntimeError(packet["reason"])
        return packet

    def submit(self, request):
        self.seq += 1
        self.send(dict(request, seq=self.seq))
        return self.seq

    def cancel(self, seq):
        self.send({"seq": seq, "cancel": True})

    def close(self, *, grace=20):
        try:
            self.sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        if self.proc is not None:
            _close_process_group(self.proc, grace=grace)
            self.proc = None
        if self.reader is not None:
            self.reader.join(timeout=3)
        self.sock.close()


def health(url):
    with build_opener(ProxyHandler({})).open(url + "/health", timeout=4) as res:
        return json.load(res)


def _check_starting(abort):
    if abort is not None and abort.is_set():
        raise InterruptedError("Startup stopped before both workers were ready")


@contextmanager
def sam3(root, args, policy_card, *, startup_abort=None):
    """Start and stop only this subprocess. The upstream GPU service binds to loopback."""
    mode = args.sam3_device
    home = args.home
    harness = home / "upstream/harness"
    path = args.checkpoint.resolve()
    _check_starting(startup_abort)
    if digest(path) != SAM3_SHA256:
        raise ValueError("Unexpected SAM3 checkpoint SHA-256")
    _check_starting(startup_abort)
    device = ""
    if mode == "same":
        device = policy_card["uuid"]
    elif mode != "cpu":
        device = idle(mode, args.visible)["uuid"]
    env = child_env(device)
    paths = [home / "sam3-src", home / "sam-deps", harness / "src"]
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in paths)
    command = [getattr(args, "sam_python", args.model_python), "-Bu"]
    if device:
        if env.get("STREAMRUA_CONTEXT_DIR"):
            env["PYTHONPATH"] += os.pathsep + str(ROOT)
            command.extend(["-m", "streamrua.v04.libero.sam_gpu", home])
        else:
            command.append(harness / "services/sam3_server.py")
        command.extend(["--cache-images", "10"])
    else:
        command.extend(
            [
                Path(__file__).with_name("sam_cpu.py"),
                "--fast-rua",
                home / "upstream",
                "--threads",
                "6",
            ]
        )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command.extend(["--port", str(port), "--checkpoint", path])
    _check_starting(startup_abort)
    with (root / "sam3.log").open("xb") as log:
        proc = subprocess.Popen(
            command,
            env=env,
            cwd=ROOT,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                _check_starting(startup_abort)
                if proc.poll() is not None:
                    raise RuntimeError("SAM3 exited. See sam3.log")
                try:
                    status = health(url)
                except (URLError, TimeoutError):
                    time.sleep(0.25)
                    continue
                if not (
                    status.get("ok")
                    and status.get("pid") == proc.pid
                    and status.get("checkpoint") == str(path)
                ):
                    raise RuntimeError("Unexpected process on the SAM3 port")
                break
            else:
                raise TimeoutError("Local SAM3 startup timed out. See sam3.log")
            save(
                root / "sam3.json",
                {
                    "device": status["gpu_name"],
                    "gpu": device or None,
                    "sha256": SAM3_SHA256,
                    "upstream_gpu_service": bool(device),
                },
            )
            yield url
        finally:
            _close_process_group(proc, grace=0)
