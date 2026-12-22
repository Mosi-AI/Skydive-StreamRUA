"""One private local Kit process per capture or read-only replay.

Use STREAMRUA_DOJO_ROOT for the upstream source tree, STREAMRUA_DOJO_ACTIVATE
for its prepared shell activation script, and STREAMRUA_DOJO_GPU for the host
GPU index shared by CUDA and Vulkan. No listener or reusable control socket.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

from ...bench.robodojo.isaac_protocol import (
    DEPTH_BYTES,
    RGB_BYTES,
    read_exact,
    receive,
    send,
)

SIZE = (1920, 1080)
FILM_BYTES = 3 * SIZE[0] * SIZE[1]
PROJECT = Path(__file__).resolve().parents[3]


def _spawn(fd, scratch, output):
    from tools.v05.dojo.materials import cache_dir, verify

    checkout = Path(os.getenv("STREAMRUA_DOJO_ROOT", PROJECT.parent / "RoboDojo/src"))
    checkout = checkout.expanduser().resolve(strict=True)
    activate = Path(os.getenv("STREAMRUA_DOJO_ACTIVATE", checkout.parent / "activate.sh"))
    activate = activate.expanduser().resolve(strict=True)
    gpu = int(os.getenv("STREAMRUA_DOJO_GPU", "0"))
    if gpu < 0 or not (checkout / "env").is_dir():
        raise ValueError("Invalid RoboDojo source tree or GPU index")
    materials = verify()
    cache = cache_dir() / "kit"
    cache.mkdir(parents=True, exist_ok=True)
    # Keep Isaac Lab, downloaded extension caches and all native logs out of
    # tracked source trees. The normal client need not import Isaac or torch.
    env = dict(
        os.environ,
        XDG_CACHE_HOME=str(cache / "cache"),
        TORCH_HOME=str(cache / "torch"),
        CUDA_CACHE_PATH=str(cache / "cuda"),
        MPLCONFIGDIR=str(cache / "mpl"),
        TMPDIR=str(scratch),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
    )
    env.pop("PYTHONUNBUFFERED", None)
    # run.sh masks GPU devices for the ordinary Python client and its audio
    # helpers. Only this explicitly selected native X5 subprocess uses Kit.
    if env.get("CUDA_VISIBLE_DEVICES") == "":
        env.pop("CUDA_VISIBLE_DEVICES")
    return subprocess.Popen(
        [
            "bash",
            "-ec",
            (
                'source "$1"; export PYTHONPATH="$2:$2/XPolicyLab:$3"; '
                'exec python -B -m tools.v05.dojo.native "$2" "$4" "$5" "$6" "$7"'
            ),
            "dojo-kit",
            str(activate),
            str(checkout),
            str(PROJECT),
            str(cache),
            str(materials),
            str(gpu),
            str(fd),
        ],
        cwd=scratch,
        env=env,
        pass_fds=(fd,),
        stdin=subprocess.DEVNULL,
        stdout=output,
        stderr=subprocess.STDOUT,
    )


class Session:
    """Bounded, ordered sensor RPC. Large trace data follows a small header."""

    def __init__(self, root, scene, view=None, *, replay=False):
        if type(replay) is not bool or replay != (view is not None):
            raise ValueError("Only a replay session takes a spectator view")
        self.replay = replay
        self._stack = ExitStack()
        try:
            scratch = Path(self._stack.enter_context(tempfile.TemporaryDirectory(prefix="dojo-")))
            self.log = (scratch if replay else Path(root)) / "isaac.log"
            output = self._stack.enter_context(self.log.open("xb"))
            self.conn, child = socket.socketpair()
            self._stack.enter_context(self.conn)
            with child:
                self.process = _spawn(child.fileno(), scratch, output)
            self._stack.callback(self._stop)
            self.conn.settimeout(480)
            settings = {"view": view} if replay else {}
            self.setup, self.first = self.call("open", scene=scene, replay=replay, **settings)
            self.conn.settimeout(100)
        except BaseException:
            self.close()
            raise

    def call(self, op, **fields):
        try:
            send(self.conn, {"op": op, **fields})
            reply = receive(self.conn)
            if "error" in reply:
                raise RuntimeError(f"RoboDojo {op} failed: {reply['error']}")
            if reply.get("op") != op:
                raise RuntimeError("RoboDojo response order mismatch")
            expect_film = self.replay and op == "render"
            if reply.get("has_film", False) is not expect_film:
                raise RuntimeError("Unexpected spectator channel")
            size = reply.pop("trace_bytes", 0)
            if type(size) is not int or not 0 <= size <= 16 * 1024 * 1024:
                raise ValueError("Unexpected native trace size")
            trace = read_exact(self.conn, size) if size else None
            rgb = depth = film = None
            if reply.get("has_image"):
                rgb = read_exact(self.conn, RGB_BYTES)
                depth = read_exact(self.conn, DEPTH_BYTES)
            if reply.get("has_film"):
                film = read_exact(self.conn, FILM_BYTES)
            return reply, (trace, rgb, depth, film)
        except (EOFError, OSError) as exc:
            with self.log.open("rb") as out:
                out.seek(max(0, self.log.stat().st_size - 1400))
                excerpt = out.read().decode(errors="replace")
            raise RuntimeError(f"RoboDojo {op} transport fault: {exc}\n{excerpt}") from exc

    def _stop(self):
        # EOF is the only way to end the episode. Only this child can be stopped.
        self.conn.close()
        try:
            self.process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def close(self):
        self._stack.close()


def encode(samples):
    return (json.dumps(samples, separators=(",", ":"), allow_nan=False) + "\n").encode()
