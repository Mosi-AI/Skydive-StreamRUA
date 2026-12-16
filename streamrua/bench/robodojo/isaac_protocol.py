"""Local-only RoboDojo IPC. Bounded JSON headers and lossless, uncompressed RGB."""

from __future__ import annotations

import json
import math
import os
import socket
import struct
from pathlib import Path

RGB_BYTES = 640 * 480 * 3
VERSION = 2
JOINTS = {
    f"{side}_{part}_joint_state": size
    for side in ("left", "right")
    for part, size in (("arm", 6), ("ee", 1))
}


def check_action(action):
    if not isinstance(action, dict) or action.keys() != JOINTS.keys():
        raise ValueError("Expected both X5 arms and grippers")
    for key, size in JOINTS.items():
        values = action[key]
        if (
            not isinstance(values, list)
            or len(values) != size
            or not all(
                type(v) in (float, int)
                and math.isfinite(v)
                and (abs(v) <= math.tau if size == 6 else 0 <= v <= 1)
                for v in values
            )
        ):
            raise ValueError(f"Invalid joint target for {key}")


def send(conn, data):
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    if len(raw) > 65536:
        raise ValueError("Header too large")
    conn.sendall(struct.pack("!I", len(raw)) + raw)


def read_exact(conn, size):
    buf = bytearray(size)
    view = memoryview(buf)
    while view:
        n = conn.recv_into(view)
        if not n:
            raise EOFError("RoboDojo connection closed")
        view = view[n:]
    return bytes(buf)


def receive(conn):
    (size,) = struct.unpack("!I", read_exact(conn, 4))
    if not 0 < size <= 65536:
        raise ValueError("Invalid header size")
    data = json.loads(read_exact(conn, size))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")  # noqa: TRY004 - malformed wire payload
    return data


class Connection:
    """A single exclusive episode. Disconnecting releases the worker for a fresh reset."""

    def __init__(self, path=None, timeout=240):
        path = path or os.environ.get("STREAMRUA_ISAAC_SOCKET")
        if not path:
            raise RuntimeError(
                "Set STREAMRUA_ISAAC_SOCKET to the running bench_isaac_server.py socket"
            )
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(timeout)
        try:
            self.sock.connect(str(Path(path).expanduser()))
        except BaseException:
            self.close()
            raise
        self.step = -1

    def request(self, op, action=None, *, grasp=None):
        seq = self.step + 1
        if action is not None:
            check_action(action)
        send(
            self.sock,
            {"v": VERSION, "op": op, "step": seq, "action": action, "grasp": grasp},
        )
        answer = receive(self.sock)
        if "error" in answer:
            raise RuntimeError(f"Native RoboDojo failed: {answer['error']}")
        if answer.get("v") != VERSION or answer.get("step") != seq:
            raise RuntimeError("Stale or incompatible native RoboDojo response")
        rgb = b"" if op == "shutdown" else read_exact(self.sock, RGB_BYTES)
        self.step = seq
        return answer, rgb

    def close(self):
        self.sock.close()
