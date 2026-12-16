"""Local RoboDojo IPC. v2 RGB, v3 RGB + aligned optical-axis depth in metres."""

from __future__ import annotations

import json
import math
import os
import socket
import struct
from pathlib import Path

RGB_BYTES = 640 * 480 * 3
VERSION = 2
RGBD_VERSION = 3
DEPTH_BYTES = 640 * 480 * 4
DEPTH_FORMAT = "distance_to_image_plane_f32le_m"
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

    def __init__(self, path=None, timeout=240, *, depth=False):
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
        self.version = RGBD_VERSION if depth else VERSION
        self.depth = None

    def request(self, op, action=None, *, grasp=None, score_target=None):
        seq = self.step + 1
        if action is not None:
            check_action(action)
        request = {"v": self.version, "op": op, "step": seq, "action": action}
        if self.version == VERSION:
            if score_target is not None:
                raise ValueError("Reset-only scoring requires RGB-D")
            request["grasp"] = grasp
        elif grasp is not None:
            raise ValueError("RGB-D episodes have no grasp command")
        elif score_target is not None:
            if op != "reset" or seq or score_target not in ("car", "shampoo"):
                raise ValueError("Select the scoring target at reset only")
            request["score_target"] = score_target
        send(self.sock, request)
        answer = receive(self.sock)
        if "error" in answer:
            raise RuntimeError(f"Native RoboDojo failed: {answer['error']}")
        if answer.get("v") != self.version or answer.get("step") != seq:
            raise RuntimeError("Stale or incompatible native RoboDojo response")
        depth = self.version == RGBD_VERSION and op != "shutdown"
        if depth and answer.get("cam_head", {}).get("depth") != DEPTH_FORMAT:
            raise RuntimeError("Missing or incompatible head depth")
        rgb = b"" if op == "shutdown" else read_exact(self.sock, RGB_BYTES)
        self.depth = read_exact(self.sock, DEPTH_BYTES) if depth else None
        self.step = seq
        return answer, rgb

    def close(self):
        self.sock.close()
