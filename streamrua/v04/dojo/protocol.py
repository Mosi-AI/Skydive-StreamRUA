"""Fixed-size v4 RGB-D plus an independent, simultaneous RTX spectator view.

The client sends only a seed on reset and explicit joint references thereafter.
The diagnostic part of the reply is deliberately separate from the sensors.
"""

from __future__ import annotations

import os
import socket
import stat
from pathlib import Path

from ...bench.robodojo.isaac_protocol import (
    DEPTH_BYTES,
    DEPTH_FORMAT,
    RGB_BYTES,
    check_action,
    read_exact,
    receive,
    send,
)

VERSION = 4
MODES = ("continuous", "on_request")
MAX_STEPS = 5_000
SENSOR_SIZE = (640, 480)
FILM_SIZES = ((1920, 1080), (1280, 720), (960, 540))


def validate_request(request: dict, step: int) -> str:
    if (
        type(request.get("v")) is not int
        or request["v"] != VERSION
        or type(request.get("step")) is not int
        or request["step"] != step
        or not 0 <= step <= MAX_STEPS
    ):
        raise ValueError("Invalid v4 Isaac envelope")
    op = request.get("op")
    fields = {"v", "step", "op"}
    if step == 0 and op == "reset":
        seed = request.get("seed")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected an unsigned 32-bit scene seed")
        fields.add("seed")
        if "capture" in request:
            if request["capture"] not in MODES:
                raise ValueError("Invalid capture mode")
            fields.add("capture")
    elif step > 0 and op == "sample":
        pass
    elif step > 0 and op == "step":
        check_action(request.get("action"))
        fields.add("action")
    elif step != 0 or op != "shutdown":
        raise ValueError("One reset per connection, then joint targets only")
    if request.keys() != fields:
        raise ValueError("Unexpected request fields")
    return op


class Connection:
    def __init__(self, path=None, timeout=300):
        location = path or os.getenv("STREAMRUA_V04_ISAAC_SOCKET")
        if not location:
            raise RuntimeError("Set STREAMRUA_V04_ISAAC_SOCKET to the v4 worker")
        path = Path(location).expanduser().absolute()
        parent = path.parent.stat()
        if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
            raise PermissionError("The v4 socket requires a private directory")
        info = path.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
            raise PermissionError("Expected a local v4 socket owned by this user")
        self.sock = socket.socket(socket.AF_UNIX)
        try:
            self.sock.settimeout(timeout)
            self.sock.connect(str(path))
        except BaseException:
            self.close()
            raise
        self.step = -1
        self.size = None
        self.mode = MODES[0]
        self._sampled = True

    def request(self, op, **fields):
        if op == "sample" and (
            self._sampled or self.step <= 0 or self.mode != "on_request"
        ):
            raise ValueError("No unobserved physics tick")
        seq = self.step + (op != "sample")
        packet = dict(v=VERSION, op=op, step=seq, **fields)
        validate_request(packet, seq)
        send(self.sock, packet)
        reply = receive(self.sock)
        if "error" in reply:
            raise RuntimeError(f"Isaac Sim worker failed: {reply['error']}")
        if reply.get("v") != VERSION or reply.get("step") != seq:
            raise RuntimeError("Incompatible or stale v4 simulation reply")
        if op == "shutdown":
            return
        if op == "reset":
            self.mode = fields.get("capture", MODES[0])
            if self.mode != reply.get("capture", MODES[0]):
                raise RuntimeError("Inconsistent capture mode")
        self._sampled = op != "step" or self.mode == "continuous"
        if self._sampled != bool(reply.get("has_image", True)):
            raise RuntimeError("Invalid exposure flag")
        if not self._sampled:
            self.step = seq
            return reply, None, None, None
        size = tuple(reply["film_size"])
        if (
            size not in FILM_SIZES
            or not all(type(v) is int for v in size)
            or (self.size and self.size != size)
            or reply["head"]["depth"] != DEPTH_FORMAT
        ):
            raise RuntimeError("Inconsistent RGB-D or film format")
        rgb = read_exact(self.sock, RGB_BYTES)
        depth = read_exact(self.sock, DEPTH_BYTES)
        film = read_exact(self.sock, size[0] * size[1] * 3)
        self.step, self.size = seq, size
        return reply, rgb, depth, film

    def close(self):
        self.sock.close()
