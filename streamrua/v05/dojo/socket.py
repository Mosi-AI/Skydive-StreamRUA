"""Bind the client to a newly launched, single-use v0.5 worker."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from ...shared.dojo.protocol import Connection


def seal(path):
    """Use the filesystem socket identity, valid across a local bind mount."""
    path = Path(path).absolute()
    folder, endpoint = path.parent.stat(), path.lstat()
    if (
        folder.st_uid != os.getuid()
        or folder.st_mode & 0o077
        or endpoint.st_uid != os.getuid()
        or not stat.S_ISSOCK(endpoint.st_mode)
    ):
        raise PermissionError("Expected a local socket in an owned private directory")
    marker = path.with_name(path.name + ".v05")
    return marker, f"streamrua-v05 {endpoint.st_dev} {endpoint.st_ino}\n"


def connect(path):
    marker, expected = seal(path)
    if (
        marker.is_symlink()
        or not marker.is_file()
        or marker.stat().st_uid != os.getuid()
        or marker.read_text(encoding="ascii") != expected
    ):
        raise RuntimeError("No matching v0.5 Isaac worker receipt")
    return Connection(path)
