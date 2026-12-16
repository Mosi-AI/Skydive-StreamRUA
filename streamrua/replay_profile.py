"""Exact comparisons for the frozen MuJoCo recordings on two BLAS kernels.

A second reference is keyed by the check name AND the digest of the complete
original recording. It is never learned from the current run. New recordings
have no alternate and must match directly. See docs/REPLAY.md.
"""

from __future__ import annotations

import json
import os
import sys
from functools import cache
from hashlib import sha256
from pathlib import Path


def _encode(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(value):
    return sha256(_encode(value)).hexdigest()


@cache
def _haswell():
    path = Path(__file__).with_name("replay_profiles.json")
    return json.loads(path.read_text(encoding="utf-8"))


@cache
def _notice(kind):
    print(f"Verified {kind} against the OpenBLAS Haswell replay", file=sys.stderr)


def _alternate_enabled():
    return os.environ.get("STREAMRUA_STRICT_REPLAY") != "1" and os.environ.get(
        "OPENBLAS_CORETYPE", ""
    ).lower() in {"haswell", "zen"}


def _compare(kind, expected_hash, observed_hash, detail=""):
    if (
        _alternate_enabled()
        and _haswell().get(kind, {}).get(expected_hash) == observed_hash
    ):
        _notice(kind)
        return
    raise ValueError(
        f"{kind} differs from the recording{detail} "
        f"(expected SHA-256 {expected_hash}, observed {observed_hash})"
    )


def check(kind, expected, observed, *, detail=""):
    """Require a direct match or the measured pair for this specific check."""
    if expected != observed:
        _compare(kind, digest(expected), digest(observed), detail)


class Series:
    """Hash one ordered JSON array at a time, without retaining the trajectory.

    Compare complete sequences so a mixture of frames from different runs
    cannot pass. Snapshot each value before the next physics step mutates it.
    """

    def __init__(self, kind):
        self.kind = kind
        self._original = sha256(b"[")
        self._actual = sha256(b"[")
        self._size = 0
        self._first = None

    def append(self, expected, observed):
        original = _encode(expected)
        actual = _encode(observed)
        if self._first is None and original != actual:
            self._first = self._size
        if self._size:
            self._original.update(b",")
            self._actual.update(b",")
        self._original.update(original)
        self._actual.update(actual)
        self._size += 1

    @staticmethod
    def _finish(hasher):
        result = hasher.copy()
        result.update(b"]")
        return result.hexdigest()

    def verify(self):
        if self._first is not None:
            _compare(
                self.kind,
                self._finish(self._original),
                self._finish(self._actual),
                f" · first difference at record {self._first}",
            )
