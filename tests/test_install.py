"""Offline checks for the archive and model downloaders."""

import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from streamrua import integrity
from tools import weights

CONTENT = b"12345678abcdefghXYZ"
EXPECTED = {"size": len(CONTENT), "sha256": hashlib.sha256(CONTENT).hexdigest()}


@pytest.mark.parametrize("recovered", [True, False])
def test_setup_retries_transport_errors_and_short_successful_transfers(
    tmp_path, recovered
):
    # An offline wget stub simulates a transport error followed by a silent
    # truncation. The last response is either valid or also truncated.
    script = r"""
source tools/setup.sh
sleep() { :; }
wget() {
    while [[ "$1" != -O ]]; do shift; done
    printf x >> "$home/attempts"
    case "$(cat "$home/attempts")" in
        x) return 4 ;;
        xx) printf truncated > "$2" ;;
        *) printf '%s' "$LAST" > "$2" ;;
    esac
}
download scene.tar.gz example.invalid "$DIGEST"
# A second install should reuse a verified cache without another request.
download scene.tar.gz example.invalid "$DIGEST"
"""
    result = subprocess.run(
        ["bash", "-c", script],
        check=False,
        cwd=Path(__file__).resolve().parents[1],
        env=dict(
            os.environ,
            STREAMRUA_HOME=str(tmp_path),
            DIGEST=EXPECTED["sha256"],
            LAST=CONTENT.decode() if recovered else "truncated",
        ),
        timeout=10,
        capture_output=True,
        text=True,
    )
    assert (tmp_path / "attempts").read_text() == "xxx"
    archive = tmp_path / "scene.tar.gz"
    if recovered:
        assert result.returncode == 0, result.stderr
        assert archive.read_bytes() == CONTENT
        assert not list(tmp_path.glob("*.partial"))
    else:
        assert result.returncode != 0
        assert not archive.exists()
        (fragment,) = tmp_path.glob("*.partial")
        assert fragment.read_bytes() == b"truncated"


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    model = tmp_path / "model.safetensors"
    manifest = tmp_path / "requirements" / "weights.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({model.name: EXPECTED}))
    monkeypatch.setattr(integrity, "MANIFEST", manifest)
    monkeypatch.setattr(weights, "ROOT", tmp_path)
    monkeypatch.setenv("STREAMRUA_WEIGHTS", str(tmp_path))
    monkeypatch.setattr(weights, "PART", 8)
    monkeypatch.setattr(
        weights, "time", SimpleNamespace(sleep=lambda _: None, time_ns=time.time_ns)
    )
    requests = []
    overrides = {}

    def urlopen(request, timeout):
        span = request.get_header("Range")
        requests.append(span)
        status, bounds, data = 200, None, CONTENT
        if span:
            first, last = map(int, span.removeprefix("bytes=").split("-"))
            status = 206
            bounds = f"bytes {first}-{last}/{len(CONTENT)}"
            data = CONTENT[first : last + 1]
        if span in overrides:
            status, bounds, data = overrides[span]
        reply = io.BytesIO(data)
        reply.status = status
        reply.headers = {"Content-Range": bounds} if bounds else {}
        return reply

    monkeypatch.setattr(weights.urllib.request, "urlopen", urlopen)
    return SimpleNamespace(model=model, requests=requests, overrides=overrides)


@pytest.mark.parametrize("split", [True, False])
def test_short_response_resumes_at_first_missing_byte(mirror, monkeypatch, split):
    if split:
        mirror.overrides["bytes=0-7"] = (206, "bytes 0-7/19", CONTENT[:3])
    else:
        monkeypatch.setattr(weights, "PART", 64)
        mirror.overrides[None] = (200, None, CONTENT[:3])
    weights.fetch(mirror.model, EXPECTED)
    assert ("bytes=3-7" if split else "bytes=3-18") in mirror.requests
    assert mirror.model.read_bytes() == CONTENT
    assert not list(mirror.model.parent.glob("*.part*"))


@pytest.mark.parametrize(
    "bad_reply",
    [
        (200, None, CONTENT[16:]),
        (206, "bytes 0-2/19", CONTENT[16:]),
        (206, "bytes 16-18/19", b""),
        (206, "bytes 16-18/19", CONTENT[16:] + b"!"),
    ],
)
def test_interrupted_download_reuses_only_completed_ranges(mirror, bad_reply):
    mirror.overrides["bytes=16-18"] = bad_reply
    with pytest.raises(RuntimeError):
        weights.fetch(mirror.model, EXPECTED)
    assert not mirror.model.exists()
    mirror.requests.clear()
    mirror.overrides.clear()
    weights.fetch(mirror.model, EXPECTED)
    assert mirror.requests == ["bytes=16-18"]
    assert mirror.model.read_bytes() == CONTENT


def test_same_size_corruption_is_quarantined_then_repaired(mirror):
    mirror.overrides["bytes=16-18"] = (206, "bytes 16-18/19", b"BAD")
    with pytest.raises(ValueError, match="SHA-256"):
        weights.fetch(mirror.model, EXPECTED)
    assert not mirror.model.exists()
    (evidence,) = mirror.model.parent.glob("*.failed-*.partial")
    assert evidence.read_bytes() == CONTENT[:16] + b"BAD"
    mirror.overrides.clear()
    weights.fetch(mirror.model, EXPECTED)
    assert mirror.model.read_bytes() == CONTENT and evidence.exists()


def test_install_does_not_overwrite_existing_files_or_redownload_valid_files(
    mirror, monkeypatch
):
    monkeypatch.setattr(sys, "argv", ["weights.py", "--download"])
    mirror.model.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        weights.main()
    assert mirror.model.read_bytes() == b"existing"
    mirror.model.write_bytes(CONTENT)
    weights.main()
    assert not mirror.requests


def test_verify_only_never_downloads_missing_weights(mirror, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["weights.py"])
    with pytest.raises(ValueError, match="Missing or invalid"):
        weights.main()
    assert not mirror.requests and not mirror.model.exists()


def test_integrity_cache_rechecks_replaced_files(mirror):
    mirror.model.write_bytes(CONTENT)
    assert integrity.verify_weights(mirror.model.parent) == EXPECTED["sha256"]
    replacement = mirror.model.with_suffix(".replacement")
    replacement.write_bytes(CONTENT[::-1])
    replacement.replace(mirror.model)
    with pytest.raises(ValueError, match="integrity"):
        integrity.verify_weights(mirror.model.parent)
    assert not mirror.requests


def test_file_replaced_while_hashing_is_rejected(mirror, monkeypatch):
    mirror.model.write_bytes(CONTENT)
    digest = integrity.digest

    def replace_during_read(path):
        value = digest(path)
        replacement = path.with_suffix(".replacement")
        replacement.write_bytes(CONTENT[::-1])
        replacement.replace(path)
        return value

    monkeypatch.setattr(integrity, "digest", replace_during_read)
    with pytest.raises(ValueError, match="integrity"):
        integrity.verify_weights(mirror.model.parent)
