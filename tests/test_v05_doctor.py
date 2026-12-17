"""Offline checks may read an input clip, never reserve a trial or open Kit."""

import shutil
from pathlib import Path

import pytest

from tools.v05 import doctor


def test_three_fixed_voice_sets():
    assert {s: doctor.check_voice(s) for s in doctor.SCENES} == {
        "libero": 71220,
        "twin": 138282,
        "dojo": 299660,
    }


def test_refuse_changed_voice(tmp_path):
    shutil.copy(doctor.SOUNDS / "credits.json", tmp_path)
    shutil.copytree(doctor.SOUNDS / "libero", tmp_path / "libero")
    clip = tmp_path / "libero/2.wav"
    data = clip.read_bytes()
    clip.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="Voice mismatch"):
        doctor.check_voice("libero", tmp_path)


def test_dojo_preflight_needs_no_kit(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("V05_REGISTRY", str(tmp_path / "registry"))
    monkeypatch.setenv("STREAMRUA_V05_ISAAC_SOCKET", str(tmp_path / "unused"))
    monkeypatch.setattr(doctor.shutil, "which", lambda _: Path("/bin/unused"))
    monkeypatch.setattr(doctor, "version", lambda _: "test")
    monkeypatch.setattr(doctor, "check_asr", lambda: "test")
    assert doctor.inspect("dojo")["voice_samples"] == 299660
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="CPU client"):
        doctor.inspect("dojo")
