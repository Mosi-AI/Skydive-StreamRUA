"""Inspect the client and voice installation. Never connect or reserve a trial."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import wave
from importlib.metadata import version
from pathlib import Path

from streamrua.bench.recorder import hashfile
from streamrua.v05 import SCENES, TURNS, png
from streamrua.v05.ledger import BASE, SOUNDS

ASR = {
    "encoder.int8.onnx": "5ac51e27981bb4dab01bb9be4958453ba50c3b61c063ddda0eab23fd3671aa4f",
    "joiner.int8.onnx": "b34584dc6f561089e1d747fedebb3765f2caa72c927ef54d7ca55e5ae40a814b",
    "decoder.onnx": "06522ad63cec0fdf6809f4e1db9bb4f7d710c34582e3b35db62ac60eccafac7e",
    "tokens.txt": "6193c7ea1c96d0d9a1e9652789b40d13a8a913b434a5451e93158f5a09fd6652",
}
EXTRA = {
    "libero": ["mujoco", "robosuite", "rpent-liberopro", "opencv-python", "scipy"],
    "twin": ["sapien", "scipy", "opencv-python", "imageio-ffmpeg"],
    "dojo": ["imageio-ffmpeg"],
}


def check_voice(scene, path=SOUNDS):
    clips = json.loads((path / "credits.json").read_text())["clips"]
    total = 0
    for i in range(1, TURNS[scene] + 1):
        name = f"{scene}/{i}.wav"
        expected = clips[name]
        with wave.open(str(path / name), "rb") as f:
            if (
                f.getparams()[:4] != (1, 2, 16000, expected["samples"])
                or f.getcomptype() != "NONE"
                or hashfile(path / name) != expected["sha256"]
            ):
                raise ValueError("Voice mismatch " + name)
            total += f.getnframes()
    return total


def check_asr():
    home = Path(os.getenv("STREAMRUA_HOME", BASE / ".local"))
    python = os.getenv("STREAMRUA_ASR_PY", str(home / "voice/bin/python"))
    root = Path(
        os.getenv(
            "STREAMRUA_ASR_DIR",
            home / "sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30",
        )
    )
    for f, expected in ASR.items():
        if hashfile(root / f) != expected:
            raise ValueError("Zipformer digest mismatch " + f)
    return subprocess.check_output(
        [
            python,
            "-IB",
            "-c",
            "from importlib.metadata import version; print(version('sherpa-onnx'))",
        ],
        text=True,
        timeout=15,
    ).strip()


def inspect(scene, *, external=False):
    if os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use the CPU client launcher ./run.sh v05 doctor")
    if not external and not shutil.which("codex"):
        raise FileNotFoundError("Astra requires an authorized codex executable on PATH")
    result = {
        "scene": scene,
        "python": platform.python_version(),
        "packages": {n: version(n) for n in ["numpy", "Pillow", *EXTRA[scene]]},
        "voice_samples": check_voice(scene),
        "sherpa-onnx": check_asr(),
        "png": png.backend.__name__,
        "policy": (
            "External vision API selected. No connection attempted."
            if external
            else "codex on PATH. No authentication or model call attempted."
        ),
    }
    if scene == "libero":
        mesa = Path(os.environ["STREAMRUA_MESA"]) / "usr/lib/x86_64-linux-gnu"
        native = Path(os.environ["V05_LIBERO_HOME"])
        for path in (
            mesa / "libOSMesa.so",
            native / "upstream/harness/src/rua_harness/benches/libero/sim.py",
            native / "pro/assets/stable_hope_objects",
        ):
            if not path.exists():
                raise FileNotFoundError(path)
        result["graphics"] = "OSMesa library present"
    elif scene == "twin":
        from streamrua.v05.twin.adapter import _check_cpu

        _check_cpu()
        result["graphics"] = "lavapipe manifest and Panda URDF verified"
    else:
        result["worker"] = "Client only. No native GPU, Kit or socket access."
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", choices=SCENES)
    cli.add_argument(
        "--external", action="store_true", help="Using --api-base instead of Codex"
    )
    args = cli.parse_args()
    try:
        print(json.dumps(inspect(args.scene, external=args.external), indent=2))
    except (
        OSError,
        ImportError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as e:
        cli.exit(1, f"{args.scene} check failed. {e}\n")
