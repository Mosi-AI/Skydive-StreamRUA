"""Check a local checkout. Optional model checks never allocate a CUDA context."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamrua.devices import allocate
from streamrua.replay_profile import check as check_profile
from streamrua.evidence import pixels_sha
from streamrua.integrity import verify_weights
from streamrua.physics import World, WIDTH, HEIGHT
from streamrua.voice import check_fixture
from traces import load, TRACE_DIR


def environment(name, python, extra=""):
    if not Path(python).is_file():
        raise FileNotFoundError(f"Run ./run.sh setup {name}")
    lock = ROOT / f"requirements/{name}.txt"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    if name != "sim":
        env.pop("PYTHONPATH", None)
    data = subprocess.check_output(
        [
            str(python),
            "-B",
            "-c",
            r"""
import sys,json
from importlib.metadata import version
from pathlib import Path
if sys.version_info[:2] != (3,10):
    raise ValueError("Use Python 3.10")
missing=[]
lines=Path(sys.argv[1]).read_text().splitlines()
for entry in lines:
    if not entry.strip() or entry.startswith("#"):continue
    if " @ " in entry:
        name,url=entry.split(" @ ")
        expected=url.rsplit("/",1)[1].split("-")[1].replace("%2B","+")
    else:
        name,expected=entry.split("==")
    actual=version(name)
    if actual!=expected:
        missing.append(f"{name} requires {expected}, found {actual}")
if missing: raise ValueError(missing)
print(len(lines))
"""
            + extra,
            str(lock),
        ],
        text=True,
        env=env,
        timeout=120,
    )
    print(f"OK  {name} environment · {data.strip().splitlines()[0]} locked packages")


def simulation():
    environment("sim", sys.executable)
    root = Path(os.environ["STREAMRUA_HOME"])
    if not (root / "LIBERO/REVISION").is_file():
        raise FileNotFoundError("Run ./run.sh setup sim")
    trace = load("D01", TRACE_DIR)
    ref = trace["metadata"]
    if (root / "LIBERO/REVISION").read_text().strip() != ref["libero"]:
        raise RuntimeError("LIBERO revision differs from the recorded scene")
    state = World(stream=True)
    try:
        digest = hashlib.sha256(state.bddl.read_bytes()).hexdigest()
        if digest != trace["task_sha256"]:
            raise ValueError("LIBERO scene digest")
        scene = state.camera()
        if scene.size != (WIDTH, HEIGHT):
            raise ValueError("Camera dimensions")
        if pixels_sha(scene) != trace["steps"][0]["rgb_sha256"]:
            raise ValueError(
                "The initial camera differs. Check the pinned Mesa libraries and LP_NUM_THREADS."
            )
        state.step([0.0] * 6 + [-1.0])
        check_profile(
            "First step",
            trace["steps"][1]["state_sha256"],
            state.state()["state_sha256"],
        )
    finally:
        state.close()
    from PIL import ImageFont

    ImageFont.truetype(os.environ["STREAMRUA_FONT"], 18)
    print(
        "OK  LIBERO · MuJoCo · OSMesa · initial RGB and first physical step · captions"
    )


def speech(python):
    """Exercise the D07 streaming protocol, including a second empty utterance."""
    fixture = ROOT / "assets/zh-correction-01.wav"
    check_fixture(fixture)
    with wave.open(str(fixture), "rb") as wav:
        chunks = list(iter(lambda: wav.readframes(1600), b""))
    messages = [*chunks, b"", bytes(3200), b""]
    reply = subprocess.check_output(
        [python, "-Bu", str(ROOT / "streamrua/asr.py")],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=""),
        timeout=90,
        input=b"".join(struct.pack("<I", len(b)) + b for b in messages),
    )
    rows = [json.loads(line) for line in reply.splitlines()]
    if len(rows) != len(messages) + 1 or rows[0].get("ready") is not True:
        raise RuntimeError("Incomplete recognizer response")
    partials = {row.get("text") for row in rows[1:-3] if row.get("text")}
    if not partials or rows[-3].get("text") != "还是橙汁不对改拿牛奶放进篮子":
        raise RuntimeError(f"D07 transcript check failed · {rows[-3]}")
    if any(row.get("text") != "" for row in rows[-2:]):
        raise RuntimeError("Unexpected transcript for silence after D07")
    print(
        f"OK  Local ASR · D07 · {len(chunks)} chunks · {len(partials)} distinct partials"
        " · final and reset · microphone untested"
    )


def check(args):
    print(
        "Skydive StreamRUA",
        platform.system(),
        platform.machine(),
        "Python",
        platform.python_version(),
    )
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("The pinned reference runtime uses x86-64 Linux")
    simulation()
    out = Path(os.environ["STREAMRUA_RUNS"])
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=out) as scratch:
        scratch.write(b"ok")
    space = shutil.disk_usage(out).free / 2**30
    print(f"OK  Run storage writable · {space:.1f} GiB free")
    if args.voice:
        python = os.environ["STREAMRUA_ASR_PY"]
        environment("voice", python)
        speech(python)
    if args.model:
        environment(
            "model",
            os.environ["STREAMRUA_MODEL_PY"],
            "\nfrom transformers import AutoProcessor, Qwen3_5ForConditionalGeneration\nimport torch, torchvision\n",
        )
        value = verify_weights(os.environ["STREAMRUA_WEIGHTS"])
        print("OK  Fast-RUA-4B-SFT · SHA-256", value)
    if args.gpus:
        cards, _ = allocate(args.gpus)
        print(
            "OK  Currently idle RTX 4090 indices", ", ".join(c["index"] for c in cards)
        )
    print("Checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        action="store_true",
        help="Verify packages and weights without using CUDA",
    )
    p.add_argument(
        "--voice", action="store_true", help="Check the optional speech recognizer"
    )
    p.add_argument(
        "--gpus",
        type=int,
        choices=[1, 4],
        help="Query available GPUs without reserving them",
    )
    try:
        check(p.parse_args())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print("Check failed —", exc, file=sys.stderr)
        raise SystemExit(1)
