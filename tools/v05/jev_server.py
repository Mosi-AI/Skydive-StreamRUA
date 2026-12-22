"""Serve a local Sage-Decision checkpoint for StreamRUA. One engine, one request at a time."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import secrets
import sys
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
MODEL = "Sage-Decision-1.5-27B"
REVISION = "455842e3e4e728536369920554037de8e3df6936"
# The upstream checkpoint ships executable Python. Verify the entry point before loading it.
INFERENCE_SHA256 = "ce3eca94821e4bf81a87f03a342cba2d5e76f8afa052816e440eb0af5776633b"
INDEX_SHA256 = "99036bd9d67b6c80752bf69c49cd6d0c614d366aace7a78b77e057d9aa5c36c9"
WEIGHT_BYTES = 54_713_605_512


def external_home(path):
    home = path.resolve()
    if home.is_relative_to(ROOT):
        raise ValueError("Set V05_JEV_HOME to a directory outside the repository")
    return home


def checkpoint(model):
    entry = model / "inference.py"
    if not entry.is_file():
        raise ValueError(f"Missing {entry}. Run ./run.sh setup jev first")
    if hashlib.sha256(entry.read_bytes()).hexdigest() != INFERENCE_SHA256:
        raise ValueError(
            "Unexpected Sage inference.py. Check the revision in docs/setup.md"
        )
    index = (model / "model.safetensors.index.json").read_bytes()
    if hashlib.sha256(index).hexdigest() != INDEX_SHA256:
        raise ValueError(
            "Unexpected Sage weight index. Check the revision in docs/setup.md"
        )
    shards = set(json.loads(index)["weight_map"].values())
    required = {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
    }
    if not shards or not all(
        (model / f).is_file() and (model / f).stat().st_size for f in required | shards
    ):
        raise ValueError(f"Incomplete checkpoint at {model}")
    if sum((model / f).stat().st_size for f in shards) != WEIGHT_BYTES:
        raise ValueError(f"Unexpected size of Sage weight files at {model}")
    return entry


def prepare(home):
    # Only setup may download files. A user-supplied model directory is read-only.
    home = external_home(home)
    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    model = home / "model"
    if not model.exists() and not model.is_symlink():
        from huggingface_hub import snapshot_download

        stage = home / f".download-{REVISION}"
        if stage.is_symlink():
            raise ValueError("Expected a private download directory")
        snapshot_download(
            f"internlm/{MODEL}", revision=REVISION, local_dir=stage, max_workers=2
        )
        checkpoint(stage)
        stage.rename(model)
    else:
        checkpoint(model)
    print(f"{MODEL} files checked in {model}")
    print(f"{Qwen3_5ForConditionalGeneration.__name__}, torch {torch.__version__}")


def load_engine(model, images):
    entry = checkpoint(model)
    import torch
    from PIL import Image

    # The upstream engine builds the full CPU model before moving it to CUDA.
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError(
            "Jev needs a BF16-capable GPU. Check CUDA_VISIBLE_DEVICES and PyTorch"
        )
    engine = runpy.run_path(str(entry))["DecisionEngine"](
        checkpoint=model,
        media_root=images,
        device="cuda",
        dtype="bfloat16",
        max_length=8192,
        max_pixels=1048576,
    )
    # Initialize the lazy vision processor before the first time-limited review.
    with TemporaryDirectory(dir=images) as tmp:
        path = Path(tmp) / "warmup.png"
        Image.new("RGB", (224, 224)).save(path)
        engine.predict(
            {
                "state": "Warmup",
                "questions": {
                    "tone": {"type": "choice", "criteria": {"A": "dark", "B": "light"}}
                },
                "images": [str(path.relative_to(images))],
            }
        )
    return engine


def bearer(path):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
    token = path.read_text(encoding="ascii").strip()
    if not token or not token.isprintable() or " " in token:
        raise ValueError("Invalid api.key. Expected a single nonempty token")
    return "Bearer " + token


def validate(data, root):
    if not isinstance(data, dict) or not isinstance(data.get("state"), str):
        raise TypeError
    questions = data.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError
    images = data.get("images", [])
    if not isinstance(images, list) or len(images) > 4:
        raise ValueError
    for name in images:
        if (
            not isinstance(name, str)
            or Path(name).is_absolute()
            or ".." in Path(name).parts
        ):
            raise ValueError
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            raise ValueError


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        # Keep private inputs, requests and credentials out of access logs.
        pass

    def reply(self, status, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        with suppress(ConnectionError):
            self.end_headers()
            self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            return self.reply(404, {"error": "Unknown endpoint"})
        self.reply(200, {"model": MODEL, "ready": True})

    def do_POST(self):
        if self.path != "/predict":
            return self.reply(404, {"error": "Unknown endpoint"})
        auth = self.headers.get("Authorization", "")
        if not auth.isascii() or not secrets.compare_digest(auth, self.server.bearer):
            return self.reply(401, {"error": "Unauthorized"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Expected JSON"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024 * 1024 or "Transfer-Encoding" in self.headers:
                raise ValueError
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            validate(data, self.server.images)
        except (TypeError, ValueError, OSError, RuntimeError):
            return self.reply(400, {"error": "Invalid request or local image path"})
        try:
            result = self.server.engine.predict(data)
        except (ValueError, TypeError, OSError, KeyError):
            return self.reply(422, {"error": "Invalid decision input"})
        except Exception as exc:  # noqa: BLE001 - Never expose private engine tracebacks.
            print(f"Jev inference failed ({type(exc).__name__})", file=sys.stderr)
            return self.reply(503, {"error": "Inference unavailable"})
        self.reply(200, result)


@contextmanager
def serving(home, port, load=load_engine):
    home = external_home(home)
    if not home.is_dir():
        raise ValueError(f"Missing {home}. Run ./run.sh setup jev first")
    # Reserve the port before allocating GPU memory, even on a shared host.
    with HTTPServer(("127.0.0.1", port), Handler, bind_and_activate=False) as server:
        server.server_bind()
        server.images = home / "images"
        if server.images.is_symlink():
            raise ValueError("Expected a private images directory")
        server.images.mkdir(mode=0o700, exist_ok=True)
        server.bearer = bearer(home / "api.key")
        server.engine = load(home / "model", server.images)
        server.server_activate()
        yield server


def main():
    parser = argparse.ArgumentParser(
        prog="./run.sh jev",
        description=__doc__,
        epilog="Set V05_JEV_HOME (containing model/), V05_JEV_PORT (18527), "
        "V05_JEV_PY and CUDA_VISIBLE_DEVICES before launch. See docs/setup.md.",
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Check or download the checkpoint without serving",
    )
    args = parser.parse_args()
    home = Path(os.environ.get("V05_JEV_HOME", ROOT.parent / "sage-decision-27b")).resolve()
    try:
        if args.prepare:
            return prepare(home)
        port = int(os.getenv("V05_JEV_PORT", "18527"))
        if not 1 <= port <= 65535:
            raise ValueError("V05_JEV_PORT must be between 1 and 65535")
        with serving(home, port) as server:
            print(f"{MODEL} ready at http://127.0.0.1:{port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
