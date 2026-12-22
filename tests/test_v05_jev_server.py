"""Real loopback transport with an in-memory engine. No weights, cloud calls, or simulator."""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import closing
from http.client import HTTPConnection
from types import SimpleNamespace

import pytest
from PIL import Image

from streamrua.v05.runtime import jev
from tools.v05 import jev_server as service

QUESTIONS = {"q": {"type": "choice", "criteria": {"A": "one", "B": "two"}}}
ANSWER = {"decision": "B", "probabilities": {"A": 0.2, "B": 0.8}}


@pytest.mark.skipif(os.getenv("V05_TEST_JEV") != "1", reason="opt-in local GPU inference")
def test_live_jev_protocol(tmp_path):
    """Probe the deployed model through the real client, under its normal deadlines."""
    image = tmp_path / "swatch.png"
    Image.new("RGB", (224, 224), (210, 35, 30)).save(image)
    colors = {"R": "红色", "G": "绿色", "B": "蓝色"}
    visual = {"color": jev._question("画面主要是什么颜色？", colors)}
    start = time.monotonic()
    reply = jev.with_images("一张色卡", visual, [image])
    label, _ = jev.distribution(reply["color"], colors)
    print(f"Jev image: {label}, {time.monotonic() - start:.3f} s")
    assert label == "R"
    start = time.monotonic()
    reply = jev._ask("先暂停一下。", {"intent": jev._question("判断意图", jev.INTENTS)})
    label, _ = jev.distribution(reply["intent"], jev.INTENTS)
    print(f"Jev text: {label}, {time.monotonic() - start:.3f} s")
    assert label == "HOLD"


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    seen = []

    def predict(packet):
        for name in packet.get("images", []):
            with Image.open(tmp_path / "images" / name) as image:
                image.verify()
        seen.append(packet)
        return {"answers": {"q": ANSWER}}

    with service.serving(
        tmp_path, 0, lambda *_: SimpleNamespace(predict=predict)
    ) as server:
        host, port = server.server_address
        assert host == "127.0.0.1"
        monkeypatch.setenv("V05_JEV_HOME", str(tmp_path))
        monkeypatch.setenv("V05_JEV_PORT", str(port))
        worker = threading.Thread(target=server.serve_forever, args=(0.02,))
        worker.start()
        try:
            yield server, seen
        finally:
            server.shutdown()
            worker.join()


def test_existing_client_and_ephemeral_images(endpoint, tmp_path):
    server, seen = endpoint
    with closing(HTTPConnection(*server.server_address, timeout=2)) as c:
        c.request("GET", "/health")
        assert json.load(c.getresponse()) == {"model": jev.MODEL, "ready": True}
    key = tmp_path / "api.key"
    assert key.stat().st_mode & 0o077 == 0
    assert service.bearer(key) == server.bearer
    assert jev._ask("文本", QUESTIONS)["q"] == ANSWER
    path = tmp_path / "frame.png"
    Image.new("RGB", (16, 12)).save(path)
    result = jev.with_images("视觉", QUESTIONS, [path])
    assert jev.distribution(result["q"], QUESTIONS["q"]["criteria"])[0] == "B"
    assert seen[0] == {"state": "文本", "questions": QUESTIONS}
    assert seen[1]["state"] == "视觉" and len(seen[1]["images"]) == 1
    assert not list((tmp_path / "images").iterdir())


def test_invalid_inputs_do_not_reach_engine(endpoint, tmp_path):
    server, seen = endpoint

    def post(body, auth=None):
        with closing(HTTPConnection(*server.server_address, timeout=2)) as c:
            headers = {
                "Content-Type": "application/json",
                "Authorization": auth or server.bearer,
            }
            c.request("POST", "/predict", body, headers)
            response = c.getresponse()
            assert server.bearer.encode() not in response.read()
            return response.status

    assert post(b"{}", "Bearer wrong") == 401
    assert post(b"{") == post(b"{}") == 400
    target = tmp_path / "private.png"
    target.write_bytes(b"private")
    (server.images / "link.png").symlink_to(target)
    for images in (
        "a",
        [str(target)],
        ["../private.png"],
        ["link.png"],
        ["missing.png"],
        [{}],
    ):
        packet = {"state": "x", "questions": QUESTIONS, "images": images}
        assert post(json.dumps(packet)) == 400
    assert not seen


def test_busy_port_does_not_load_another_checkpoint(endpoint, tmp_path):
    server, _ = endpoint
    with (
        pytest.raises(OSError),
        service.serving(tmp_path, server.server_port, lambda *_: pytest.fail("loaded")),
    ):
        pytest.fail("bound twice")


def test_existing_key_is_never_replaced(tmp_path):
    path = tmp_path / "api.key"
    path.write_text("existing\n")
    assert service.bearer(path) == "Bearer existing"
    path.write_text("")
    with pytest.raises(ValueError, match="api.key"):
        service.bearer(path)
    assert path.read_bytes() == b""


def test_install_pins_revision_reuses_files_and_verifies_before_loading(
    tmp_path, monkeypatch
):
    downloads = []
    code = b"raise AssertionError('must not import at setup')"
    index = json.dumps({"weight_map": {"w": "one.safetensors"}}).encode()
    monkeypatch.setattr(service, "INFERENCE_SHA256", hashlib.sha256(code).hexdigest())
    monkeypatch.setattr(service, "INDEX_SHA256", hashlib.sha256(index).hexdigest())
    monkeypatch.setattr(service, "WEIGHT_BYTES", 1)

    def download(repo, revision, local_dir, **kwargs):
        downloads.append((repo, revision))
        local_dir.mkdir(exist_ok=True)
        (local_dir / "inference.py").write_bytes(code)
        (local_dir / "model.safetensors.index.json").write_bytes(index)
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "chat_template.jinja",
            "one.safetensors",
        ):
            (local_dir / name).write_bytes(b"x")

    cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(__version__="test", cuda=cuda)
    )
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(Qwen3_5ForConditionalGeneration=object)
    )
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download)
    )
    service.prepare(tmp_path)
    service.prepare(tmp_path)
    assert downloads == [(f"internlm/{jev.MODEL}", service.REVISION)]
    model = tmp_path / "model"
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        service.load_engine(model, tmp_path / "images")
    (model / "one.safetensors").write_bytes(b"wrong size")
    with pytest.raises(ValueError, match="size"):
        service.prepare(tmp_path)
    (model / "one.safetensors").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        service.prepare(tmp_path)
    (model / "model.safetensors.index.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="weight index"):
        service.prepare(tmp_path)
    (model / "inference.py").write_bytes(b"modified")
    with pytest.raises(ValueError, match="inference.py"):
        service.load_engine(model, tmp_path / "images")
    assert len(downloads) == 1


def test_run_sh_uses_external_interpreter_and_preserves_server_gpu(tmp_path):
    home = tmp_path / "service root"
    python = tmp_path / "existing python"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@"\n')
    python.chmod(0o700)
    env = dict(
        os.environ, V05_JEV_PY=str(python), V05_JEV_HOME=str(home), CUDA_VISIBLE_DEVICES="3"
    )

    def run(*args):
        return subprocess.check_output(
            [service.ROOT / "run.sh", *args], env=env, cwd=tmp_path, text=True
        ).splitlines()

    assert run("setup", "jev")[-2:] == ["tools/v05/jev_server.py", "--prepare"]
    assert not home.exists()
    env.pop("V05_JEV_PY")
    default = home / ".venv" / "bin" / "python"
    default.parent.mkdir(parents=True)
    default.symlink_to(python)
    assert run("jev") == ["3", "-IB", "tools/v05/jev_server.py"]


def test_repository_is_not_a_service_home():
    with pytest.raises(ValueError, match="outside"):
        service.external_home(service.ROOT / "model")
