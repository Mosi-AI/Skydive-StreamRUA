"""Round-trip fresh buffers, queue ownership and byte-level filter boundaries."""

import io
import zlib
from contextlib import closing
from types import SimpleNamespace

import pytest

from streamrua.v05 import png
from streamrua.v05.audit import rows
from streamrua.v05.evidence import Log

Image = pytest.importorskip("PIL.Image")
pytest.importorskip("numpy")


@pytest.mark.parametrize("size", [(1, 1), (1, 23), (127, 1), (43, 97), (640, 480)])
def test_exact_rgb_and_crc(size, monkeypatch):
    w, h = size
    plane = bytes(range(256)) * ((3 * w * h + 255) // 256)
    reference = plane[: 3 * w * h]
    for backend in (png.backend, zlib):
        monkeypatch.setattr(png, "backend", backend)
        stream = png.encode(size, reference)
        with Image.open(io.BytesIO(stream)) as im:
            im.verify()
        with Image.open(io.BytesIO(stream)) as im:
            assert im.size == size and im.mode == "RGB" and im.tobytes() == reference


def test_partial_frame_rejected():
    with pytest.raises(ValueError, match="complete RGB8"):
        png.encode((2, 2), bytes(11))
    with pytest.raises(ValueError, match="complete RGB8"):
        png.encode((0, 2), b"")


def test_writer_owns_snapshot(tmp_path):
    source = Image.new("RGB", (120, 80), "orange")
    env = SimpleNamespace(info={}, step=0, film=lambda: source)
    with closing(Log(tmp_path)) as log:
        log.capture(env)
        source.paste((1, 2, 3), (0, 0, 120, 80))
        env.step += 1
        log.capture(env)
    first, second = rows(tmp_path / "frames.jsonl")
    for doc, expected in ((first, (255, 165, 0)), (second, (1, 2, 3))):
        with Image.open(tmp_path / doc["path"]) as image:
            assert image.getpixel((40, 2)) == expected
