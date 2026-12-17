"""Serve the recordings locally, including byte ranges for frame-accurate MP4 seeks."""

import argparse
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

DOCS = Path(__file__).resolve().parents[1] / "docs"


def interval(header, size):
    """Return inclusive byte offsets. Multipart ranges fall back to a full response."""
    if not header or "," in header:
        return None
    match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", header.strip())
    if not match:
        return None
    start, end = match.groups()
    if not start:
        if not end or int(end) == 0:
            raise ValueError("Invalid suffix")
        first, last = max(0, size - int(end)), size - 1
    else:
        first = int(start)
        last = min(int(end), size - 1) if end else size - 1
    if first > last:
        raise ValueError("Unsatisfiable range")
    return first, last


class Gallery(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    homepage = "index.html"

    def do_GET(self):
        self.serve(True)

    def do_HEAD(self):
        self.serve(False)

    def serve(self, body):
        try:
            name = unquote(urlsplit(self.path).path).lstrip("/") or self.homepage
            path = (DOCS / name).resolve()
            if not path.is_relative_to(DOCS) or not path.is_file():
                return self.send_error(404)
            size = path.stat().st_size
        except (OSError, ValueError, RuntimeError):
            return self.send_error(400)
        try:
            bounds = interval(self.headers.get("Range"), size)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        first, last = bounds if bounds else (0, size - 1)
        mime = {
            ".vtt": "text/vtt",
            ".gz": "application/gzip",
            ".webp": "image/webp",
        }.get(
            path.suffix,
            mimetypes.guess_type(str(path))[0] or "application/octet-stream",
        )
        self.send_response(206 if bounds else 200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(last - first + 1))
        if bounds:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        if body:
            with path.open("rb") as f:
                f.seek(first)
                while f.tell() <= last:
                    data = f.read(min(256 * 1024, last - f.tell() + 1))
                    if not data:
                        break
                    self.wfile.write(data)

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            pass  # A client may cancel a request to switch clips.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", nargs="?", type=int, default=8127)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--v04", action="store_true", help="Open the v0.4 showcase")
    select.add_argument("--v05", action="store_true", help="Open the v0.5 gallery")
    args = parser.parse_args()
    if args.v05:
        Gallery.homepage = "v05-showcase.html"

    with ThreadingHTTPServer(("127.0.0.1", args.port), Gallery) as server:
        print(
            f"Skydive StreamRUA preview   http://127.0.0.1:{server.server_port}/",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
