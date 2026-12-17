"""Fast regression tests for GitHub links and loopback media delivery."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase

from tools.check_release import check_links
from tools.preview import DOCS, Gallery


class Links(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.file = Path("docs/v04/validation.md")
        (self.root / self.file).parent.mkdir(parents=True)
        self.link = "[Verification](docs/v04/validation.md)"

    def test_previous_push_missing_file(self):
        with self.assertRaisesRegex(
            ValueError, "Broken local link in README.md: docs/v04/validation.md"
        ):
            check_links(self.root, Path("README.md"), self.link, set())

    def test_existing_untracked_file_is_not_enough(self):
        (self.root / self.file).touch()
        with self.assertRaisesRegex(ValueError, "Broken local link"):
            check_links(self.root, Path("README.md"), self.link, set())
        check_links(self.root, Path("README.md"), self.link, {self.file})

    def test_nested_doc_query_fragment_and_escaped_link(self):
        (self.root / self.file).touch()
        check_links(
            self.root,
            Path("docs/index.html"),
            '<a href="v04/validation%2Emd?raw=true#checks">Read</a>',
            {self.file},
        )
        for html in ('<a href="../../private">', '<video poster="missing.webp">'):
            with self.assertRaisesRegex(ValueError, "Broken local link"):
                check_links(self.root, Path("docs/index.html"), html, {self.file})

    def test_missing_css_font_and_markdown_image(self):
        for name, text in (
            ("docs/ui/style.css", "src:url(../fonts/absent.ttf)"),
            ("README.md", '<img src="docs/absent.webp">'),
        ):
            with self.assertRaisesRegex(ValueError, "Broken local link"):
                check_links(self.root, Path(name), text, set())


class Quiet(Gallery):
    def log_message(self, *args):
        pass


class Player(TestCase):
    @classmethod
    def setUpClass(cls):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
        cls.port = server.server_port
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)

    def fetch(self, path, status=200, method="GET", **headers):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, headers=headers)
            response = conn.getresponse()
            self.assertEqual(response.status, status)
            return response.read(), response.headers
        finally:
            conn.close()

    def test_localized_landing_page_and_paths(self):
        body, _ = self.fetch("/?lang=zh")
        self.assertIn(b"media/trailer.mp4", body)
        self.assertIn(b"ui/app.js", body)
        self.fetch("/%2e%2e/run.sh", 404)
        self.fetch("/data/absent.json", 404)

    def test_all_media_seekable(self):
        files = sorted((DOCS / "media").glob("*.mp4"))
        self.assertEqual(len(files), 7)
        for file in files:
            path = "/media/" + file.name
            size = file.stat().st_size
            body, headers = self.fetch(path, method="HEAD")
            self.assertFalse(body)
            self.assertEqual(headers["Content-Type"], "video/mp4")
            self.assertEqual(int(headers["Content-Length"]), size)
            head, _ = self.fetch(path, 206, Range="bytes=0-63")
            tail, meta = self.fetch(path, 206, Range="bytes=-64")
            self.assertEqual(
                meta["Content-Range"], f"bytes {size - 64}-{size - 1}/{size}"
            )
            with file.open("rb") as fh:
                self.assertEqual(head, fh.read(64))
                fh.seek(-64, 2)
                self.assertEqual(tail, fh.read())
            self.fetch(path, 416, Range=f"bytes={size}-")
