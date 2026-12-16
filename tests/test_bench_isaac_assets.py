"""Offline installer tests. All payloads and HTTP responses here are synthetic."""

import http.client
import io
import json
import os
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from tools import setup_isaac_assets as assets

URDF = "Assets/Robots/x5/X5A.urdf"
MATERIAL = f"external/{assets.HOST}/Materials/2023_1/Base/Metals/fixture.mdl"
PAYLOADS = {
    assets.TEMPLATE: b"base: ${ASSETS_PATH}/Assets/Robots/x5\nurdf: $ASSETS_PATH/Assets/Robots/x5/X5A.urdf\n",
    URDF: b"test robot",
    MATERIAL: b"test material",
}
ENTRIES = {name: sha256(data).hexdigest() for name, data in PAYLOADS.items()}


class Response(io.BytesIO):
    status = 200

    def geturl(self):
        return assets.DATASET + URDF


class ManifestTests(unittest.TestCase):
    def test_fixed_selection_and_source_urls(self):
        base = assets.manifest(False)
        all_files = assets.manifest(True)
        self.assertEqual((len(base), len(all_files)), (102, 111))
        self.assertIn(assets.TEMPLATE, base)
        self.assertNotIn(assets.CONFIG, all_files)
        layouts = {f"Assets/Eval_Layout/RoboDojo/arx_x5/0/general_pickup_{i}.json" for i in range(4)}
        self.assertEqual({n for n in base if "Eval_Layout" in n}, layouts)
        self.assertEqual(sum(n.endswith(".usdz") for n in base), 11)
        self.assertTrue(all(assets.url_for(n) == assets.DATASET + n for n in base))
        extra = set(all_files) - set(base)
        self.assertEqual(sum(n.endswith(".mdl") for n in extra), 3)
        self.assertEqual(sum(n.endswith(".png") for n in extra), 6)
        for name in extra:
            self.assertEqual(assets.url_for(name), "https://" + name.removeprefix("external/"))
            self.assertTrue(assets.url_for(name).startswith(f"https://{assets.HOST}/Materials/2023_1/"))

    def test_altered_manifest_rejected(self):
        with TemporaryDirectory() as tmp:
            altered = Path(tmp) / "bad.sha256"
            altered.write_text(assets.MANIFEST.read_text().replace("ARX.usd", "other.usd"))
            with patch.object(assets, "MANIFEST", altered):
                self.assertRaises(assets.AssetError, assets.manifest, True)

    def test_outside_paths_and_unlisted_origins_rejected(self):
        for name in (
            "Assets/../out",
            "Assets//out",
            "Assets/%2e",
            "Assets/./out",
            "Assets/file?x",
            "external/elsewhere/asset",
            assets.CONFIG,
            "../Assets/a",
        ):
            with self.subTest(name=name):
                self.assertRaises(assets.AssetError, assets.url_for, name)


class InstallationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = stack.enter_context(TemporaryDirectory(prefix="isaac-assets-fixture-"))
        self.root = Path(tmp) / "new assets"
        self.source = Path(tmp) / "input"
        stack.enter_context(redirect_stderr(io.StringIO()))
        self.request = stack.enter_context(
            patch.object(assets, "urlopen", side_effect=AssertionError("Unexpected network request"))
        )

    def put(self, root, name, data):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def seed(self, root):
        for name, data in PAYLOADS.items():
            self.put(root, name, data)

    def test_missing_verify_only_never_writes_or_connects(self):
        self.assertEqual(assets.main(["--root", str(self.root), "--verify-only"]), 1)
        self.assertFalse(self.root.exists())
        self.assertRaises(assets.AssetError, assets.setup, self.root, ENTRIES, offline=True)
        self.assertFalse(self.root.exists())
        self.request.assert_not_called()

    def test_offline_copy_local_expansion_and_recheck(self):
        self.seed(self.source)
        self.put(self.source, assets.CONFIG, b"configuration from a different host")
        data = assets.setup(self.root, ENTRIES, reuse=self.source, offline=True)
        self.assertEqual((data["copied"], data["downloaded"], data["curobo"]), (3, 0, "created"))
        for name in ENTRIES:
            self.assertFalse((self.root / name).samefile(self.source / name))
        config = (self.root / assets.CONFIG).read_text()
        self.assertIn(str(self.root / URDF), config)
        self.assertNotIn("ASSETS_PATH", config)
        before = {p: p.stat() for p in self.root.rglob("*")}
        again = assets.setup(self.root, ENTRIES)
        self.assertEqual((again["existing"], again["curobo"]), (3, "verified"))
        self.assertEqual(again, assets.setup(self.root, ENTRIES, verify_only=True))
        for path, info in before.items():
            self.assertEqual((path.stat().st_ino, path.stat().st_mtime_ns), (info.st_ino, info.st_mtime_ns))
        self.request.assert_not_called()

    def test_runtime_prefix_is_data_only_and_not_written(self):
        self.seed(self.root)
        runtime = self.source / "container"
        assets.setup(self.root, ENTRIES, runtime_root=runtime)
        self.assertFalse(runtime.exists())
        path = self.root / assets.CONFIG
        config = path.read_bytes()
        self.assertIn(str(runtime / URDF).encode(), config)
        self.assertRaisesRegex(assets.AssetError, "curobo.yml", assets.setup, self.root, ENTRIES)
        self.assertEqual(path.read_bytes(), config)
        self.request.assert_not_called()

    def test_invalid_runtime_prefix_stops_before_any_transfer(self):
        for path in (Path("relative"), self.root / "bad\nvalue", self.root / "bad #comment"):
            with self.subTest(path=path):
                self.assertRaises(assets.AssetError, assets.setup, self.root, ENTRIES, runtime_root=path)
        self.assertFalse(self.root.exists())
        self.request.assert_not_called()

    def test_verify_requires_generated_config_and_never_creates_it(self):
        self.seed(self.root)
        self.assertRaisesRegex(
            assets.AssetError, "Missing .*curobo.yml", assets.setup, self.root, ENTRIES, verify_only=True
        )
        self.assertFalse((self.root / assets.CONFIG).exists())
        self.request.assert_not_called()

    def test_existing_mismatch_aborts_before_missing_downloads(self):
        bad = self.put(self.root, MATERIAL, b"keep")
        self.assertRaisesRegex(assets.AssetError, "SHA-256 mismatch", assets.setup, self.root, ENTRIES)
        self.assertEqual(bad.read_bytes(), b"keep")
        self.assertFalse((self.root / "Assets").exists())
        self.request.assert_not_called()

    def test_only_missing_files_requested_and_existing_files_preserved(self):
        self.put(self.root, assets.TEMPLATE, PAYLOADS[assets.TEMPLATE])
        self.put(self.source, URDF, PAYLOADS[URDF])
        self.request.side_effect = [Response(PAYLOADS[MATERIAL])]
        result = assets.setup(self.root, ENTRIES, reuse=self.source)
        self.assertEqual((result["existing"], result["copied"], result["downloaded"]), (1, 1, 1))
        self.assertEqual(self.request.call_args.args[0].full_url, assets.url_for(MATERIAL))
        self.assertEqual((self.root / MATERIAL).read_bytes(), PAYLOADS[MATERIAL])
        self.request.assert_called_once()

    def test_failed_digest_retains_bytes_without_publishing_or_retrying(self):
        self.request.side_effect = [Response(b"wrong bytes")]
        with self.assertRaisesRegex(assets.AssetError, "SHA-256 mismatch") as error:
            assets.setup(self.root, ENTRIES)
        self.request.assert_called_once()
        self.assertFalse((self.root / assets.TEMPLATE).exists())
        (saved,) = self.root.rglob("*.part-*")
        self.assertIn(saved.name, str(error.exception))
        self.assertIn(sha256(b"wrong bytes").hexdigest(), str(error.exception))
        self.assertEqual(saved.read_bytes(), b"wrong bytes")
        self.seed(self.source)
        assets.setup(self.root, ENTRIES, reuse=self.source, offline=True)
        self.assertEqual(saved.read_bytes(), b"wrong bytes")

    def test_bad_reuse_input_cannot_fall_back_to_network(self):
        src = self.put(self.source, assets.TEMPLATE, b"bad source")
        with self.assertRaises(assets.AssetError):
            assets.setup(self.root, ENTRIES, reuse=self.source)
        self.assertEqual(src.read_bytes(), b"bad source")
        self.assertFalse((self.root / assets.TEMPLATE).exists())
        self.request.assert_not_called()

    def test_interrupted_external_body_keeps_partial_and_ready_base(self):
        class Interrupted(Response):
            def read(self, size):
                raise http.client.IncompleteRead(b"partial")

        self.request.side_effect = [
            Response(PAYLOADS[assets.TEMPLATE]),
            Response(PAYLOADS[URDF]),
            Interrupted(),
        ]
        with self.assertRaisesRegex(assets.AssetError, "IncompleteRead"):
            assets.setup(self.root, ENTRIES)
        self.assertFalse((self.root / MATERIAL).exists())
        (saved,) = self.root.rglob("*.part-*")
        self.assertEqual(saved.read_bytes(), b"partial")
        base = {n: h for n, h in ENTRIES.items() if n.startswith("Assets/")}
        self.assertEqual(assets.setup(self.root, base, verify_only=True)["curobo"], "verified")

    def test_no_follow_or_replace(self):
        self.root.mkdir()
        self.source.mkdir()
        (self.root / "Assets").symlink_to(self.source, target_is_directory=True)
        self.assertRaises(assets.AssetError, assets.setup, self.root, ENTRIES)
        self.assertEqual(list(self.source.iterdir()), [])
        self.request.assert_not_called()

    def test_reject_leaf_links_and_special_files(self):
        file = self.put(self.source, URDF, PAYLOADS[URDF])
        alias = self.root / URDF
        alias.parent.mkdir(parents=True)
        alias.symlink_to(file)
        self.assertRaises(assets.AssetError, assets.local_file, self.root, URDF)
        os.mkfifo(self.root / assets.CONFIG)
        self.assertRaises(assets.AssetError, assets.local_file, self.root, assets.CONFIG)
        self.assertEqual(file.read_bytes(), PAYLOADS[URDF])

    def test_atomic_publication_cannot_overwrite_concurrent_writer(self):
        path = self.put(self.root, URDF, b"other writer")
        with self.assertRaises(assets.AssetError):
            assets.publish(self.root, URDF, io.BytesIO(PAYLOADS[URDF]), ENTRIES[URDF])
        self.assertEqual(path.read_bytes(), b"other writer")

    def test_http_retry_only_for_transient_failure(self):
        url = assets.url_for(URDF)
        self.request.side_effect = [HTTPError(url, 503, "busy", None, None), Response(b"ok")]
        with patch.object(assets.time, "sleep"), assets.download(URDF) as source:
            self.assertEqual(source.read(), b"ok")
        self.assertEqual(self.request.call_args.args[0].full_url, url + "?download=true")
        self.request.side_effect = [HTTPError(url, 404, "missing", None, None)]
        self.assertRaisesRegex(assets.AssetError, "HTTP 404", assets.download, URDF)

    def test_cli_json_omits_local_paths(self):
        self.seed(self.root)
        output = io.StringIO()
        with patch.object(assets, "manifest", return_value=ENTRIES), redirect_stdout(output):
            self.assertEqual(assets.main(["--root", str(self.root), "--with-external", "--offline"]), 0)
        self.assertEqual(json.loads(output.getvalue())["downloaded"], 0)
        self.assertNotIn(str(self.root), output.getvalue())


if __name__ == "__main__":
    unittest.main()
