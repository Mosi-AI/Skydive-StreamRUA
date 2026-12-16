"""Synthetic, offline tests. No GPU, driver, Kit runtime or external service required."""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import io
import json
import os
import stat
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import bench_isaac_check as check
from tools import prepare_isaac_experience as experience


class PreflightTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_source_version_is_not_rounded(self):
        with patch.object(Path, "read_text", return_value="535.179\n"):
            self.assertEqual(check.kernel_version(), "535.179")
        with patch.object(
            Path,
            "read_text",
            side_effect=[
                OSError(),
                "NVRM version: NVIDIA UNIX x86_64 Kernel Module  555.01.02  Thu",
            ],
        ):
            self.assertEqual(check.kernel_version(), "555.01.02")
        with patch.object(Path, "read_text", return_value="535.179-unverified"):
            self.assertIsNone(check.kernel_version())

    def test_icd_is_data_only(self):
        icd = self.root / "test.json"
        self.assertFalse(check.read_icd(icd))
        for name in (
            "__NV_VK_ICD__",
            "libGLX_mesa.so.0",
            "/wrong/libGLX_nvidia.so.0",
            check.GLX,
        ):
            icd.write_text(
                json.dumps(
                    {
                        "file_format_version": "1.0.0",
                        "ICD": {"library_path": name, "api_version": "1.3.242"},
                    }
                )
            )
            self.assertEqual(check.read_icd(icd), name == check.GLX)
        icd.write_text("[]" + " " * 65536)
        self.assertFalse(check.read_icd(icd))
        icd.unlink()
        os.mkfifo(icd)
        self.assertFalse(check.read_icd(icd))

    def test_vulkan_and_egl_manifests_are_distinct(self):
        manifest = self.root / "vendor.json"
        data = {"file_format_version": "1.0.0", "ICD": {"library_path": check.EGL}}
        manifest.write_text(json.dumps(data))
        self.assertTrue(check.manifest_ok(manifest, check.EGL))
        self.assertFalse(check.manifest_ok(manifest, check.GLX))
        data["ICD"]["library_path"] = check.GLX
        manifest.write_text(json.dumps(data))
        self.assertFalse(check.manifest_ok(manifest, check.GLX))
        data["ICD"]["api_version"] = "1.3.242"
        data["file_format_version"] = "invalid"
        manifest.write_text(json.dumps(data))
        self.assertFalse(check.manifest_ok(manifest, check.GLX))
        manifest.write_text('{"ICD":')
        self.assertFalse(check.manifest_ok(manifest, check.GLX))

    def test_kit_uses_half_open_intervals_and_separate_recommendations(self):
        rules = self.root / "requirements.json"
        low = {"major": 535, "minor": 110, "patch": 0, "build": 0}
        high = {"major": 535, "minor": 129, "patch": 3, "build": 0}
        suggested = {"major": 580, "minor": 1, "patch": 1, "build": 0}
        ranges = [
            {"blocked": True, "min": low, "max": high},
            {"blocked": False, "recommended": True, "max": suggested},
        ]
        config = {"version": 1, "rtx": {"linux-x86_64": ranges}}
        rules.write_text("// header\n" + json.dumps(config))
        self.assertFalse(check.rtx_blocked(rules, "535.99"))
        self.assertTrue(check.rtx_blocked(rules, "535.110"))
        self.assertTrue(check.rtx_blocked(rules, "535.129.02"))
        self.assertFalse(check.rtx_blocked(rules, "535.129.03"))
        self.assertFalse(check.rtx_blocked(rules, "535.179"))
        del ranges[0]["min"]
        rules.write_text(json.dumps(config))
        self.assertTrue(check.rtx_blocked(rules, "535.99"))

    def test_kit_rules_reject_unknown_schema_and_bad_flags(self):
        rules = self.root / "requirements.json"
        rules.write_text('{"version": 2}')
        with self.assertRaises(ValueError):
            check.rtx_blocked(rules, "535.179")
        rules.write_text(
            '{"version": 1, "rtx": {"linux-x86_64": [{"blocked": "false"}]}}'
        )
        with self.assertRaises(ValueError):
            check.rtx_blocked(rules, "535.179")

    def test_elf_reader_never_executes_a_library(self):
        header = "Class: ELF64\nMachine: Advanced Micro Devices X86-64\n(SONAME) Library soname: [test.so.1]\n"
        out = SimpleNamespace(stdout=header + "(NEEDED) Shared library: [libc.so.6]\n")
        with patch.object(check.subprocess, "run", return_value=out) as run:
            self.assertEqual(
                check.dynamic(self.root / "test.so.1", "test.so.1"), ["libc.so.6"]
            )
            self.assertEqual(run.call_args.args[0][0], "/usr/bin/readelf")
            self.assertEqual(run.call_args.kwargs["env"], {"LC_ALL": "C"})
            with self.assertRaises(ValueError):
                check.dynamic(self.root / "test.so.1", "impostor.so.1")
            out.stdout = header.replace("X86-64", "AArch64")
            with self.assertRaises(ValueError):
                check.dynamic(self.root / "test.so.1", "test.so.1")

    def test_pins_reject_renamed_or_modified_files(self):
        fake = self.root / "libcuda.so.535.179"
        fake.write_bytes(b"substitute")
        (self.root / "libcuda.so.1").symlink_to(fake.name)
        with patch.object(
            check, "dynamic", side_effect=AssertionError("should reject before readelf")
        ):
            output = check.libraries("535.179", [self.root])
        self.assertEqual(output["mismatched"], ["libcuda.so.1"])
        self.assertEqual(output["sha256_matches"], 0)
        self.assertIn("libnvidia-rtcore.so.535.179", output["missing"])
        self.assertNotIn("libnvidia-gpucomp.so.535.179", output["missing"])

    def test_search_order_and_exact_version(self):
        other = self.root / "fallback"
        other.mkdir()
        for directory, version in ((self.root, "535.179.01"), (other, "535.179")):
            target = directory / ("libcuda.so." + version)
            target.write_bytes(b"identical bytes")
            (directory / "libcuda.so.1").symlink_to(target.name)
        pins = {"libcuda.so.1": hashlib.sha256(b"identical bytes").hexdigest()}
        with (
            patch.object(check, "R535_179", pins),
            patch.object(check, "dynamic", return_value=[]),
        ):
            bad = check.libraries("535.179", [self.root, other])
            good = check.libraries("535.179", [other, self.root])
        self.assertEqual(bad["mismatched"], ["libcuda.so.1"])
        self.assertFalse(good["mismatched"])
        self.assertEqual(good["sha256_matches"], 1)

    def test_walk_dependencies_once_and_reject_paths(self):
        for name in ("libXt.so.6", "libICE.so.6"):
            (self.root / name).touch()
        with patch.object(
            check,
            "dynamic",
            side_effect=[
                ["libICE.so.6"],
                ["libXt.so.6", "libMissing.so.1", "../denied"],
            ],
        ) as read:
            output = check.libraries("555.42.01", [self.root])
        self.assertEqual(read.call_count, 2)
        self.assertIn("libMissing.so.1", output["missing"])
        self.assertIn("libGLU.so.1", output["missing"])
        self.assertIn("libGL.so.1", output["missing"])
        self.assertEqual(output["invalid"], ["unexpected DT_NEEDED entry"])
        self.assertNotIn("denied", json.dumps(output))

    def test_device_files_must_be_character_devices(self):
        candidate = self.root / "nvidia1"
        candidate.touch()
        self.assertFalse(check.device(candidate, 195, 1))
        candidate.unlink()
        candidate.symlink_to("/dev/null")
        self.assertFalse(check.device(candidate))

    def test_device_namespace_independent_of_cuda_filter(self):
        with (
            patch.object(check, "device", return_value=True),
            patch.object(check, "gpu_fds", return_value=0) as handles,
            patch.object(Path, "read_text", return_value="503 nvidia-uvm\n"),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}),
        ):
            self.assertFalse(check.isolation(self.root, None)["single_node"])
            (self.root / "nvidia1").touch()
            self.assertTrue(check.isolation(self.root, 1)["single_node"])
            handles.return_value = 1
            self.assertFalse(check.isolation(self.root, 1)["single_node"])
            handles.return_value = 0
            self.assertFalse(check.isolation(self.root, 2)["single_node"])
            (self.root / "nvidia2").touch()
            self.assertFalse(check.isolation(self.root, 1)["single_node"])
            (self.root / "nvidia2").unlink()
            (self.root / "dri").mkdir()
            (self.root / "dri" / "renderD128").touch()
            self.assertFalse(check.isolation(self.root, 1)["single_node"])

    def test_device_bind_mount_with_a_different_name_is_not_ignored(self):
        (self.root / "nvidia1").touch()
        (self.root / "other").touch()
        for major, minor, allowed in (
            (195, 2, False),
            (226, 128, False),
            (195, 255, True),
            (1, 3, True),
        ):
            info = SimpleNamespace(
                st_mode=stat.S_IFCHR, st_rdev=os.makedev(major, minor)
            )
            with (
                self.subTest(major=major, minor=minor),
                patch.object(check, "device", return_value=True),
                patch.object(check, "gpu_fds", return_value=0),
                patch.object(Path, "read_text", return_value="503 nvidia-uvm\n"),
                patch.object(Path, "lstat", return_value=info),
            ):
                report = check.isolation(self.root, 1)
                self.assertEqual(report["single_node"], allowed)
                self.assertEqual(report["extra_device_aliases"], 0 if allowed else 1)

    def test_unreadable_dri_directory_is_not_an_empty_directory(self):
        with (
            patch.object(
                Path, "iterdir", side_effect=[iter([]), PermissionError("denied")]
            ),
            self.assertRaises(PermissionError),
        ):
            check.isolation(self.root, 1)

    def test_inherited_gpu_handles_checked_without_reading_descriptors(self):
        def char(major):
            return SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=os.makedev(major, 0))

        infos = [
            char(1),
            char(195),
            char(226),
            char(503),
            OSError(errno.EBADF, "closed"),
        ]
        with (
            patch.object(
                check.os, "listdir", return_value=["0", "3", "4", "5", "6"]
            ) as ls,
            patch.object(check.os, "fstat", side_effect=infos),
            patch.object(
                check.os,
                "read",
                side_effect=AssertionError("unexpected descriptor read"),
            ),
        ):
            self.assertEqual(check.gpu_fds({195, 226, 503}), 3)
            ls.assert_called_once_with("/proc/self/fd")
        with (
            patch.object(check.os, "listdir", return_value=["3"]),
            patch.object(
                check.os, "fstat", side_effect=PermissionError(errno.EACCES, "denied")
            ),
            self.assertRaises(PermissionError),
        ):
            check.gpu_fds({195})

    def test_cli_fails_closed_on_unknown_platform_and_unverifiable_inputs(self):
        with (
            patch.object(check, "kernel_version", return_value="555.42.01"),
            patch.object(
                check,
                "libraries",
                return_value={
                    "missing": [],
                    "invalid": [],
                    "mismatched": [],
                    "sha256_expected": 0,
                },
            ),
            patch.object(check, "isolation", side_effect=PermissionError("denied")),
            patch.object(check.os, "confstr", side_effect=ValueError("not glibc")),
            redirect_stdout(io.StringIO()) as buf,
        ):
            absent = str(self.root / "absent")
            rc = check.main(
                [
                    "--icd",
                    absent,
                    "--egl-vendor",
                    absent,
                    "--kit-rules",
                    absent,
                    "--require-pins",
                ]
            )
        self.assertEqual(rc, 2)
        report = json.loads(buf.getvalue())
        self.assertFalse(report["static_ok"])
        self.assertIsNone(report["kit_rtx_driver_blocked"])
        self.assertEqual(
            set(report["problems"]),
            {
                "linux_x86_64_glibc_2_35",
                "device_namespace",
                "no_sha256_profile",
                "unreadable_kit_rules",
                "nvidia_glx_icd",
                "nvidia_egl_vendor",
            },
        )

    def test_cli_scopes_results_and_keeps_paths_out(self):
        reports = []
        cli = ["--icd", str(self.root / "canary.json")]
        with (
            patch.object(check, "kernel_version", return_value="535.179"),
            patch.object(
                check,
                "libraries",
                return_value={"missing": [], "invalid": [], "mismatched": []},
            ),
            patch.object(
                check,
                "isolation",
                return_value={"single_node": True, "control": True, "uvm": True},
            ),
            patch.object(
                check, "read_icd", side_effect=[True, ValueError("canary"), True]
            ),
            patch.object(check.os, "confstr", return_value="glibc 2.35"),
            patch.object(
                check.os, "uname", return_value=SimpleNamespace(machine="x86_64")
            ),
            patch.object(check.sys, "version_info", (3, 10)),
            patch.object(
                check.subprocess,
                "run",
                side_effect=AssertionError("unexpected program"),
            ),
        ):
            for args in (cli, cli, cli + ["--require-python"]):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = check.main(args)
                self.assertNotIn("canary", buf.getvalue())
                reports.append((rc, json.loads(buf.getvalue())))
        self.assertEqual([rc for rc, _ in reports], [0, 2, 2])
        self.assertFalse(reports[0][1]["runtime_tested"])
        self.assertFalse(reports[0][1]["gpu_idle_checked"])
        self.assertIn("nvidia_glx_icd", reports[1][1]["problems"])
        self.assertIn("cpython_3_11", reports[2][1]["problems"])


class ExperienceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.repo = root / "RoboDojo"
        self.lab = self.repo / "third_party/IsaacLab"
        self.sim = root / "site-packages/isaacsim"
        self.output = root / "local/isaaclab.python.kit"
        self.config = self.sim / "exts" / experience.IMPORTER / "config/extension.toml"
        self.config.parent.mkdir(parents=True)
        self.config.write_text('[package]\nversion = "2.4.30"\n', encoding="utf-8")
        extension = self.lab / "source/isaaclab/config/extension.toml"
        extension.parent.mkdir(parents=True)
        extension.touch()
        self.template = self.lab / "apps/isaaclab.python.kit"
        self.template.parent.mkdir()
        self.raw = (
            b"[dependencies]\n"
            + experience.PIN
            + b"\n[settings]\n[settings]\n[settings.app.exts]\nfolders = ["
            + experience.RELATIVE_SOURCE
            + b",]\n"
        )
        self.template.write_bytes(self.raw)
        template_hash = patch.object(
            experience, "TEMPLATE_SHA256", hashlib.sha256(self.raw).hexdigest()
        )
        template_hash.start()
        self.addCleanup(template_hash.stop)

    def test_only_pin_and_runtime_folder_change(self):
        source = "/mounted/实验/source"
        result = experience.render(self.raw, "2.4.30", source)
        expected = self.raw.replace(b"2.4.31", b"2.4.30").replace(
            experience.RELATIVE_SOURCE, ('"' + source + '"').encode("utf-8")
        )
        self.assertEqual(result, expected)
        self.assertIn(experience.PIN, experience.render(self.raw, "2.4.31", source))
        self.assertIn(b"exact = true", result)

    def test_exactly_one_edit_site_per_field(self):
        for raw in (
            b"",
            self.raw + experience.PIN,
            self.raw + experience.RELATIVE_SOURCE,
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                experience.render(raw, "2.4.30", "/lab/source")
        with self.assertRaises(ValueError):
            experience.render(self.raw, "2.5.0", "/lab/source")

    def test_invalid_runtime_paths(self):
        for folder in (
            "relative",
            "/a b",
            "/a/../b",
            "/a\nb",
            '/a"b',
            "/a$b",
            "/a\\b",
            "/a:b",
        ):
            with self.subTest(folder=folder), self.assertRaises(ValueError):
                experience.render(self.raw, "2.4.30", folder)

    def test_refuse_modified_upstream_template_before_writing(self):
        self.template.write_bytes(self.raw + b"# change")
        with self.assertRaisesRegex(ValueError, "Unexpected Isaac Lab template"):
            experience.prepare(self.repo, self.sim, self.output)
        self.assertFalse(self.output.parent.exists())

    def test_refuse_non_regular_template(self):
        self.template.unlink()
        os.mkfifo(self.template)
        with self.assertRaisesRegex(ValueError, "experience template"):
            experience.prepare(self.repo, self.sim, self.output)
        self.assertFalse(self.output.parent.exists())

    @unittest.skipUnless(
        importlib.util.find_spec("tomllib") or importlib.util.find_spec("tomli"),
        "Use Python 3.11 or tomli to parse extension metadata",
    )
    def test_importer_version_comes_from_package_section(self):
        for version in ("2.4.30", "2.4.31"):
            self.config.write_text(
                f'[package]\nversion = "{version}"\n[settings]\nversion = "0.0.0"\n',
                encoding="utf-8",
            )
            self.assertEqual(experience.installed_version(self.sim), version)
        self.config.write_text('[package]\nversion = "2.4.29"')
        with self.assertRaises(ValueError):
            experience.installed_version(self.sim)
        self.config.unlink()
        with self.assertRaises(ValueError):
            experience.installed_version(self.sim)

    @patch.object(experience, "installed_version", return_value="2.4.30")
    def test_create_verify_and_refuse_existing_file(self, _):
        with self.assertRaises(ValueError):
            experience.prepare(self.repo, self.sim, self.output, check=True)
        self.assertFalse(self.output.parent.exists())
        report = experience.prepare(self.repo, self.sim, self.output)
        self.assertEqual(report["operation"], "created")
        self.assertTrue(report["urdf_pin_changed"])
        report_json = json.dumps(report, ensure_ascii=False)
        self.assertNotIn(str(self.repo), report_json)
        self.assertNotIn(str(self.repo.resolve(strict=True)), report_json)
        result = self.output.read_bytes()
        expected_source = self.lab.resolve(strict=True) / "source"
        self.assertIn(str(expected_source).encode("utf-8"), result)
        self.assertEqual(
            report["experience_sha256"], hashlib.sha256(result).hexdigest()
        )
        self.assertEqual(
            experience.prepare(self.repo, self.sim, self.output, check=True)[
                "operation"
            ],
            "verified",
        )
        with self.assertRaises(FileExistsError):
            experience.prepare(self.repo, self.sim, self.output)
        self.output.write_bytes(b"existing work")
        with self.assertRaises(ValueError):
            experience.prepare(self.repo, self.sim, self.output, check=True)
        self.assertEqual(self.output.read_bytes(), b"existing work")
        self.assertEqual(self.template.read_bytes(), self.raw)

    @patch.object(experience, "installed_version", return_value="2.4.31")
    def test_protect_sources_packages_and_symlinks(self, _):
        self.output.parent.mkdir()
        alias = self.output.parent / "link"
        alias.symlink_to(self.lab, target_is_directory=True)
        self.output.symlink_to(self.output.parent / "absent")
        for target in (
            self.template,
            self.config.parent / "new.kit",
            self.sim.parent / "new.kit",
            alias / "new.kit",
            self.output,
            self.output.with_suffix(".toml"),
        ):
            with self.subTest(target=target), self.assertRaises(ValueError):
                experience.prepare(self.repo, self.sim, target)
        self.assertEqual(self.template.read_bytes(), self.raw)
        self.assertFalse((self.lab / "new.kit").exists())
        self.assertFalse((self.output.parent / "absent").exists())


if __name__ == "__main__":
    unittest.main()
