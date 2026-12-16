"""CPU-only contract fixtures. No Isaac application, GPU query or physics results."""

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from tools import bench_native_frame as probe

GPU = """<gpu><uuid>GPU-fixture</uuid><processes/>
<fb_memory_usage><used>12 MiB</used></fb_memory_usage>
<utilization><gpu_util>0 %</gpu_util></utilization></gpu>"""


def report(device):
    return f"<nvidia_smi_log>{device}</nvidia_smi_log>"


class DeviceTests(unittest.TestCase):
    def test_exactly_one_idle_card(self):
        for visible in (None, "0", "GPU-fixture"):
            self.assertEqual(probe.check_gpu(report(GPU), visible), "GPU-fixture")
        for visible in ("", "-1", "0,1", "1", "GPU-other"):
            self.assertRaises(RuntimeError, probe.check_gpu, report(GPU), visible)

    def test_reject_busy_multiple_or_unknown(self):
        for item in (
            "",
            GPU * 2,
            GPU.replace("0 %", "1 %"),
            GPU.replace("0 %", "N/A"),
            GPU.replace("12 MiB", "257 MiB"),
            GPU.replace("12 MiB", "N/A"),
            GPU.replace("<processes/>", ""),
            GPU.replace("<processes/>", "<processes>N/A</processes>"),
            GPU.replace("<processes/>", "<processes><process_info/></processes>"),
            GPU.replace(
                "<processes/>", "<processes/><display_active>Enabled</display_active>"
            ),
        ):
            with self.subTest(item=item):
                self.assertRaises(RuntimeError, probe.check_gpu, report(item), None)

    def test_second_sample_must_still_be_idle_and_same_card(self):
        for device in (GPU.replace("0 %", "17 %"), GPU.replace("fixture", "other")):
            with (
                patch.dict(probe.os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
                patch.object(
                    probe.subprocess,
                    "check_output",
                    side_effect=[report(GPU), report(device)],
                ) as query,
                patch.object(probe.time, "sleep"),
            ):
                self.assertRaises(RuntimeError, probe.require_idle_gpu)
                self.assertEqual(query.call_count, 2)


class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="native-frame-fixture-")
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.layout = self.out / "layout.fixture"
        self.layout.touch()
        self.rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        self.rgb[::2, :, 1] = 125
        self.hold = {
            f"{arm}_{part}_joint_state": np.full(size, 0.25)
            for arm in ("left", "right")
            for part, size in (("arm", 6), ("ee", 1))
        }
        self.observation = {
            "state": {
                f"{arm}_ee_pose": np.array([0, 0, 1, 1, 0, 0, 0])
                for arm in ("left", "right")
            },
            "action": self.hold,
            "vision": {"cam_head": {"color": self.rgb}},
        }
        manager = SimpleNamespace(
            get_instance_name=lambda i, label: "item0",
            get_instance_metadata=lambda i, inst_name: {"model_name": "car"},
            get_instance_pose=lambda i, inst_name: ([0, 0, 1], [1, 0, 0, 0]),
            get_layout_records=lambda i, kind: [
                {"inst_name": f"item{k}"} for k in range(11)
            ],
        )
        self.env = SimpleNamespace(
            num_envs=1,
            seed_manager=SimpleNamespace(seed_info={3: {"scene_layout": self.layout}}),
            scene_manager=SimpleNamespace(layout_manager=manager),
            current_env_seed_map={0: 3},
            take_action_cnt=[0],
            end_flag=[False],
            unstable_envs=set(),
            dt=0.004,
            sim=SimpleNamespace(unwrapped=SimpleNamespace(common_step_counter=500)),
            reset=Mock(),
            run_reward=Mock(),
            is_episode_end=lambda: False,
            get_obs=Mock(return_value=self.observation),
            take_action=Mock(side_effect=self.advance_counters),
        )
        self.clock = Mock(side_effect=[41.0, 42.0, 42.0, 43.0])

    def advance_counters(self, action):
        self.env.take_action_cnt[0] += 1
        self.env.sim.unwrapped.common_step_counter += 10

    def exercise(self):
        probe.smoke(self.env, self.clock, self.out, self.layout)

    def test_hold_can_have_identical_pixels_with_fresh_dispatch(self):
        self.exercise()
        self.env.reset.assert_called_once_with(seed=[3])
        self.env.run_reward.assert_called_once_with()
        self.env.take_action.assert_called_once_with(
            {k: v.tolist() for k, v in self.hold.items()}
        )
        self.assertEqual(self.env.get_obs.call_count, 2)
        for index, name in enumerate(("reset", "step")):
            data = json.loads((self.out / f"{name}.json").read_text())
            self.assertEqual(
                (data["step"], data["sim_steps"]), (index, 500 + index * 10)
            )
            self.assertEqual(len(data["objects"]), 11)
            self.assertEqual(len(data["arms"]), 2)
            png = self.out / data["image"]
            self.assertEqual(sha256(png.read_bytes()).hexdigest(), data["sha256"])
            with Image.open(png) as frame:
                np.testing.assert_array_equal(np.asarray(frame), self.rgb)

    def test_wrong_layout_never_resets(self):
        other = self.out / "unexpected.fixture"
        other.touch()
        self.env.seed_manager.seed_info[3]["scene_layout"] = other
        self.assertRaises(ValueError, self.exercise)
        self.env.reset.assert_not_called()

    def test_hash_and_sparse_layout_rejected_before_launch(self):
        layout = self.out / probe.LAYOUT
        layout.parent.mkdir(parents=True)
        layout.write_bytes(b"fixture")
        self.assertRaisesRegex(ValueError, "checksum", probe.check_checkout, self.out)
        with patch.object(probe, "LAYOUT_SHA256", sha256(b"fixture").hexdigest()):
            self.assertRaisesRegex(
                FileNotFoundError, "layouts 0 through 3", probe.check_checkout, self.out
            )

    def test_unexpected_target_rejected(self):
        manager = self.env.scene_manager.layout_manager
        manager.get_instance_metadata = lambda i, inst_name: {"model_name": "shampoo"}
        self.assertRaisesRegex(ValueError, "native car target", self.exercise)
        self.env.take_action.assert_not_called()

    def test_failed_second_capture_keeps_first_frame(self):
        self.clock.side_effect = [41.0, 42.0, 42.0, 42.0]
        self.assertRaisesRegex(RuntimeError, "dispatcher", self.exercise)
        self.assertTrue((self.out / "reset.json").is_file())
        self.assertTrue((self.out / "cam_head-0.png").is_file())
        self.assertFalse((self.out / "step.json").exists())
        self.env.take_action.assert_called_once()

    def test_no_action_after_stale_blank_or_malformed_reset(self):
        for stamp in (None, 41.0, float("nan")):
            self.clock.side_effect = [41.0, stamp]
            self.assertRaises(RuntimeError, self.exercise)
        for pixels in (
            self.rgb.astype(float),
            self.rgb[:, :, :2],
            np.full_like(self.rgb, [0, 255, 0]),
        ):
            self.clock.side_effect = [41.0, 42.0]
            self.observation["vision"]["cam_head"]["color"] = pixels
            self.assertRaises(ValueError, self.exercise)
        self.env.take_action.assert_not_called()

    def test_invalid_pose_or_unstable_scene(self):
        self.observation["state"]["left_ee_pose"] = [float("nan"), 0, 0, 1, 0, 0, 0]
        self.assertRaises(ValueError, self.exercise)
        self.env.unstable_envs.add(0)
        self.assertRaises(RuntimeError, self.exercise)
        self.env.take_action.assert_not_called()

    def test_one_action_without_physics_or_progress_fails(self):
        def count_only(action):
            self.env.take_action_cnt[0] += 1

        self.env.take_action.side_effect = lambda action: None
        self.assertRaisesRegex(RuntimeError, "control step 1", self.exercise)
        self.clock.side_effect = [41.0, 42.0, 42.0, 43.0]
        self.env.take_action.side_effect = count_only
        self.assertRaisesRegex(RuntimeError, "simulation steps", self.exercise)


class CommandTests(unittest.TestCase):
    def test_launcher_overrides_independently_and_together(self):
        def add_args(parser):
            parser.add_argument("--headless", action="store_true")
            parser.add_argument("--enable_cameras", action="store_true")
            parser.add_argument("--device")
            parser.set_defaults(experience="default", kit_args="initial")

        def sync(args):
            args.kit_args += " --zero-delay-fixture"

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "utils/load_file.py"
            source.parent.mkdir()
            source.touch()
            loader = SimpleNamespace(__file__=str(source))
            launcher = Mock()
            launcher.add_app_launcher_args = add_args
            modules = {
                "utils": SimpleNamespace(load_file=loader),
                "utils.load_file": loader,
                "env.global_configs": SimpleNamespace(ROOT_DIR=str(root)),
                "env.camera_manager.capture.render_sync": SimpleNamespace(
                    add_zero_delay_kit_args=sync
                ),
                "isaaclab.app": SimpleNamespace(AppLauncher=launcher),
            }
            for experience in (None, root / "copy.kit"):
                for portable in (None, root / "data"):
                    with (
                        patch.dict(sys.modules, modules),
                        patch.object(sys, "path", sys.path.copy()),
                        patch.object(sys, "argv", ["probe", "--run"]),
                    ):
                        probe.launch(root, experience, portable)
                    args = launcher.call_args.args[0]
                    self.assertEqual(args.experience, str(experience or "default"))
                    self.assertTrue(args.headless and args.enable_cameras)
                    self.assertTrue(
                        args.kit_args.startswith("initial --zero-delay-fixture")
                    )
                    tokens = args.kit_args.split()
                    self.assertEqual(
                        tokens.count("--ext-folder"), int(experience is not None)
                    )
                    if experience is not None:
                        extension_dir = root / "third_party/IsaacLab/source"
                        self.assertEqual(
                            tokens[tokens.index("--ext-folder") + 1], str(extension_dir)
                        )
                    self.assertEqual(
                        tokens.count("--portable-root"), int(portable is not None)
                    )
                    if portable is not None:
                        self.assertEqual(
                            tokens[tokens.index("--portable-root") + 1], str(portable)
                        )

    def test_cli_resolves_paths_before_worker_changes_directory(self):
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.object(probe.multiprocessing, "get_context") as context,
        ):
            child = context.return_value.Process.return_value
            child.exitcode = 1
            child.is_alive.return_value = False
            probe.main(
                [
                    "--run",
                    "--repo-root",
                    tmp,
                    "--output-root",
                    tmp,
                    "--experience",
                    "copies/custom.kit",
                    "--portable-root",
                    "cache",
                ]
            )
            paths = context.return_value.Process.call_args.kwargs["args"][2:]
            self.assertEqual(
                paths, (Path("copies/custom.kit").resolve(), Path("cache").resolve())
            )

    def test_cli_requires_opt_in_and_preserves_failed_attempts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmd = [
                sys.executable,
                "-B",
                probe.__file__,
                "--repo-root",
                str(root),
                "--output-root",
                str(root),
            ]
            result = subprocess.run(
                cmd, check=False, capture_output=True, text=True, timeout=15
            )
            self.assertEqual(result.returncode, 2)
            self.assertFalse(list(root.iterdir()))
            # Missing input fixture stops the real child before device discovery.
            for _ in range(2):
                result = subprocess.run(
                    cmd + ["--run"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
            runs = list(root.iterdir())
            self.assertEqual(len(runs), 2)
            for path in runs:
                summary = json.loads((path / "summary.json").read_text())
                self.assertFalse(summary["passed"])
                self.assertEqual(summary["stage"], "assets")
                self.assertIn("FileNotFoundError", (path / "console.log").read_text())

    def test_early_zero_exit_or_timeout_is_a_failure(self):
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.object(probe.multiprocessing, "get_context") as context,
        ):
            child = context.return_value.Process.return_value
            child.exitcode = 0
            for alive in (False, True):
                child.is_alive.return_value = alive
                self.assertEqual(
                    probe.main(["--run", "--repo-root", tmp, "--output-root", tmp]), 1
                )
            child.kill.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
