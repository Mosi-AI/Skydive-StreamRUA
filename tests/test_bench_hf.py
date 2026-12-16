"""Offline tests. Set STREAMRUA_HF_TEST_MODEL for a real, local CPU smoke test."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from streamrua.bench import hf, weights

ROOT = Path(__file__).resolve().parents[1]
CAMERA = ROOT / "docs/data/camera/mixed/15.webp"
PROMPT = (
    "What do you see? Answer in exactly three short lines. On line 1 name the robot part, "
    "on line 2 name one object, on line 3 give its color. No other text."
)


class _Tensor(list):
    def tolist(self):
        return list(self)

    def reshape(self, _):
        return self


class _Batch(dict):
    def to(self, device):
        assert device == "cpu"
        return self


class _Processor:
    eos_token_id = 99
    pad_token_id = 0

    def __init__(self):
        self.tokenizer = self
        self.messages = []
        self.pictures = []

    def apply_chat_template(self, messages, **options):
        self.messages.append(messages)
        assert options["tokenize"] is False and options["add_generation_prompt"]
        return "CHAT"

    def __call__(self, *, text, images, return_tensors):
        assert text == ["CHAT"] and return_tensors == "pt"
        (rgb,) = images
        self.pictures.append(
            (
                rgb.mode,
                rgb.size,
                rgb.tobytes(),
                dict(rgb.info),
                getattr(rgb, "filename", ""),
            )
        )
        return _Batch(
            input_ids=[_Tensor([41, 42])],
            pixel_values=SimpleNamespace(shape=(1, 3, 2, 3)),
        )

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and not clean_up_tokenization_spaces
        return b"".join(self.pieces[i] for i in ids).decode(errors="replace")


class _Block:
    def __init__(self):
        self.hooks = []
        self.calls = 0
        self.work = None

    def register_forward_pre_hook(self, hook):
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.hooks.remove(hook))

    def __call__(self):
        for hook in self.hooks:
            hook(self, ())
        self.calls += 1
        if self.work:
            self.work()


class _Generator:
    generation_config = SimpleNamespace(eos_token_id=[0, 0])
    dtype = "torch.bfloat16"

    def __init__(self):
        self.tokens = []
        self.fail = False

    def eval(self):
        return self

    def generate(self, *, streamer, stopping_criteria, input_ids, **kwargs):
        self.options = kwargs
        streamer.put(input_ids[0])
        for i in range(len(streamer.tokenizer.pieces)):
            self.tokens.append(i)
            streamer.put(_Tensor([i]))
            if stopping_criteria[0](None, None):
                break
            if self.fail:
                raise RuntimeError("decoder fault")
        streamer.end()


class StreamTests(unittest.TestCase):
    """A synchronous fake generator exposes read-ahead and prompt leaks."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        (self.path / "model.safetensors").touch()
        (self.path / "config.json").write_text('{"model_type":"qwen3_5"}')
        self.image = self.path / "secret-target.png"
        info = PngImagePlugin.PngInfo()
        info.add_text("answer", "secret-target")
        Image.new("RGBA", (3, 2), (10, 20, 30, 41)).save(self.image, pnginfo=info)
        self.processor = _Processor()
        self.model = _Generator()
        self.loads = []

        def loader(obj):
            def load(path, **options):
                self.loads.append((path, options))
                return obj

            return SimpleNamespace(from_pretrained=load)

        modules = patch.dict(
            sys.modules,
            {
                "torch": SimpleNamespace(
                    __version__="stub",
                    nn=SimpleNamespace(ModuleList=list),
                    float32="fp32",
                    float16="fp16",
                    bfloat16="bf16",
                    inference_mode=contextlib.nullcontext,
                    get_num_threads=lambda: 2,
                ),
                "transformers": SimpleNamespace(
                    __version__="stub",
                    AutoProcessor=loader(self.processor),
                    AutoModelForImageTextToText=loader(self.model),
                ),
            },
        )
        modules.start()
        self.addCleanup(modules.stop)
        self.engine = hf.HF(str(self.path), max_new_tokens=38)
        self.addCleanup(self.engine.close)
        self.cancel = threading.Event()

    def request(self, *pieces):
        self.processor.pieces = pieces
        return self.engine.stream("read this", self.image, self.cancel)

    def test_offline_loading_rgb_only_and_no_prompt_echo(self):
        self.assertEqual(
            list(self.request(b" GO", b"  \n", b"END")), [" GO", "  \n", "END"]
        )
        self.assertEqual(len(self.loads), 2)
        for location, options in self.loads:
            self.assertEqual(location, self.path.resolve())
            self.assertIs(options["trust_remote_code"], False)
            self.assertIs(options["local_files_only"], True)
        self.assertIs(self.loads[1][1]["use_safetensors"], True)
        self.assertEqual(
            self.processor.messages,
            [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "read this"},
                        ],
                    }
                ]
            ],
        )
        self.assertEqual(
            self.processor.pictures, [("RGB", (3, 2), bytes([10, 20, 30]) * 6, {}, "")]
        )
        self.assertEqual(self.model.options["eos_token_id"], [0, 99])
        self.assertEqual(self.model.options["max_new_tokens"], 38)
        self.assertFalse(self.model.options["do_sample"])
        self.assertEqual(self.model.options["num_beams"], 1)
        self.assertTrue(self.model.options["use_cache"])
        for key in ("temperature", "top_k", "top_p"):
            self.assertIsNone(self.model.options[key])
        self.assertEqual(self.engine.turn["finish_reason"], "stop")
        self.assertEqual(self.engine.turn["ids"], [0, 1, 2])
        self.assertEqual(len(self.engine.turn["token_ns"]), 3)
        self.assertEqual(self.engine.turn["tokens_in"], 2)
        self.assertNotIn(
            "secret-target", json.dumps([self.engine.metadata, self.engine.turn])
        )

    def test_finish_reason_for_eos_and_limit(self):
        self.assertEqual(list(self.request(b"first")), ["first"])
        self.assertEqual(self.engine.turn["finish_reason"], "eos")
        self.engine.limit = 2
        self.assertEqual(list(self.request(b"a", b"b")), ["a", "b"])
        self.assertEqual(self.engine.turn["finish_reason"], "length")

    def test_each_newline_before_next_token_including_blank_lines(self):
        it = self.request(b"left\n\nright", b"\r\n", b"last")
        self.addCleanup(it.close)
        self.assertEqual(next(it), "left\n")
        self.assertEqual(self.model.tokens, [0])
        self.assertEqual(next(it), "\n")
        self.assertEqual(next(it), "right")
        self.assertEqual(self.model.tokens, [0])
        self.assertEqual(list(it), ["\r\n", "last"])
        self.assertEqual(self.engine.turn["status"], "completed")

    def test_incremental_utf8_and_truncated_tail(self):
        it = self.request(b"X\xe7", b"\x89", b"\x9b\n", b"\xf0")
        self.assertEqual(list(it), ["X", "牛\n", "\ufffd"])

    def test_cancel_stops_at_first_boundary_and_drops_rest_of_token(self):
        it = self.request(b"MOVE\nold", b"never")
        self.addCleanup(it.close)
        self.assertEqual(next(it), "MOVE\n")
        self.cancel.set()
        self.assertEqual(list(it), [])
        self.assertEqual(self.model.tokens, [0])
        self.assertEqual(self.engine.turn["status"], "cancelled")
        prior = self.engine.turn
        self.cancel.clear()
        self.assertEqual(list(self.request(b"NEW")), ["NEW"])
        self.assertEqual(prior["status"], "cancelled")

    def install_blocks(self):
        blocks = [_Block() for _ in range(4)]
        self.model.model = SimpleNamespace(
            visual=SimpleNamespace(blocks=blocks[:2]),
            language_model=SimpleNamespace(layers=blocks[2:]),
        )
        generate = self.model.generate

        def run(**options):
            for block in blocks:
                block()
            generate(**options)

        self.model.generate = run
        return blocks

    def test_cancel_vision_then_decoder_and_reuse(self):
        blocks = self.install_blocks()
        seen = []
        blocks[0].register_forward_pre_hook(lambda *_: seen.append("existing"))
        original = [block.hooks.copy() for block in blocks]
        for index in (0, 2):
            blocks[index].work = self.cancel.set
            self.assertEqual(list(self.request(b"stale")), [])
            self.assertEqual(self.engine.turn["ids"], [])
            self.assertEqual(self.engine.turn["status"], "cancelled")
            self.assertEqual(blocks[index + 1].calls, 0)
            self.assertEqual([b.hooks for b in blocks], original)
            blocks[index].work = None
            self.cancel.clear()
        self.assertEqual(list(self.request(b"new\n", b"END")), ["new\n", "END"])
        self.assertEqual([b.hooks for b in blocks], original)
        self.assertEqual(seen, ["existing"] * 3)

    def test_close_during_prefill(self):
        blocks = self.install_blocks()
        entered = threading.Event()

        def wait_for_close():
            entered.set()
            self.assertTrue(self.engine._closed.wait(3))

        blocks[0].work = wait_for_close
        with ThreadPoolExecutor(1) as pool:
            output = pool.submit(list, self.request(b"never"))
            self.assertTrue(entered.wait(3))
            self.engine.close()
            self.assertEqual(output.result(timeout=3), [])
        self.assertEqual(blocks[1].calls, 0)
        self.assertEqual(self.engine.turn["status"], "cancelled")
        self.assertFalse(any(b.hooks for b in blocks))

    def test_prefill_failure_wins_over_cancellation(self):
        blocks = self.install_blocks()
        fault = RuntimeError("real forward failed")

        def fail():
            self.cancel.set()
            raise fault

        blocks[0].work = fail
        with self.assertRaises(RuntimeError) as caught:
            list(self.request(b"never"))
        self.assertIs(caught.exception, fault)
        self.assertEqual(self.engine.turn["status"], "error")
        self.assertFalse(any(b.hooks for b in blocks))
        self.cancel.clear()
        blocks[0].work = None
        self.assertEqual(list(self.request(b"fresh")), ["fresh"])

    def test_partial_hook_install_failure_cleans_up(self):
        blocks = self.install_blocks()
        with (
            patch.object(
                blocks[2],
                "register_forward_pre_hook",
                side_effect=ValueError("hook failed"),
            ),
            self.assertRaisesRegex(ValueError, "hook failed"),
        ):
            list(self.request(b"never"))
        self.assertFalse(any(b.hooks for b in blocks))
        self.assertEqual(list(self.request(b"fresh")), ["fresh"])

    def test_bounded_hooks_skip_auxiliary_and_shared_layers(self):
        first = _Block()
        extra = _Block()
        stack = [first, first] + [_Block() for _ in range(300)]
        self.model.model = SimpleNamespace(
            visual=SimpleNamespace(blocks=stack, deepstack_merger_list=[extra])
        )
        with hf._interruptible_forward(self.model, self.cancel.is_set):
            self.assertEqual(len(first.hooks), 1)
            self.assertFalse(extra.hooks)
            self.assertEqual(sum(len(b.hooks) for b in stack[1:]), 256)
        self.assertFalse(any(b.hooks for b in stack))

    def test_cancel_before_io(self):
        self.cancel.set()
        self.image.unlink()
        self.assertEqual(list(self.request(b"never")), [])
        self.assertFalse(self.processor.messages)
        self.assertFalse(self.model.tokens)

    def test_close_generator_and_reuse(self):
        it = self.request(b"early", b"late")
        self.assertEqual(next(it), "early")
        with self.assertRaisesRegex(RuntimeError, "active"):
            next(self.engine.stream("second", self.image, self.cancel))
        it.close()
        self.assertFalse(self.cancel.is_set())
        self.assertEqual(self.model.tokens, [0])
        self.assertEqual(list(self.request(b"again")), ["again"])

    def test_close_owner_while_iterator_suspended(self):
        it = self.request(b"one", b"two")
        self.assertEqual(next(it), "one")
        self.engine.close()
        self.engine.close()
        self.assertEqual(list(it), [])
        self.assertIsNone(self.engine._model)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            list(self.request(b"no"))

    def test_error_crosses_thread_then_model_is_reusable(self):
        self.model.fail = True
        it = self.request(b"first", b"second")
        self.assertEqual(next(it), "first")
        with self.assertRaisesRegex(RuntimeError, "decoder fault"):
            next(it)
        self.assertEqual(self.engine.turn["status"], "error")
        self.model.fail = False
        self.assertEqual(list(self.request(b"OK")), ["OK"])
        self.image.unlink()
        with self.assertRaises(FileNotFoundError):
            list(self.request(b"unused"))

    def test_refuse_unsafe_loading_and_options(self):
        for options in (
            {"trust_remote_code": True},
            {"custom_generate": "unsafe"},
            {"device_map": "auto"},
            {"max_tokens": 4, "max_new_tokens": 4},
        ):
            with self.assertRaises(TypeError):
                hf.HF(str(self.path), **options)
        for options in ({"max_new_tokens": 0}, {"threads": -1}, {"verify": True}):
            with self.assertRaises(ValueError):
                hf.HF(str(self.path), **options)
        (self.path / "model.safetensors").unlink()
        (self.path / "pytorch_model.bin").touch()
        with self.assertRaisesRegex(ValueError, "safetensors"):
            hf.HF(str(self.path))
        for name in ["pytorch_model.bin", "../x.safetensors", "/x.safetensors"]:
            (self.path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"x": name}})
            )
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                hf.HF(str(self.path))
        self.assertEqual(len(self.loads), 2)


class WeightTests(unittest.TestCase):
    def test_official_inventory_and_explicit_aliases(self):
        official = {
            "4b": "Fast-RUA-4B-SFT",
            "9b": "Fast-RUA-9B-SFT",
            "27b-sft": "Fast-RUA-27B-SFT",
            "27b-rl": "Fast-RUA-27B-RL",
            "27b-real": "Fast-RUA-27B-Real",
            "35b": "Fast-RUA-Qwen4-35B-A3B-SFT",
        }
        self.assertEqual(
            {key for key in weights.MODELS if key.startswith("fast-rua-")},
            {name.lower() for name in official.values()},
        )
        for short, name in official.items():
            self.assertEqual(weights.canonical(short.upper()), name.lower())
            self.assertEqual(weights.canonical(name), name.lower())
        for key in weights.MODELS:
            spec = weights.manifest(key)
            self.assertEqual(weights.canonical(spec["huggingface"]), key)
            self.assertEqual(weights.canonical(spec["modelscope"]), key)
            self.assertRegex(spec["hf_revision"], "^[0-9a-f]{40}$")
            self.assertRegex(spec["revision"], "^[0-9a-f]{40}$")
            files = spec["files"]
            self.assertTrue({"config.json", "tokenizer_config.json"} <= files.keys())
            self.assertTrue(any(f.endswith(".safetensors") for f in files))
            for name, info in files.items():
                self.assertEqual(Path(name).name, name)
                self.assertNotIn(
                    Path(name).suffix, {".py", ".bin", ".pth", ".pt", ".pkl"}
                )
                self.assertRegex(info["sha256"], "^[0-9a-f]{64}$")
        for bad in ("27b", "random/remote-vlm", "", "35b-wrong"):
            with self.assertRaises(ValueError):
                weights.canonical(bad)

    def test_shared_checkpoint_hashes_are_unchanged(self):
        for key, old in [
            ("4b", "requirements/weights.json"),
            ("9b", "experiments/models/9b.json"),
            ("35b", "experiments/models/35b.json"),
        ]:
            previous = json.loads((ROOT / old).read_text())
            previous = previous.get("files", previous)
            for name, entry in weights.manifest(key)["files"].items():
                self.assertEqual(previous[name], entry)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        home = Path(directory.name)
        locations = patch.multiple(
            weights, _HOME=home, ROOT=home / "bench-hf", _CHUNK=4
        )
        locations.start()
        self.addCleanup(locations.stop)
        self.data = b"abcdefghij"
        self.entry = {
            "size": len(self.data),
            "sha256": hashlib.sha256(self.data).hexdigest(),
        }
        self.spec = {
            **weights.manifest("4b"),
            "files": {"model.safetensors": self.entry},
        }
        self.dest = weights.ROOT / "Fast-RUA-4B-SFT" / "model.safetensors"
        self.dest.parent.mkdir(parents=True)
        self.calls = []

    def serve(self, request, timeout):
        self.assertGreater(timeout, 0)
        self.assertIn(
            "/resolve/" + self.spec["revision"] + "/model.safetensors", request.full_url
        )
        value = request.get_header("Range")
        self.calls.append(value)
        start, end = map(int, value.removeprefix("bytes=").split("-"))
        reply = io.BytesIO(self.data[start : end + 1])
        reply.status = 206
        reply.headers = {"Content-Range": f"bytes {start}-{end}/{len(self.data)}"}
        return reply

    def test_download_resumes_pinned_prefix_and_rechecks_existing(self):
        partial = self.dest.with_name(
            f".{self.dest.name}.{self.entry['sha256'][:16]}.partial"
        )
        partial.write_bytes(self.data[:3])
        with (
            patch.dict(weights._SPECS, {weights.canonical("4b"): self.spec}),
            patch.object(weights.urllib.request, "urlopen", self.serve),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(weights.main(["download", "--workers", "1", "4b"]), 0)
            self.assertEqual(weights.main(["check", "4b"]), 0)
            self.assertEqual(weights.download("4b"), self.dest.parent)
            self.assertEqual(weights.resolve("4B"), self.dest.parent)
            self.assertEqual(self.calls, ["bytes=3-6", "bytes=7-9"])
            self.assertEqual(self.dest.read_bytes(), self.data)
            self.assertFalse(partial.exists())
            self.dest.write_bytes(b"!" * len(self.data))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                weights.download("4b")
            self.assertEqual(self.dest.read_bytes(), b"!" * len(self.data))

    def test_bad_digest_is_never_published(self):
        self.data = self.data.upper()
        with (
            patch.object(weights.urllib.request, "urlopen", self.serve),
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            weights._fetch(self.dest, self.spec, self.entry, 2)
        self.assertFalse(self.dest.exists())
        self.assertEqual(len(list(self.dest.parent.glob("*.failed-*"))), 1)

    def test_reject_wrong_ranges_and_short_reads(self):
        for status, header, content in [
            (200, "bytes 0-3/10", b"abcd"),
            (206, "bytes 1-4/10", b"abcd"),
            (206, "bytes 0-3/10", b"abc"),
        ]:

            def reply(*args, status=status, header=header, content=content, **kwargs):
                item = io.BytesIO(content)
                item.status = status
                item.headers = {"Content-Range": header}
                return item

            with (
                patch.object(weights.urllib.request, "urlopen", reply),
                patch.object(weights.time, "sleep"),
                self.assertRaisesRegex(RuntimeError, "resume"),
            ):
                weights._part(self.spec, self.dest.name, 10, 0)

    def test_old_options_stay_read_only(self):
        old = weights._HOME / "options" / self.dest.parent.name
        old.mkdir(parents=True)
        (old / self.dest.name).write_bytes(self.data)
        with patch.dict(weights._SPECS, {weights.canonical("4b"): self.spec}):
            self.assertEqual(weights.download("4b"), old)
            self.assertEqual(list(old.iterdir()), [old / self.dest.name])
            self.assertFalse(self.dest.exists())

    def test_cli_inventory_is_offline_and_check_fails_closed(self):
        with patch.object(
            weights.urllib.request, "urlopen", side_effect=AssertionError
        ):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(weights.main(["available", "--json"]), 0)
            rows = json.loads(output.getvalue())
            self.assertEqual(tuple(row["model"] for row in rows), weights.MODELS)
            self.assertFalse(any(row["available"] for row in rows))
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertNotEqual(weights.main(["check", "27b-rl"]), 0)
            with self.assertRaises(FileNotFoundError):
                weights.resolve("27b-rl")
            with self.assertRaises(ValueError):
                weights.resolve("unregistered/remote-vlm")


class SetupTests(unittest.TestCase):
    def test_qwen4_interpreter_priority(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            root = home / "private"
            env = {
                "HOME": temp,
                "STREAMRUA_HOME": str(root),
                "STREAMRUA_BENCH_Q4_PY": "",
            }
            with patch.dict(os.environ, env):
                self.assertEqual(
                    hf._qwen4_python(), home / "local/streamrua/options/q4/bin/python"
                )
                local = root / "q4/bin/python"
                local.parent.mkdir(parents=True)
                local.symlink_to(sys.executable)
                self.assertEqual(hf._qwen4_python(), local)
                os.environ["STREAMRUA_BENCH_Q4_PY"] = str(home / "override")
                self.assertEqual(hf._qwen4_python(), home / "override")

    def test_setup_check_never_installs_or_ignores_missing_override(self):
        with tempfile.TemporaryDirectory() as temp:
            env = dict(
                os.environ,
                HOME=temp,
                STREAMRUA_HOME=temp,
                STREAMRUA_BENCH_HF_PY=str(Path(temp) / "missing"),
            )
            command = ["bash", "tools/setup_bench_hf.sh"]
            for flags, status in (
                (["--help"], 0),
                (["--bad"], 2),
                (["--check"], 1),
                ([], 1),
            ):
                result = subprocess.run(
                    command + flags,
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, status, result.stderr)
                if status == 1:
                    self.assertIn("STREAMRUA_BENCH_HF_PY", result.stderr)
            self.assertEqual(list(Path(temp).iterdir()), [])


class LocalModelTests(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("STREAMRUA_HF_TEST_PREFILL"),
        "requires a local dense CPU checkpoint",
    )
    def test_cancel_inside_vision_and_decoder(self):
        """Trigger the event inside a real block, after its own pre-hook ran."""
        from time import monotonic

        import torch

        model = os.environ["STREAMRUA_HF_TEST_PREFILL"]
        with contextlib.closing(hf.HF(model, threads=8, max_new_tokens=24)) as engine:

            def hooks():
                return {
                    name: tuple(module._forward_pre_hooks)
                    for name, module in engine._model.named_modules()
                    if module._forward_pre_hooks
                }

            def complete():
                text = "".join(engine.stream(PROMPT, CAMERA, threading.Event()))
                self.assertTrue(text)
                self.assertEqual(engine.turn["status"], "completed")
                self.assertEqual(hooks(), initial)
                return text, engine.turn["ids"]

            initial = hooks()
            expected = complete()
            print(
                json.dumps({"model": model, "image": str(CAMERA), "before": expected})
            )
            stacks = {
                name: stack
                for name, stack in engine._model.named_modules()
                if name in {"model." + path for path in hf._BLOCK_STACKS}
            }
            self.assertEqual(len(stacks), 2)

            def check_stack(name, stack):
                cancel = threading.Event()
                times = []
                reached = []

                def interrupt(_module, _inputs):
                    times.append(monotonic())
                    cancel.set()

                def after_next(*args):
                    reached.append(True)

                projection = next(
                    m for m in stack[1].modules() if isinstance(m, torch.nn.Linear)
                )
                with (
                    projection.register_forward_pre_hook(interrupt),
                    stack[2].register_forward_hook(after_next),
                ):
                    watched = hooks()
                    output = list(engine.stream(PROMPT, CAMERA, cancel))
                    end = monotonic()
                    self.assertEqual(hooks(), watched)
                self.assertEqual(len(times), 1)
                self.assertEqual(reached, [])
                self.assertEqual(output, [])
                self.assertEqual(engine.turn["ids"], [])
                self.assertEqual(engine.turn["status"], "cancelled")
                self.assertEqual(hooks(), initial)
                print(
                    json.dumps(
                        {
                            "stack": name,
                            "cancel_ms": (end - times[0]) * 1000,
                            "hook_count_after": sum(map(len, hooks().values())),
                            "turn": engine.turn,
                        }
                    )
                )

            for name, stack in stacks.items():
                check_stack(name, stack)
            actual = complete()
            print(json.dumps({"after": actual, "same_tokens": actual == expected}))
            self.assertEqual(actual, expected)

    @unittest.skipUnless(
        os.getenv("STREAMRUA_HF_TEST_27B_INPUTS"),
        "requires all three local 27B processors",
    )
    def test_27b_processors(self):
        """Compare camera input IDs and action text without allocating model weights."""
        from transformers import AutoProcessor

        reference = None
        actions = "APPROACH B\nGRASP B\nLIFT B\nCARRY B\nPLACE B\nEND\n\n"
        prompt = "改用橙汁。 Put the orange juice in the basket.\n" + actions
        for name in ("27b-rl", "27b-sft", "27b-real"):
            with self.subTest(model=name):
                processor = AutoProcessor.from_pretrained(
                    weights.location(name),
                    local_files_only=True,
                    trust_remote_code=False,
                )
                tokenizer = processor.tokenizer
                self.assertEqual(tokenizer.eos_token_id, 248046)
                self.assertEqual(tokenizer.pad_token_id, 248044)
                batch = hf._image_batch(processor, prompt, CAMERA)
                info = hf._input_info(batch)
                self.assertEqual(info["image_grid_thw"], [[1, 46, 40]])
                ids = batch["input_ids"][0].tolist()
                self.assertEqual(ids.count(248056), 460)
                chat = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
                # The pinned chat template trims trailing prompt whitespace.
                # Decoding actions below must still preserve both newlines.
                self.assertIn(prompt.rstrip() + "<|im_end|>", chat)
                self.assertTrue(
                    chat.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
                )
                tokens = tokenizer.encode(actions, add_special_tokens=False)
                self.assertEqual(
                    tokenizer.decode(
                        tokens,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    ),
                    actions,
                )
                if reference is None:
                    reference = (info, tokens)
                self.assertEqual((info, tokens), reference)

    @unittest.skipUnless(
        os.getenv("STREAMRUA_HF_TEST_MODEL"), "requires a local CPU checkpoint"
    )
    def test_camera_stream(self):
        """Exercise the real model with no simulator, target labels or forced tokens."""
        import resource
        from time import monotonic

        model = os.environ["STREAMRUA_HF_TEST_MODEL"]
        prompt = {
            "smolvlm-500m-instruct": "Describe the image in detail using a numbered list. Give each item its own line.",
            "qwen3.5-0.8b": "List three objects you can see. Use exactly this format, one per line:\n1. [object]\n2. [object]\n3. [object]",
        }.get(weights.ALIASES.get(model.lower()), PROMPT)
        start = monotonic()

        def log(**record):
            print(
                json.dumps(
                    {"seconds": monotonic() - start, **record}, ensure_ascii=False
                ),
                flush=True,
            )

        log(
            model=model,
            prompt=prompt,
            image=str(CAMERA),
            sha256=hashlib.sha256(CAMERA.read_bytes()).hexdigest(),
        )
        with contextlib.closing(hf.HF(model, threads=8, max_new_tokens=96)) as engine:
            log(metadata=engine.metadata)
            event = threading.Event()
            output = []
            for delta in engine.stream(prompt, CAMERA, event):
                self.assertTrue(delta)
                self.assertNotIn("\n", delta[:-1])
                output.append(delta)
                log(delta=delta)
            text = "".join(output)
            log(text=text, turn=engine.turn)
            self.assertGreaterEqual(text.rstrip().count("\n"), 2)
            self.assertEqual(engine.turn["status"], "completed")
            self.assertGreater(engine.turn["tokens_in"], 1)
            if os.getenv("STREAMRUA_HF_TEST_CANCEL") == "1":
                partial = []
                for delta in engine.stream(prompt, CAMERA, event):
                    self.assertFalse(event.is_set())
                    partial.append(delta)
                    if "\n" in delta:
                        event.set()
                log(cancelled_text="".join(partial), turn=engine.turn)
                self.assertTrue(event.is_set())
                self.assertEqual(engine.turn["status"], "cancelled")
                self.assertTrue(text.startswith("".join(partial)))
        log(
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        )

    @unittest.skipUnless(
        os.getenv("STREAMRUA_HF_TEST_Q4_INPUTS"),
        "requires isolated Qwen4 runtime and vocabulary",
    )
    def test_qwen4_reference_ids(self):
        reference = json.loads((ROOT / "docs/data/camera/qa35.json").read_text())[
            "answers"
        ]
        processor = hf._Qwen4Image(weights.location("35b"))
        self.assertEqual(len(reference), 23)
        for row in reference:
            self.assertEqual(processor.ids(row["question"], 460), row["input_ids"])
        batch = processor.batch(reference[0]["question"], CAMERA)
        self.assertEqual(
            hf._input_info(batch)["input_ids_sha256"], reference[0]["input_sha256"]
        )
        self.assertEqual(int(batch["mm_token_type_ids"].sum()), 460)
        untrusted = processor.ids("<|image_pad|>", 1)
        self.assertEqual(untrusted.count(processor.special["<|image_pad|>"]), 1)


if __name__ == "__main__":
    unittest.main()
