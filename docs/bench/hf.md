# Local vision models for the simulation bench

For the v0.3 action protocol, streaming service, per-model test coverage and CLI, start with [model deployment](actions.md#models). Any historical skill results below were obtained with the earlier controller.

Run from `v01/`. The [HF provider](../../streamrua/bench/hf.py) accepts a registered name or a local directory. It never downloads a model during inference. The separate [weights CLI](../../streamrua/bench/weights.py) uses the Python standard library on Linux.

```bash
./run.sh bench setup hf
./run.sh bench models available
./run.sh bench models download qwen3.5-2b
./run.sh bench models check qwen3.5-2b
./run.sh bench run libero --provider hf --model qwen3.5-2b --device cpu --timeout 600 --budget 20000
```

The [setup command](../../tools/setup_bench_hf.sh) selects and validates the two Python environments. It leaves model downloads to `bench models download`. Use `./run.sh bench setup hf --dense-only` if 35B is out of scope. The last command runs the [LIBERO two-carton simulation](libero.md). The model supplies text. The common runtime validates the program, handles revisions, and controls the simulation. All variants, including Real, are used only in simulation.

## Checkpoints

The [upstream model table at commit 51f1db0](https://github.com/roboterax/Fast-RUA/tree/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd#model-checkpoints) lists six Fast-RUA checkpoints. Each canonical name links to its pinned download manifest. GB are decimal and include the tokenizer and configuration files.

| Canonical name | Short name | Backbone | GB |
| --- | --- | --- | ---: |
| [fast-rua-4b-sft](../../streamrua/bench/manifests/fast-rua-4b-sft.json) | `4b` | Qwen3.5 | 10.37 |
| [fast-rua-9b-sft](../../streamrua/bench/manifests/fast-rua-9b-sft.json) | `9b` | Qwen3.5 | 18.84 |
| [fast-rua-27b-rl](../../streamrua/bench/manifests/fast-rua-27b-rl.json) | `27b-rl` | Qwen3.8 | 55.66 |
| [fast-rua-27b-sft](../../streamrua/bench/manifests/fast-rua-27b-sft.json) | `27b-sft` | Qwen3.8 | 54.73 |
| [fast-rua-27b-real](../../streamrua/bench/manifests/fast-rua-27b-real.json) | `27b-real` | Qwen3.8 | 54.73 |
| [fast-rua-qwen4-35b-a3b-sft](../../streamrua/bench/manifests/fast-rua-qwen4-35b-a3b-sft.json) | `35b` | Qwen4 MoE | 111.94 |
| [qwen3.5-2b](../../streamrua/bench/manifests/qwen3.5-2b.json) | `qwen-2b` | Qwen3.5 | 4.57 |
| [qwen3.5-0.8b](../../streamrua/bench/manifests/qwen3.5-0.8b.json) | `qwen-0.8b` | Qwen3.5 | 1.77 |
| [qwen3-vl-2b-instruct](../../streamrua/bench/manifests/qwen3-vl-2b-instruct.json) | `qwen3-vl-2b` | Qwen3-VL | 4.27 |
| [internvl3_5-2b-hf](../../streamrua/bench/manifests/internvl3_5-2b-hf.json) | `internvl3.5-2b` | InternVL3.5 HF | 4.71 |
| [smolvlm-500m-instruct](../../streamrua/bench/manifests/smolvlm-500m-instruct.json) | `smolvlm-500m` | Idefics3 | 1.02 |

Names are case-insensitive. The full Hugging Face and ModelScope repository IDs in the manifests also work. Specify the training variant for 27B. `python3 -B -m streamrua.bench.weights available --json` lists all aliases, directories, byte counts, and revisions. The Python registry exposes `MODELS`, `ALIASES`, `canonical()`, and `resolve()`.

## Downloads and verification

```bash
python3 -B -m streamrua.bench.weights download --workers 6 4b 9b 35b 27b-rl 27b-sft 27b-real
python3 -B -m streamrua.bench.weights download qwen3.5-2b qwen3.5-0.8b qwen3-vl-2b internvl3.5-2b smolvlm-500m
python3 -B -m streamrua.bench.weights check 4b 9b 35b 27b-rl 27b-sft 27b-real
```

- New downloads go only to `~/local/streamrua/bench-hf/<checkpoint>`. The resolver also reuses complete snapshots directly under `~/local/streamrua/` and `~/local/streamrua/options/` read-only. With 4B, 9B and 35B already installed, the eight new snapshots total 181,462,941,258 bytes.
- ModelScope is the pinned byte source. Each manifest records the corresponding Hugging Face revision. The safetensors digests match both registries. Metadata can differ across registries, including the SmolVLM chat template. Keep the metadata from the same snapshot.
- The downloader issues bounded HTTPS range requests, verifies ranges, and writes an ordered partial file. Rerun the same command to resume. A checkpoint file becomes visible only after size and SHA-256 verification. A digest failure preserves the failed download for diagnosis. Existing files are never replaced. No checkpoint Python, pickle, or ONNX files are downloaded.
- `available` checks presence and sizes. `check` hashes every file. To keep repeated startup practical, model construction checks metadata digests and shard sizes by default. Use `HF(..., verify=True)` for full verification at load. The manifest supplies the expected hashes in `.metadata` and the `verification` field records the check performed. Local directories without a pinned alias are marked `local_unpinned`.

## Inference and cancellation

For this standalone example, first copy the `export STREAMRUA_BENCH_HF_PY=...` line printed by `./run.sh bench setup hf`.

```bash
"$STREAMRUA_BENCH_HF_PY" -B - <<'PY'
from contextlib import closing
from pathlib import Path
from threading import Event
from streamrua.bench.hf import HF

image = Path("docs/data/camera/mixed/15.webp")
prompt = ("What do you see? Answer in exactly three short lines. On line 1 name the robot part, "
          "on line 2 name one object, on line 3 give its color. No other text.")
cancel = Event()
with closing(HF("qwen3.5-2b", device="cpu", threads=8, max_new_tokens=64)) as engine:
    for delta in engine.stream(prompt, image, cancel):
        print(delta, end="", flush=True)
    print()
    print(engine.turn)
PY
```

- Pass `HF("/absolute/path/to/model")` for a complete local chat VLM with a supported native Transformers processor, model, tokenizer, chat template, and safetensors. The loader passes `local_files_only=True`, `trust_remote_code=False` and `use_safetensors=True` for model weights. An arbitrary remote ID does not trigger a network lookup. Use local full checkpoints, without adapters that redirect to another base model.
- Each turn sends just the supplied text and a fresh RGB image through the checkpoint processor. The code removes image metadata, supplies no filename or simulator state to the model, and performs no custom crops, OCR or overlays. The sample [15.webp](../data/camera/mixed/15.webp) already contains labeled crops. Standard processor resizing and tiling still apply.
- Dense models use `AutoProcessor` and `AutoModelForImageTextToText.generate`. Greedy single-beam decoding uses the incremental cache within a request. The callback discards the prompt and decodes generated text without tokenization-space cleanup. Special tokens are skipped. It preserves whitespace, incomplete lines and blank lines, releasing each newline immediately even when a token contains several. The caller receives text deltas. No parser or tool runs in this provider.
- Use one active iterator per instance. Use a fresh event for each request. Set it to cancel and let the iterator finish before reusing the model. Close an abandoned iterator before starting another request. `.close()` stops the worker and releases the model. `.metadata` and `.turn` are JSON-serializable. The latter records input token count and digest, tensor shape, optional image grid, generated IDs and monotonic timestamps.
- The default limit is 512 new tokens. With the dense runtime, `dtype` accepts `bfloat16` (default), `float16` or `float32`. `threads` sets the Torch intra-op thread count for the process. The bench uses eight CPU threads or two host threads for GPU inference.

### Cancelling an in-flight review

When a revision arrives during the first forward pass, the old review can still be processing the image. Dense models check cancellation before each supported vision and decoder block during prefill and decoding, as well as at token boundaries. This lets the next queued request start before the old review predicts its first token.

The provider installs temporary PyTorch forward pre-hooks on the following `ModuleList` entries under `model`. Shared blocks get one hook each, with a maximum of 256 hooks per request. Existing hooks are preserved. The provider removes its own handles on normal return, cancellation, iterator or model closure, partial registration failure and model error. Only the hook's request-specific cancellation exception is handled locally. Model exceptions still reach the caller.

| Dense family | Vision | Decoder |
| --- | --- | --- |
| Qwen3-VL, Qwen3.5, Fast-RUA 4B/9B/27B | `visual.blocks` | `language_model.layers` |
| InternVL3.5 HF | `vision_tower.encoder.layer` | `language_model.layers` |
| SmolVLM (Idefics3) | `vision_model.encoder.layers` | `text_model.layers` |

Cancellation is cooperative. Image preprocessing, a running block and operations outside these stacks may finish before the next check. Local models with other layouts retain the token-level stop. **Qwen4 35B runs in a separate process.** It checks the parent's response after preparing the input and at each generated token. During prefill the parent can wait for the child's full first forward pass. The dense hooks do not cross that process boundary.

In a CPU replay of three saved RoboDojo requests, the Qwen3-VL-2B client cancelled the review about 1.56 seconds after it began. The interval from sending cancellation to the new request's `begin` event fell from 7.811 seconds to 0.023 seconds. Measured from the same cancellation signal, the first new token arrived after 10.654 seconds and the first complete action line after 11.109 seconds, down from 17.444 and 17.854 seconds respectively. The stale review emitted no text. Both completed requests matched the archived token IDs. This single comparison measures provider queueing and generation only. A simulation run is needed to evaluate motion overlap.

## Large CPU models

```bash
./run.sh bench run libero --provider hf --model 35b --device cpu --timeout 600 --budget 20000
./run.sh bench run libero --provider hf --model 27b-rl --device cpu --timeout 600 --budget 20000
```

Run one large model at a time. Substitute `27b-sft` or `27b-real` for the other dense variants. After the first action starts, the simulation counts holds waiting for revisions and review against the tick budget. At 20 Hz, 2,500 steps cover about 125 seconds. The longer budget above retains ordinary pacing and review. The model timeout is separate. For smaller models on this host, the bench accepts `--device 5` when physical GPU 5 is idle and has no compute process. The CLI maps that physical GPU into the worker as `cuda:0`.

**27B.** The release calls the backbone Qwen3.8. Its configuration uses the built-in `qwen3_5` model type. The native RL tokenizer is `Qwen3_5Tokenizer`. SFT and Real select `Qwen2Tokenizer`. Keep each checkpoint's own files. The provider disables thinking, explicitly enables caching, overrides the sampling defaults with greedy decoding and combines tokenizer and model EOS IDs. The stop IDs are 248046 and 248044. Both are checked at each token.

All three 27B processors give the same input IDs for the initial, revised, review and Chinese prompts tested on `15.webp`. The grid is 1 × 46 × 40 with 460 image tokens. Their chat template trims trailing whitespace from the user message. Action decoding preserves line breaks, including the two-newline token. Transformers 5.6.2 may warn about a missing `axial` validator for the vision config. Its Qwen3.5 implementation computes vision rotary positions on both image axes using the published base of 10000. The CPU uses the Torch fallback for gated attention. No extra kernel package or tokenizer override is needed.

**35B.** Use CPU BF16. The regular Python launches a private child using the Qwen4 environment selected below. On this host it uses `~/local/streamrua/options/q4/bin/python`. Set `STREAMRUA_BENCH_Q4_PY` to override that interpreter. The isolated environment uses Transformers 5.26.0, Torch 2.9.1, safetensors 0.8.0, tiktoken 0.14.0 and Accelerate 1.12.0. Its published processor refers to custom Python. To avoid running checkpoint code, the single-image path uses the installed Qwen2VL image processor and tiktoken with the pinned vocabulary and Qwen4 chat protocol. It matches all 23 archived [reference token sequences](../data/camera/qa35.json). The [local MoE layout](../../experiments/models/moe.py) validates the tensor mapping. The loader reads slices into BF16 parameters and memory-maps the 40.96 GB n-gram table, accessing selected rows. No second full copy is required.

On this host the 35B camera smoke test peaked at 68.77 GiB RSS in the child. Two starts took about 61 and 70 seconds. First requests took about 122 and 117 seconds after load. A repeat reached the first newline after about 33 seconds and was cancelled there. These are single-image timings on a shared machine. They do not measure physics outcomes.

## Setup and tests

Run these commands from `v01/`. The first checks the installed environments without installing anything. The second prepares both runtimes, creating missing environments with `uv` on Linux. The third prepares only the dense runtime.

```bash
./run.sh bench setup hf --check
./run.sh bench setup hf
./run.sh bench setup hf --dense-only
```

The [setup script](../../tools/setup_bench_hf.sh) validates installed package versions against the [dense lock](../../requirements/model.txt) and [Qwen4 lock](../../experiments/models/qwen4-requirements.txt), checks WebP support and imports the model classes with GPUs hidden. It reuses existing environments read-only. An explicit missing interpreter, partial installation or incompatible package causes a diagnostic. Choose a working interpreter or a fresh location. It never updates an existing environment.

| Runtime | Explicit interpreter | Local installation under `STREAMRUA_HOME` | Shared fallback |
| --- | --- | --- | --- |
| Dense | `STREAMRUA_BENCH_HF_PY` | `model/bin/python` | `~/local/streamrua/clean/model/bin/python` |
| Qwen4 | `STREAMRUA_BENCH_Q4_PY` | `q4/bin/python` | `~/local/streamrua/options/q4/bin/python` |

The default `STREAMRUA_HOME` is `v01/.local`. Selection follows the table from left to right. If neither installation exists, setup calls [the model installer](../../tools/setup.sh) and [the Qwen4 installer](../../experiments/models/setup.sh) as needed under that home. The bench resolves the same interpreters automatically. For the standalone Python examples, use the export lines printed by setup. On this host they are

```bash
export STREAMRUA_BENCH_HF_PY="$HOME/local/streamrua/clean/model/bin/python"
export STREAMRUA_BENCH_Q4_PY="$HOME/local/streamrua/options/q4/bin/python"
```

The default test suite uses local fixtures and no network. The optional tests use real files. The camera test can be run separately for each installed alias. Enable the second request to cancel at the first newline. The 27B and Qwen4 input checks run without loading model weights.

`STREAMRUA_HF_TEST_PREFILL` selects a small dense CPU model for the cancellation test. It uses `15.webp`, sets the event inside a projection in the second vision block and then in the second decoder block on separate requests, and reports the time until each iterator stops. It verifies that the next block does not complete, no stale tokens escape, the hook registry returns to its initial state and a subsequent full request produces identical text and token IDs. Run one alias at a time.

```bash
"$STREAMRUA_BENCH_HF_PY" -B -m unittest discover -s tests -p test_bench_hf.py
STREAMRUA_HF_TEST_MODEL=qwen3.5-2b STREAMRUA_HF_TEST_CANCEL=1 \
  "$STREAMRUA_BENCH_HF_PY" -B -m unittest discover -s tests -p test_bench_hf.py
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 STREAMRUA_HF_TEST_PREFILL=qwen3-vl-2b \
  "$STREAMRUA_BENCH_HF_PY" -B -m unittest discover -s tests -p test_bench_hf.py
STREAMRUA_HF_TEST_27B_INPUTS=1 \
  "$STREAMRUA_BENCH_HF_PY" -B -m unittest discover -s tests -p test_bench_hf.py
TIKTOKEN_CACHE_DIR="" STREAMRUA_HF_TEST_Q4_INPUTS=1 \
  "${STREAMRUA_BENCH_Q4_PY:-$HOME/local/streamrua/options/q4/bin/python}" -B -m unittest discover -s tests -p test_bench_hf.py
```

A model can ignore formatting instructions. The 0.8B and SmolVLM models each initially produced one line. Numbered-list prompts yielded multiple lines. SmolVLM repeated content. The smoke test checks streaming and cancellation only. No generated text is repaired or scored as a successful robot action.
