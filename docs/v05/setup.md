# Install, run and verify Skydive StreamRUA

[简体中文](setup.zh-CN.md) · [Home](../../README.en.md) · [Performance](performance.md)

## Watch the recordings

From the repository root, use Linux, Bash and Python 3.10 or newer. Playback requires no model account, simulation runtime or weights.

```bash
./run.sh verify
./run.sh budget
./run.sh replay 8145
```

Open `http://127.0.0.1:8145/`. Scrub to inspect the camera input, voice, raw model output and measured drive at the same instant. The server binds only to loopback and serves files under `docs`. Forward the port over SSH for a remote host. The portable review checks the films, audio and input sheet, command attribution, audit digest and takeover timings. Physics audits also need the private logs and scene dependencies.

A successful `verify` confirms that the evidence is complete and consistent. The last line reports the six task outcomes separately. In the RoboDojo player, “Inspect the final grasp” and “Inspect the undo request” jump to the control samples used for the [missed thresholds](performance.md#robodojo-physics-checks).

## Prepare a simulation client

This section applies to auditing private data or starting a new task. The reference platform is Ubuntu 22.04 x86-64 with `uv`, Git, system build tools and isolated Python environments. Set the following variables in a new development directory. Keep one registry across sessions. Each of the six `demo` keys has one independent slot, including failed and interrupted attempts after registration.

```bash
umask 077
export V="$(dirname "$PWD")"
export VL="$PWD/.local/v05"
export V05_REGISTRY="$V/runs"
export STREAMRUA_HOME="$PWD/.local"
export CUDA_VISIBLE_DEVICES=""
```

**Existing read-only installations.** Set `STREAMRUA_ASR_PY`, `STREAMRUA_ASR_DIR`, `STREAMRUA_ASR_EN_DIR`, `V05_LIBERO_HOME`, `STREAMRUA_MESA`, `ROBOTWIN_HOME` and `V05_DOJO_PY` for the voice interpreter, Mandarin and English Zipformer directories, native LIBERO runtime, Mesa root containing `usr/lib`, dual-arm runtime and desk client interpreter respectively. Skip any installers you already satisfy. Never run installers against an existing workspace.

**Fresh installations.** The shared speech installer supplies ASR. The twin setup includes SAPIEN and software Vulkan. The third command provides OSMesa and offline media tools. Only install the components you need.

```bash
./run.sh setup speech
./run.sh setup robotwin
./run.sh setup sim
```

**LIBERO.** Use the pinned Fast-RUA simulator interface and LIBERO-PRO assets. This task reads RGB-D and joint measurements without a SAM3 checkpoint. The installation below requires a new directory. Keep `V05_LIBERO_HOME` set in subsequent shells.

```bash
export V05_LIBERO_HOME="$VL/libero-native"
(
  set -eu
  unset SETUP_DIR SRC_TARBALL_DIR SRC_DIR ASSETS_DIR CONFIG_DIR LOG_DIR FORCE_REINSTALL
  unset MUJOCO_GL PYOPENGL_PLATFORM LIBERO_CONFIG_PATH PYTHONPATH
  mkdir -p "$VL"
  mkdir "$V05_LIBERO_HOME"
  export UV_CACHE_DIR="$VL/uv" UV_PYTHON_INSTALL_DIR="$VL/python"
  export XDG_CACHE_HOME="$VL/cache" PIP_CACHE_DIR="$VL/pip"
  upstream="$V05_LIBERO_HOME/upstream"
  rev=51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd
  git init -q "$upstream"
  git -C "$upstream" fetch --depth=1 https://github.com/roboterax/Fast-RUA.git "$rev"
  git -C "$upstream" checkout --detach "$rev"
  uv python install --no-bin 3.11.18
  export BASE_PY="$(uv python find --managed-python 3.11.18)"
  export VENV="$V05_LIBERO_HOME/sim" DATA_DIR="$V05_LIBERO_HOME/pro"
  bash "$upstream/harness/scripts/setup/setup_libero.sh"
  uv pip install --python "$VENV/bin/python" -r requirements/v04-libero.txt
)
```

**RoboDojo.** These two commands install the CPU client only. The [native Isaac Sim 5.1 worker](dojo.md) needs a RoboDojo checkout, assets, cached materials, one isolated idle RTX GPU and a single-use local socket. Leave existing services alone.

```bash
uv venv --python 3.10 "$VL/dojo/client"
uv pip install --python "$VL/dojo/client/bin/python" -r requirements/robodojo-client.txt
```

**Optional acceleration.** Add `isal==1.8.0` to the new desk client for faster lossless PNG encoding. Set `V05_DOJO_PY="$VL/dojo/client/bin/python"` to select it explicitly.

## Six fixed tasks

Choose the key for the desired scene and audio. Replays use the included recordings. The `demo` command invokes the model and may incur charges. The breakfast feature is ready for playback.

| Environment | Key and speech | Scene argument |
| --- | --- | --- |
| LIBERO-PRO · MuJoCo | `juice` juice first and `milk` milk first, both Mandarin | `libero` |
| RoboTwin 2.0 · SAPIEN | `redirect` mid-carry edit, Mandarin · `team` two arms, English | `twin` |
| RoboDojo · Isaac Sim | `car` return car, Mandarin · `shampoo` return bottle, English | `dojo` |

### Preflight and launch

This example selects redirect. `doctor` checks the client, Mandarin recognizer and packages. By default it looks for the Codex executable without authenticating or connecting. `check` matches the selected PCM digests against the recording manifest and decodes each clip on CPU. Neither spends a run.

```bash
key=redirect
scene=twin
./run.sh budget
./run.sh doctor "$scene"
./run.sh check "$key"
```

**Default model.** Use an authenticated Codex CLI with access to `gpt-6.3-astra`. Two ephemeral read-only sessions can receive observations and finalized dialogue. Confirm the service may receive those data. Pick one of the two backends below when ready. For RoboDojo, prepare the single-use worker first.

```bash
./run.sh demo "$key"
```

**Compatible vision API.** Add `--external` during preflight to skip Codex discovery. Set `VISION_MODEL` to a served vision model ID. Supply an optional Bearer token through `STREAMRUA_API_KEY` and keep it out of command lines and logs. This launch is an alternative using the same slot.

```bash
./run.sh doctor "$scene" --external
./run.sh demo "$key" --api-base http://127.0.0.1:8000/v1 --model "${VISION_MODEL:?}"
```

Use a base ending in `/v1` with HTTPS for remote services. The [client](../../streamrua/v05/chat.py) sends `POST /v1/chat/completions` with explicit history, text, PNG data URLs and `stream=true`. It reads SSE `choices[0].delta.content` through `[DONE]`. The model must follow the [action protocol](../../streamrua/v05/steering.py). Local interface and interruption tests do not validate task completion by external models.

### Separate RoboDojo worker

Prepare RoboDojo, layouts, materials and Isaac Sim 5.1 as described in the [native setup](../../RUNTIME.md#robodojo). Expose one exclusively allocated idle RTX GPU to CUDA, Vulkan and NVML inside the Kit environment, with continuous ownership checks. The empty CUDA mask above applies only to the CPU client. Set the three external paths to the real read-only installations. Start from the project root with the Kit interpreter and a fresh private directory.

```bash
umask 077
PRIVATE_DIR="$(mktemp -d)"
PRIVATE_KIT_ROOT="$PRIVATE_DIR/kit"
mkdir "$PRIVATE_KIT_ROOT"
printf '%s\n' "$PRIVATE_DIR/bridge.sock"
python -B -m tools.v05.dojo.worker --run --gallery \
  --repo-root "$ROBODOJO_ROOT" --experience "$ISAAC_EXPERIENCE" \
  --portable-root "$PRIVATE_KIT_ROOT" --material-cache "$LOCAL_MATERIALS" \
  --socket "$PRIVATE_DIR/bridge.sock" --idle-seconds 180
```

After `READY RoboDojo v5`, export `STREAMRUA_V05_ISAAC_SOCKET` in the CPU client shell with the printed path. Select `scene=dojo` and either `key=car` or `key=shampoo`. Launch once as above. Both processes must see the same socket. The worker closes on disconnect. `--gallery` selects only the presentation camera. The model still sees head RGB-D.

### Resident Fast-RUA service

For native Fast-RUA Python tools and SAM 3 see the [deployment guide](../../RUNTIME.md). This example needs an allocated idle GPU and permission to download weights. Check for reusable local copies first.

```bash
./run.sh models available
./run.sh setup vllm
./run.sh models download 4b
./run.sh guard --gpus "${GPU:?}" --idle 60 serve \
  --engine vllm --model 4b --gpus "$GPU" --tp 1 --port 8124
```

At `http://127.0.0.1:8124` use `GET /health` and `GET /v1/models`, then `POST /v1/chat/completions`. Supply `X-StreamRUA-Session` and increasing `X-StreamRUA-Version`. Send the same two headers to `POST /v1/streamrua/interrupt` to interrupt. Native Python tools and the v0.5 action protocol differ. Serving alone does not validate v0.5 model compatibility.

## Audit and export

Use an existing complete recording with the original `key` and `scene`. Preserve the ticket, audio, raw responses, joint and physics evidence and `receipts.json`. Public playback contains a portable subset. `audit` uses the scene client and speech runtime without starting a new run.

```bash
run="$V05_REGISTRY/showcase/$key"
out="$(mktemp -d)"
./run.sh audit "$scene" "$run" > "$out/audit.json"
```

For an unsuccessful task, `audit` writes `success: false` and the failed conditions to the report, then exits with status 1. Inspect `score.checks`. If the evidence is missing or corrupt, inspect the original recording first.

Export from existing states needs scratch space, media packages from `./run.sh setup sim`, FFmpeg 7 and DejaVu Sans Mono. RoboDojo reads native frames directly. Use new output subdirectories.

```bash
MEDIA_PY="$STREAMRUA_HOME/sim/bin/python"
(
  source "tools/v05/$scene/env.sh"
  "$V05_SIM_PY" -B -m tools.v05.gallery_frames "$run" "$out/frames" --workers 2
)
"$MEDIA_PY" -B -m tools.v05.gallery_movie \
  "$run" "$out/frames" "$out/audit.json" "$out/export"
```

## Offline regression

The first three commands require the Python standard library. The final two use FontTools and pytest in the media environment. The API test uses a local temporary SSE server. No GPU, model or token is needed.

```bash
./run.sh verify
python3 -B -m tools.v05.paired --check
python3 -B -m unittest discover -s tests -p test_release.py
"$STREAMRUA_HOME/sim/bin/python" -B -m tools.v05.figures --check
"$STREAMRUA_HOME/sim/bin/python" -B -m pytest -p no:cacheprovider -q tests/test_v05_pipeline.py
```
