# Preview and reproduce v0.5

[简体中文](setup.zh-CN.md) · [Design](research.md) · [Timing and limits](timing.md)

## Watch the recordings

From a checkout containing v0.5, use Linux, Bash and Python 3.10 or newer. Playback requires no model account, simulation runtime or weights.

```bash
./run.sh v05 verify
./run.sh v05 budget
./run.sh v05 preview 8135
```

Open `http://127.0.0.1:8135/`. Scrub to inspect the camera input, voice, raw model output and measured drive at the same instant. The server binds only to loopback and serves files under `docs`. Forward the port over SSH for a remote host. The portable review checks the films, audio and input sheet, command attribution, audit digest and takeover timings. Physics audits also need the private logs and scene dependencies.

## Prepare a simulation client

This section applies to auditing private data or starting a new task. The reference platform is Ubuntu 22.04 x86-64 with `uv`, Git, system build tools and isolated Python environments. Set the following variables in a new development directory. Keep one registry across sessions. Each scene has three slots including failures and interruptions after registration.

```bash
umask 077
export V="$(dirname "$PWD")"
export VL="$PWD/.local/v05"
export V05_REGISTRY="$V/runs"
export STREAMRUA_HOME="$PWD/.local"
export CUDA_VISIBLE_DEVICES=""
```

**Existing read-only installations.** Set `STREAMRUA_ASR_PY`, `STREAMRUA_ASR_DIR`, `V05_LIBERO_HOME`, `STREAMRUA_MESA`, `ROBOTWIN_HOME` and `V05_DOJO_PY` for the voice interpreter, Mandarin Zipformer directory, native LIBERO runtime, Mesa root containing `usr/lib`, dual-arm runtime and desk client interpreter respectively. Skip any installers you already satisfy. Never run installers against an existing workspace.

**Fresh installations.** The shared speech installer supplies ASR. The twin setup includes SAPIEN and software Vulkan. The third command provides OSMesa and offline media tools. Only install the components you need.

```bash
./run.sh v04 setup voice
./run.sh v04 setup robotwin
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

**Optional lossless encoding accelerator.** Install this only in a fresh client environment. This example uses a separate desk client matching the paired encoding test. Use the final line only with an existing handoff record and a new output path. It requires neither SAPIEN nor a new run.

```bash
uv venv --python 3.10 "$VL/codec"
uv pip install --python "$VL/codec/bin/python" -r requirements/robodojo-client.txt isal==1.8.0
export V05_DOJO_PY="$VL/codec/bin/python"
"$V05_DOJO_PY" -B -m tools.v05.png_profile "$V05_REGISTRY/twin/attempt-1" "$VL/twin-encoding.json"
```

## Offline preflight

```bash
./run.sh v05 doctor libero
./run.sh v05 doctor twin
./run.sh v05 doctor dojo
```

Each command checks one scene. It looks for `codex` on PATH, checks all four Zipformer files and voice inputs against their digests, and lists client dependency versions. It cannot confirm account access or Kit readiness. It does not reserve an attempt. The reference host already had isolated installations. We verified those installations without repeating the full downloads.

## Run or audit one task

**The following run consumes one slot.** Choose only one scene. Use Codex with authorized access to `gpt-6.3-astra`. Two temporary tool-free sessions send observed sensor views and confirmed speech history to the provider. Simulation only. The optional `--serial` switch disables prefill and early line execution, and waits for final ASR before interruption. A serial attempt consumes its own slot.

```bash
./run.sh v05 budget
./run.sh v05 run libero
```

Keep the entire `$V05_REGISTRY/<scene>/attempt-N` directory, including `ticket.json`, voice, queries, events, joints, depth, physics samples, any failure report and `receipts.json`. The following read-only audit needs an existing recording. It checks action ownership, reruns recognition locally and evaluates physics evidence.

```bash
./run.sh v05 audit libero "$V05_REGISTRY/libero/attempt-1"
```

[Moving tray](libero.md) · [Midair handoff](twin.en.md) · [Undo and resume](dojo.md)
