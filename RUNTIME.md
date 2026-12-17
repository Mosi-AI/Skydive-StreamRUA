# Local guide · 本地运行

[English overview](README.en.md) · [中文运行指南](RUNTIME.zh-CN.md) · [Paired timings](COMPARISON.md)

## Watch and audit · 播放与核验

From this checkout, use Python 3.10+ and a browser with H.264/AAC support. Playback and verification are offline. The HTTP server listens on the loopback interface and serves only `docs/`.

```bash
./run.sh verify
./run.sh preview 8127
```

Open `http://127.0.0.1:8127/?lang=en` or `http://127.0.0.1:8127/?lang=zh#compare`. For a remote workstation, forward its TCP port 8127 through your existing SSH connection.

点击“对齐改口播放”可同时看两回。起点为各自第一次改口前一秒，A/B 按钮切换有声的一侧。单独播放可以看到任意一回的结尾。展开“查看语音和模型原文”即可逐帧查看。串行对比可切换种子、拖动时间轴，点击曲线可跳到相应时刻。

The [film manifest](docs/data/verification.json) lists SHA-256 digests of both the source exports and the smaller versions here. The six full recordings preserve frame count, frame timestamps and audio. The film uses [marked cuts and speeds](docs/data/cut.json) with added English titles. The MP4 muxer rounded the final AAC packet’s displayed duration by at most 18 samples at 48 kHz. The compressed audio payloads, timestamps, total track durations and decoded audio hashes matched. Only video was re-encoded.

- [Episodes](docs/data/episodes.json) identify the source run, speech times, control times and original SHA-256 values. The six per-episode JSON files contain generated text deltas, actual commands, cancellations, selected control fields and physical outcomes.
- `./run.sh verify` checks the seven local movie hashes, traces each command to model text and a control step, checks local documentation and speech fixtures, and recomputes the paired statistics. It can run without the original recordings. Independent re-encoding or a full physics replay would require the external archive.
- `python3 -B tools/chart.py` regenerates the two README charts from the paired timing data.

## Scope · 版本范围

The simulation runtime and experiment data originate from `7189d53c039bc2fcba566eb999b7bfccd9e0b425`. This branch excludes the historical media and archived experimental history. Setup and simulation use separate environments. The lightweight launcher exposes the documented v0.4 commands, without earlier release launchers or the full research campaign toolkit.

本分支为独立快照。影片来自已有实验，按照两个回合一个环境筛选。保留运行代码、必要的语音输入、配对统计和精选回合的记录摘录。旧版入口、全量原始数据、逐回合多份编码、权重和外部资产未打包。以下命令用于新实验，随机生成与外部服务会导致结果不同。

## Simulation prerequisites · 仿真准备

Use a fresh Linux x86-64 checkout with Bash, Git, Python, uv and the installers’ system utilities. Setup scripts download dependencies into separate directories. Set the paths below in the current shell. Viewing the films does not run models or install packages.

```bash
export STREAMRUA_HOME="$PWD/.local"
export STREAMRUA_RUNS="$PWD/runs"
./run.sh v04 --help
./run.sh v04 setup voice
./run.sh v04 voice-check --lang both
```

The recorded prompts use Kokoro-generated audio. Both languages are processed through streaming speech recognition. The browser microphone is a separate `live` input. Use a trusted machine, a private working directory and a provider authorized to receive the text and images in each experiment. Hosted model access, network availability and any usage fees are external. The Codex adapter requires an authenticated CLI with access to `gpt-6.3-astra`. No credentials are included.

### LIBERO · Fast-RUA 9B

Use an authorized SAM 3 checkpoint and a dedicated idle GPU. The native Python tool environment needs a Linux kernel with Landlock and seccomp support. Set `GPU` to an available physical device ID. A separate idle SAM GPU can replace `same`. Check device memory before any run.

```bash
export SAM3_CHECKPOINT_PATH=/absolute/path/to/sam3.pt
./run.sh setup
./run.sh v04 setup libero
./run.sh v04 setup libero --check
./run.sh v04 models download 9b
./run.sh v04 models check 9b
./run.sh v04 guard --gpus "${GPU:?}" --idle 60 run libero --device "$GPU" \
  --model 9b --backend cached --sam3-device same --require-speed --require-pose \
  --layout pantry --focus --no-memory --alternative-score 0.7 --turns 36 \
  --trigger-mm 3 --verify-separation --review-camera-only --review-motion \
  --series zh:4:forward,zh:4:reverse
```

The `--no-memory` option disables the auxiliary memory feature. The actual conversation remains available in the history. The model emits Python tool calls. The executor checks their arguments. See [native tools](streamrua/v04/libero) and [motion checks](streamrua/v04/libero/pose.py).

### RoboTwin · Matched pair

Use the local CPU simulator with Mesa software Vulkan. A separately authorized model service runs inference. The following commands exercise the two configurations for a single seed from the [comparison](COMPARISON.md). Use `--reverse` for a left destination, with the language and seed from the table. The original experiment counterbalanced run order.

```bash
./run.sh v04 setup robotwin
(
  export STREAMRUA_ROBOTWIN_CAPTURE=demand
  export STREAMRUA_ROBOTWIN_PACING=substep
  export STREAMRUA_ROBOTWIN_FEEDBACK=dense
  export STREAMRUA_ROBOTWIN_IK=preflight
  export STREAMRUA_ROBOTWIN_SPEECH=standard
  STREAMRUA_ROBOTWIN_NUMERALS=standard ./run.sh v04 run robotwin \
    --seed 16 --lang zh --mode serial --context session --gentle --cancel-at final
  STREAMRUA_ROBOTWIN_NUMERALS=compact ./run.sh v04 run robotwin \
    --seed 16 --lang zh --mode stream --context steer --gentle --cancel-at final \
    --anchor --reuse-frame --anchor-age 12
)
```

To try the two-arm follow-up, use an English trial with the reverse direction.

```bash
./run.sh v04 run robotwin --seed 1 --lang en --mode stream --context session --dual-arm --team --reverse
```

Use the separate browser console for interactive speech. The console reports its own loopback URL on startup.

```bash
./run.sh v04 live robotwin --lang zh --context session
```

### RoboDojo · Isaac Sim 5.1

Prepare an authorized Isaac Sim 5.1 installation, matching [RoboDojo source](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e), offline assets, local material cache and a private Kit configuration. Use a dedicated GPU isolated for both CUDA and Vulkan. The client and worker use different Python environments. `SHARED_ROOT` should be a short private path visible in both. Run the worker in the prepared Isaac environment and copy the printed socket path into the client shell.

```bash
umask 077
private=$(mktemp -d "${SHARED_ROOT:?}/d03-XXXXXXXX")
printf '%s\n' "$private/bridge.sock"
"${ISAAC_PY:?}" -Bu tools/v04_dojo_server.py --run \
  --repo-root "${ROBODOJO_ROOT:?}" --experience "${KIT_COPY:?}" \
  --portable-root "${KIT_ROOT:?}" --material-cache "${MATERIAL_CACHE:?}" \
  --socket "$private/bridge.sock" --height 1080 --film-view profile \
  --kit-threads 8 --physics-threads 2 --fabric --fast-reads --idle-seconds 900
```

When the worker prints `READY RoboDojo v4`, start a client in a separate shell with the voice environment prepared as above.

```bash
export V04_DOJO_PY="$STREAMRUA_HOME/robodojo/venv/bin/python"
uv venv --python 3.10 "$STREAMRUA_HOME/robodojo/venv"
uv pip install --python "$V04_DOJO_PY" -r requirements/robodojo-client.txt
export STREAMRUA_V04_ISAAC_SOCKET=/absolute/path/to/bridge.sock
./run.sh v04 run dojo --lang zh --seed 1 --context session --carry --natural --clear-release
./run.sh v04 run dojo --lang en --seed 1 --context session --carry --natural --clear-release --reverse
```

Each client connection starts a new episode. Undo, release, a new observation and the next grasp take place within the same episode.

### Local model serving · 本地模型接口

The optional [gateway](streamrua/v04/gateway.py) exposes Chat Completions over loopback. Check device compatibility, authorized weights and the optional engine’s dependencies first. An example using a dedicated idle device follows.

```bash
./run.sh v04 models available
./run.sh v04 setup vllm
./run.sh v04 models download 4b
./run.sh v04 guard --gpus "${GPU:?}" --idle 60 serve \
  --engine vllm --model 4b --gpus "$GPU" --tp 1 --port 8124
```

In a second shell, with any gateway authentication configured as required, check `GET /health` and `GET /v1/models` on `127.0.0.1:8124`. The gateway accepts `POST /v1/chat/completions` with streaming and `POST /v1/streamrua/interrupt`. The server returns model text and tool data. The client controls simulation. Serving options and available weight manifests do not imply completed-task validation for every backend.

### External model clients

The RoboTwin and RoboDojo commands use `--provider codex` by default. For a compatible model, set `STREAMRUA_BASE_URL` to a provider endpoint ending in `/v1` and supply `STREAMRUA_API_KEY` in the environment if required. Use HTTPS for remote services. Loopback servers may use HTTP. The Responses client reads `OPENAI_API_KEY`. Keep credentials outside the repository. Both clients send text and images.

```bash
./run.sh v04 live robotwin --lang en --provider chat --model "${VISION_MODEL:?}" \
  --mode stream --context explicit --keep-alive
```

The `session` and `steer` context options are specific to the Codex adapter. `--keep-alive` applies to `chat` and `responses`. The [gateway tests](tests/test_v04_gateway_http.py) exercise versioned interruption, cancellation and streaming. Pair `X-StreamRUA-Session` with a positive, increasing `X-StreamRUA-Version` on completion requests. Send the same headers and no body to the interrupt endpoint to retire all work through that version. The next completion must have a higher version. Set `STREAMRUA_SERVE_KEY` to require Bearer authentication.

## Regression checks · 回归检查

Use the matching environment for each suite. Python-only checks need no simulator or GPU. The HTTP suite uses a delayed test worker. Native tests require the corresponding local installations, and the recorded-episode test requires an external episode folder.

```bash
./run.sh verify
python3 -B -m pytest -q -p no:cacheprovider tests --ignore=tests/test_v04_gateway_http.py
"$STREAMRUA_HOME/gateway/bin/python" -B -m unittest discover -s tests -p test_v04_gateway_http.py
```

The showcase was checked with archived evidence, local playback, native CPU tests and gateway protocol tests. No new full-task model runs were added during packaging.
