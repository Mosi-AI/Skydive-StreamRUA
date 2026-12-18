# 安装、运行和复核 Skydive StreamRUA

[English](setup.md) · [中文首页](../../README.md) · [性能对比](performance.zh-CN.md)

## 只看成片

在仓库根目录，使用 Linux、Bash 和 Python 3.10 以上版本。以下操作无需登录模型、下载权重或启动仿真。

```bash
./run.sh verify
./run.sh budget
./run.sh replay 8145
```

浏览器打开 `http://127.0.0.1:8145/`，拖动时间轴查看同一时刻的输入图、语音、模型原文和实际动作。服务仅绑定回环地址，只读提供 `docs`。远程开发可通过 SSH 本地转发该端口。`verify` 核对影片、录音、输入图摘要、指令归属、审计摘要和接管时间。原始关节及接触二进制留在私有记录目录，物理复核另需对应环境。

`verify` 成功表示证据完整且相互一致。末行单独列出六个任务的物理核验结果。两条 RoboDojo 可在回放中点击“查看末段夹持”或“查看撤销时刻”，直接跳到[未通过的判据](performance.zh-CN.md#robodojo-物理核验)对应的控制步。

## 运行前准备

运行仿真或复核完整记录需要准备对应客户端。参考平台为 Ubuntu 22.04 x86-64，使用 `uv`、Git、系统编译工具和独立的 Python 环境。在新的开发目录中设置私有缓存和固定的登记根目录。六个 `demo` 各有一个独立名额，登记后失败或中断也会占用。保持同一个登记根目录。

```bash
umask 077
export V="$(dirname "$PWD")"
export VL="$PWD/.local/v05"
export V05_REGISTRY="$V/runs"
export STREAMRUA_HOME="$PWD/.local"
export CUDA_VISIBLE_DEVICES=""
```

**已有只读安装。** 可直接设置 `STREAMRUA_ASR_PY`、`STREAMRUA_ASR_DIR`、`STREAMRUA_ASR_EN_DIR`、`V05_LIBERO_HOME`、`STREAMRUA_MESA`、`ROBOTWIN_HOME` 和 `V05_DOJO_PY`。这些变量分别指向语音解释器、中文和英文 Zipformer 目录、原生仿真安装、含 `usr/lib` 的 Mesa 目录、双臂安装和桌面客户端解释器。跳过已满足的安装步骤。不要在旧目录执行安装。

**新安装。** 语音复用既有安装器，双臂使用 SAPIEN 与 CPU Vulkan，第三行准备 OSMesa 和离线媒体工具。只安装所需的组件。

```bash
./run.sh setup speech
./run.sh setup robotwin
./run.sh setup sim
```

**LIBERO。** 使用固定版本 Fast-RUA 的仿真接口和 LIBERO-PRO 资产。v0.5 的模型读取 RGB-D 与本体测量，这条路线无需 SAM3 权重。下列安装只可向全新目录写入。后续终端也要设置 `V05_LIBERO_HOME`。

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

**RoboDojo。** 下面仅安装 CPU 客户端。[原生 Isaac Sim 5.1 工作进程](dojo.zh-CN.md#复核与复现)另需 RoboDojo 资产、材质缓存、隔离的单张空闲 RTX 卡和单次本地套接字。不得连接其他已运行的服务。

```bash
uv venv --python 3.10 "$VL/dojo/client"
uv pip install --python "$VL/dojo/client/bin/python" -r requirements/robodojo-client.txt
```

**可选加速。** 在新建的桌面客户端环境中可额外安装 `isal==1.8.0`，加速无损 PNG 编码。设置 `V05_DOJO_PY="$VL/dojo/client/bin/python"` 可显式选择它。

## 六个固定任务

按环境选择任务名和语音。回放读取仓库中的真实记录，`demo` 会调用模型，可能产生费用。早餐演示可直接回放。

| 环境 | 任务与语音 | 场景参数 |
| --- | --- | --- |
| LIBERO-PRO · MuJoCo | `juice` 橙汁优先、`milk` 牛奶优先，均为中文 | `libero` |
| RoboTwin 2.0 · SAPIEN | `redirect` 持物改向，中文 · `team` 双臂分工，英文 | `twin` |
| RoboDojo · Isaac Sim | `car` 放回车，中文 · `shampoo` 放回瓶子，英文 | `dojo` |

### 预检与启动

以下示例选持物改向。`doctor` 核对客户端、中文语音模型和依赖，默认检查 Codex 命令是否存在，不验证账户，不连接服务。`check` 核对所选录音与登记的 PCM 摘要，并在 CPU 上识别每句语音。两者都不计入运行次数。

```bash
key=redirect
scene=twin
./run.sh budget
./run.sh doctor "$scene"
./run.sh check "$key"
```

**默认模型。** 需要已登录、有权使用 `gpt-6.3-astra` 的 Codex CLI。两个临时只读会话可以接收观测和已识别的对话。使用前确认这些内容可以发送给所选服务。选择下面两种模型入口之一，只有准备好后再启动。RoboDojo 需先按下文启动单次 worker。

```bash
./run.sh demo "$key"
```

**兼容视觉 API。** 在预检时加 `--external` 可跳过 Codex 查找。将 `VISION_MODEL` 设为服务实际提供的视觉模型 ID。可选密钥从环境变量 `STREAMRUA_API_KEY` 读取，勿写入命令或日志。以下为另一种启动方式，与上面的命令共用同一名额。

```bash
./run.sh doctor "$scene" --external
./run.sh demo "$key" --api-base http://127.0.0.1:8000/v1 --model "${VISION_MODEL:?}"
```

`--api-base` 使用带 `/v1` 的基址，远端要求 HTTPS。[客户端](../../streamrua/v05/chat.py)发送 `POST /v1/chat/completions`，包含显式历史、文本和 PNG 数据 URL，设置 `stream=true`，读取 SSE 的 `choices[0].delta.content` 直到 `[DONE]`。模型需遵守[动作协议](../../streamrua/v05/steering.py)。本地测试覆盖协议与中断，不保证任意视觉模型能完成任务。

### RoboDojo 独立工作进程

使用[原生安装说明](../../RUNTIME.zh-CN.md#robodojo)准备 RoboDojo、布局、材质及 Isaac Sim 5.1。在独立的 Kit 环境中仅暴露同一张独占空闲 RTX 卡给 CUDA、Vulkan 和 NVML，持续检查进程归属。客户端的 `CUDA_VISIBLE_DEVICES=""` 仅用于 CPU 进程。将下方三个外部路径设为真实只读安装。用新建的私有目录，在仓库根目录用 Kit 解释器启动。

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

出现 `READY RoboDojo v5` 后，在 CPU 客户端终端中把 `STREAMRUA_V05_ISAAC_SOCKET` 导出为上面打印的路径，选择 `scene=dojo` 和 `key=car` 或 `key=shampoo`，按上节启动一次。两个进程需可访问同一个套接字。断开后工作进程自动退出。`--gallery` 只选择展示机位，模型仍使用头部 RGB-D。

### Fast-RUA 本地服务

原生 Fast-RUA 的 Python 工具与 SAM 3 参见[部署指南](../../RUNTIME.zh-CN.md#模型服务与接口)。以下示例需要已获分配的空闲 GPU 和模型下载权限，先确认本地没有可复用的权重。

```bash
./run.sh models available
./run.sh setup vllm
./run.sh models download 4b
./run.sh guard --gpus "${GPU:?}" --idle 60 serve \
  --engine vllm --model 4b --gpus "$GPU" --tp 1 --port 8124
```

在 `http://127.0.0.1:8124` 下用 `GET /health` 和 `GET /v1/models` 查询服务，再使用 `POST /v1/chat/completions`。设置 `X-StreamRUA-Session` 和递增的 `X-StreamRUA-Version`，可用同一对请求头向 `POST /v1/streamrua/interrupt` 发送中断。原生 Python 工具与本次逐行动作协议不同，不能据此推断 v0.5 的模型兼容性。

## 审计与导出

以下只读取已有完整回合，沿用启动时的 `key` 和 `scene`。保留登记票据、音频、模型原始输出、关节轨迹、物理记录及 `receipts.json`。公开播放器只含可移植的子集。`audit` 需要对应仿真客户端和语音环境，不启动新回合。

```bash
run="$V05_REGISTRY/showcase/$key"
out="$(mktemp -d)"
./run.sh audit "$scene" "$run" > "$out/audit.json"
```

任务未通过时，`audit` 会将 `success: false` 和失败条件写入报告，再以状态码 1 退出。先查看报告中的 `score.checks`。证据不完整或损坏时应先核查原始记录。

从已有状态导出原速影片需要充足的临时空间、`./run.sh setup sim` 的媒体依赖、FFmpeg 7 和 DejaVu Sans Mono。RoboDojo 直接读取原生帧。输出子目录必须不存在。

```bash
MEDIA_PY="$STREAMRUA_HOME/sim/bin/python"
(
  source "tools/v05/$scene/env.sh"
  "$V05_SIM_PY" -B -m tools.v05.gallery_frames "$run" "$out/frames" --workers 2
)
"$MEDIA_PY" -B -m tools.v05.gallery_movie \
  "$run" "$out/frames" "$out/audit.json" "$out/export"
```

## 离线回归

前三行只需 Python 标准库。最后两行需要媒体环境中的 FontTools 和 pytest。接口测试使用本机临时 SSE 服务，无需 GPU、模型或 API 密钥。

```bash
./run.sh verify
python3 -B -m tools.v05.paired --check
python3 -B -m unittest discover -s tests -p test_release.py
"$STREAMRUA_HOME/sim/bin/python" -B -m tools.v05.figures --check
"$STREAMRUA_HOME/sim/bin/python" -B -m pytest -p no:cacheprovider -q tests/test_v05_pipeline.py
```
