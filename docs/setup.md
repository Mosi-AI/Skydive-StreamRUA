# 环境配置

[返回仓库](../README.md) · [Jev 安装与复用](#jev-server) · [Astra 与 Luna](#remote-models) · [运行示例](#run-options) · [离线回放](#replay) · [第三方声明](../THIRD_PARTY.md)

在仓库根目录使用 [`run.sh`](../run.sh)。按下表选择要安装的组件。只想看演示时，可直接[下载离线播放包](https://github.com/Mosi-AI/Skydive-StreamRUA/archive/refs/heads/gh-pages.zip)，解压后打开 `index.html`。

| 要做的工作 | 所需环境 |
| --- | --- |
| 跑主机单测、整理已有报告与成片 | Python 3.11 开发环境。剪辑和视频核验另需 FFmpeg、ffprobe |
| 单独部署、验证 Jev | NVIDIA GPU、独立 Python 3.12 环境和本地模型文件。客户端测试另需主机开发环境。无需 Codex 或仿真器 |
| `release check` | 开发环境与本地语音包。只核对输入音频及识别结果，无法验证 Jev、远程模型、仿真或 GPU |
| `release score` | 已封存的原始记录。L1/L2、T1/T2 由入口切换到各自的平台解释器。D1/D2 直接用开发环境，无需启动 Kit |
| `release render` | 原始记录、对应平台及资产、视频工具。D1/D2 需 RTX 和 Kit。按已记录姿态重拍，不请求模型 |
| `release run` | 本地语音包、对应平台、Jev 服务及有权调用 Astra 和 Luna 的 Codex CLI。语音预检通过后会先登记再连接环境，之后的启动失败也保留 |

## 全新安装

参考平台为 Ubuntu 22.04 x86-64。准备 Bash、Git、uv、wget、tar、bzip2、unzip、dpkg-deb 和编译工具。以下步骤按需执行，安装器会访问上游软件源。主机依赖见 [requirements/dev.txt](../requirements/dev.txt)。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements/dev.txt
source .venv/bin/activate
```

在新终端重新激活 `.venv`。主机命令使用 `PATH` 中的 `python3`，`run.sh` 会禁用用户级 Python 包。开发依赖包含 NumPy、SciPy、Pillow、无界面版 OpenCV、PyAV、PyYAML 和 pytest。仿真、语音和 Jev 各有独立的 Python 环境，按需准备。只运行主机测试时可跳过下面的安装。

## 复用已有安装

`STREAMRUA_HOME` 默认为本仓库的 `.local`。复用时传入已有安装的绝对路径，也可将真实路径写入本地 `.local/runtime-root` 的第一行，环境变量优先。`setup` 忽略该文件，但会使用显式设置的环境变量。Jev 使用单独的 `V05_JEV_HOME`。请先核对安装目标，避免向共享环境写入。

| 变量 | 默认位置或用途 |
| --- | --- |
| `VL` | 本仓库的 `.local/v05`，存放可再生成的缓存 |
| `V05_REGISTRY` | 仓库旁的 `../runs`，可显式指定仓库外的绝对路径。同级检出默认共用登记簿 |
| `V05_LIBERO_HOME` | 新装默认 `$STREAMRUA_HOME/libero`，包含 `sim/bin/python`、`upstream/harness/src/` 和 `pro/assets/` |
| `STREAMRUA_MESA` | 含 `usr/lib/x86_64-linux-gnu/libOSMesa.so` 的目录，优先使用已有的 `$V05_LIBERO_HOME/mesa`，否则使用 `$STREAMRUA_HOME/mesa` |
| `ROBOTWIN_HOME` | 新装默认 `$STREAMRUA_HOME/robotwin`，含上游源码、资产、`venv/` 和 `lvp/` |

运行时亦可从 `$VL/libero/runtime-root` 和 `$VL/twin/runtime-root` 读取对应平台的安装路径。原始回合置于 `$V05_REGISTRY/release/<case>/attempt-NNN`，导出报告、画面和视频另选仓库与原始回合之外的新路径，例如 `../runs/exports/` 下的独立目录。

## CPU 语音环境

```bash
./run.sh setup speech
./run.sh setup tts
./run.sh release check
```

[语音识别安装器](../tools/setup_voice.sh)准备 Python 3.10、[sherpa-onnx](../requirements/voice.txt) 和中英文 Zipformer。[语音合成安装器](../tools/setup.sh)下载中文 VITS 权重，合成与识别共用解释器。六例使用中文，输入为 16 kHz、单声道、16 位 PCM。也可用 `./run.sh release check d1` 单独检查一例。

| 变量 | 默认位置 |
| --- | --- |
| `STREAMRUA_ASR_PY` | `$STREAMRUA_HOME/voice/bin/python` |
| `STREAMRUA_ASR_DIR` | `$STREAMRUA_HOME/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30` |
| `STREAMRUA_ASR_EN_DIR` | `$STREAMRUA_HOME/asr/en` |
| `STREAMRUA_TTS_DIR` | `$VL/vits-zh-hf-fanchen-C` |

两种 Zipformer 目录均需 `encoder.int8.onnx`、`decoder.onnx`、`joiner.int8.onnx` 和 `tokens.txt`。VITS 目录需 `vits-zh-hf-fanchen-C.onnx`、`tokens.txt` 和 `lexicon.txt`。[六例输入](../streamrua/v05/release/cases.py)中的 L1 复用两段[固定录音](../assets/speech/manifest.json)，中间的问句及其他五例的输入由 VITS 生成。机器人发言独立录音，无需扬声器。

`juice`、`milk` 只需中文 Zipformer。`team` 和 `shampoo` 使用英文 ASR，可用 `./run.sh check team` 或 `./run.sh check shampoo` 核对。八轮早餐另需 SenseVoice 2024-07-17，将获准使用的 `model.int8.onnx`、`tokens.txt` 放入 `$VL/breakfast-asr/`。`handoff` 的可选扬声器播放使用 SDL2。

## LIBERO 和 RoboTwin

[doctor](../tools/v05/doctor.py) 检查本地包、语音和部分场景文件。默认还检查 `codex` 是否在 `PATH`，不验证登录或请求模型。仅检查本地依赖时可加 `--external`。

<a id="libero"></a>

### L1、L2 · LIBERO

```bash
./run.sh setup mesa
./run.sh setup libero
./run.sh doctor libero --external
./run.sh check juice
```

[安装器](../tools/setup_libero.sh)要求 LIBERO 目标目录尚不存在。它检出固定版本的 Fast-RUA harness，用 Python 3.11.18 创建仿真环境并安装[补充依赖](../requirements/libero.txt)。[运行入口](../tools/v05/libero/env.sh)默认用 OSMesa 在 CPU 离屏绘制。为 `release render` 设置 `MUJOCO_EGL_DEVICE_ID` 可选择支持 EGL 的 GPU。

两种交互布局使用同一 [Panda 传感适配器](../streamrua/v05/libero/proprioception.py)。掌壳和连杆制动需要接触法线、压力与机器人接触点速度。4 mm/s 的门限针对 20 Hz 控制配置，移植到新设备时须重新验证采样频率、单位、法线方向及允许接触的工作面。可在主机运行 `./run.sh test -k 'contact_guard or contact_velocity or panda_brakes'` 先检查测量与制动契约。

<a id="robotwin"></a>

### T1、T2 · RoboTwin

```bash
./run.sh setup robotwin
./run.sh doctor twin --external
```

[安装器](../tools/setup_robotwin.sh)使用独立的 [Python 3.10、SAPIEN 和 CPU PyTorch](../requirements/robotwin.txt)，通过 [Mesa lavapipe](../requirements/robotwin-vulkan.txt) 在 CPU 上运行 Vulkan。安装时会下载 Panda 资产，并通过 [HTTP 分段请求](../tools/v05/twin/assets.py)读取物体包，代理需保留 `206 Partial Content` 与 `Content-Range`。

[关节力与力矩读取模块](../tools/v05/twin/wrench.cpp)需支持 C++17 的 g++（可设 `CXX`）、Python 3.10 与 Eigen3 开发头文件。缺少头文件时，脚本用 `apt-get download` 获取 `libpython3.10-dev` 和 `libeigen3-dev` 并解包到安装目录。复用环境还需核对 `_streamrua_wrench.so` 与本机 SAPIEN、PyTorch 的二进制接口，以及上游目录 `$ROBOTWIN_SOURCE/assets/.streamrua-objects.json` 对应的物体文件。[环境脚本](../tools/robotwin_env.sh)根据固定版本设置 `ROBOTWIN_SOURCE`。`doctor twin` 只检查部分依赖与 Panda 资产。

## RoboDojo

### D1、D2 · 原生 X5

`release run` 和 `release render` 由主机 Python 通过[私有套接字对](../streamrua/v05/dojo/native_session.py)为每次调用启动一个 [Kit 子进程](../tools/v05/dojo/native.py)。无需预先启动常驻 worker。`release score` 直接读取封存的[物理采样](../streamrua/v05/dojo/measure.py)。[CPU 与 USD 依赖](../requirements/robodojo.txt)及[旧客户端依赖](../requirements/robodojo-client.txt)均不包含 Isaac Sim 或上游资产。

| 变量 | 位置和要求 |
| --- | --- |
| `STREAMRUA_DOJO_ROOT` | 默认 `../RoboDojo/src`，指向[上游源码](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e)中同时含 `env/`、`env_cfg/`、`task/RoboDojo/`、`src/eval_client/`、`XPolicyLab/` 和 `Assets/` 的目录 |
| `STREAMRUA_DOJO_ACTIVATE` | 默认在源码根目录的上一级查找 `activate.sh`。自行准备能在临时目录由 Bash `source` 的脚本，使 `python` 可加载 Isaac Sim 5.1、Kit、Isaac Lab 的 `AppLauncher`、CUDA 版 PyTorch、OmegaConf 及上游依赖 |
| `STREAMRUA_DOJO_GPU` | 默认 `0`。指定空闲 RTX 卡，核对 CUDA 与 Vulkan 使用同一设备编号。主机客户端和语音保持在 CPU。D1/D2 离线重拍只支持 `--jobs 1` |
| `STREAMRUA_DOJO_CACHE` | 默认本仓库的 `.local/v05/dojo`，独立于 `VL`。`kit/` 用于 Kit 缓存，`materials/` 存放校验过的材质 |

先按上游要求在独立环境中准备 Kit 扩展、机器人与场景资产。子进程关闭扩展注册表。运行前检查 `env_cfg/arx_x5.yml`、`Assets/Robots/x5/`、`Assets/Object/RoboDojo/` 及其依赖。两份布局 `push_T_35.json`、`play_Xylophone_0.json` 位于 `Assets/Eval_Layout/RoboDojo/arx_x5/0/`，启动时比对[登记的 SHA-256](../streamrua/v05/dojo/release.py)。

在可访问上游材质源的环境单独执行以下命令。[材质工具](../tools/v05/dojo/materials.py)只获取相机支架引用的九个材质与纹理文件，按 SHA-256 校验。离线机器使用同一缓存目录结构，文件缺失或被改动时启动会失败。

```bash
python3 -B -m tools.v05.dojo.materials
```

### `car`、`shampoo` · 独立 worker

这两个 `demo` 使用 `V05_DOJO_PY` 指向的 CPU 客户端，默认 `$VL/dojo/client/bin/python`。使用默认 `VL` 时可按下列步骤准备。`doctor dojo` 只检查客户端，无论结果如何都无法确认 D1/D2 的原生环境就绪。

```bash
uv venv --python 3.10 .local/v05/dojo/client
uv pip install --python .local/v05/dojo/client/bin/python -r requirements/robodojo-client.txt
./run.sh doctor dojo --external
```

在已准备好的 Kit 环境中查看 [worker 入口](../tools/v05/dojo/worker.py) 的 `--help`。这两个任务使用 `--run --gallery`，另需 `--repo-root`、`--experience`、`--portable-root`、`--material-cache` 和 `--socket`。选择权限为 0700 的新目录放置一次性套接字。收到 `READY RoboDojo v5` 后，将客户端的 `STREAMRUA_V05_ISAAC_SOCKET` 指向该套接字。

## 模型服务

<a id="jev-server"></a>

### 部署本地 Jev

Jev 是本地语义决策模块。参考后端是 [InternLM 的 Sage-Decision-1.5-27B](https://huggingface.co/internlm/Sage-Decision-1.5-27B)，使用模型目录中的 `DecisionEngine` 一次回答多个选择题。[安装脚本](../tools/setup_jev.sh)、[HTTP 服务](../tools/v05/jev_server.py)和[运行时客户端](../streamrua/v05/runtime/jev.py)都在本仓库。模型、上游推理代码、凭证和临时图片存放在仓库外。

| 已有条件 | 从哪里开始 |
| --- | --- |
| 还没有模型和服务 | 执行下面的安装、启动和验证三步 |
| 已有同版模型目录 | 将 `V05_JEV_HOME` 设为包含 `model/` 的目录。安装器会检查现有文件，缺少的环境可以单独安装 |
| 已有兼容的本机服务 | 跳过安装和启动。让客户端使用同一端口、密钥与图片目录，直接验证 |

#### 1. 安装模型和独立环境

参考部署使用 Linux x86-64 和一张支持 BF16 的 NVIDIA GPU。15 个权重分片合计约 54.7 GB，实测独立 Python 环境约 7 GiB，下载缓存另计。单卡测试时服务进程及 CUDA 上下文合计占用约 52 GiB 显存，图像和上下文长度会影响峰值。请留出余量。RoboDojo 的 Kit 还需显存，双卡机器可用 `CUDA_VISIBLE_DEVICES=0` 运行 Jev，在另一个终端给仿真设置 `STREAMRUA_DOJO_GPU=1`。

在仓库根目录执行。首次安装需要网络和 [uv](https://docs.astral.sh/uv/)（实测 0.10.12），安装过程不启动推理或登记实验。默认目录空间不足时，将第一行改为仓库外的绝对路径。可用 `UV_CACHE_DIR` 和 `HF_HOME` 分别指定依赖和模型缓存目录。

```bash
export V05_JEV_HOME="$(dirname "$PWD")/sage-decision-27b"
export V05_JEV_PORT=18527
./run.sh setup jev
```

- **模型版本**固定为 [`455842e3e4e7`](https://huggingface.co/internlm/Sage-Decision-1.5-27B/tree/455842e3e4e728536369920554037de8e3df6936)。安装器在 `V05_JEV_HOME` 内分阶段下载，检查通过才将下载目录改名为 `model/`。下载中断可再次运行 `./run.sh setup jev`。已有的 `model/` 会原样保留。
- **文件检查**在安装和启动时执行，覆盖上游可执行代码 `inference.py` 和权重索引的 SHA-256、必要配置文件、分片是否齐全及总大小。这些检查不会逐字节复核所有权重。复制已有模型时请使用受信任的来源。
- **独立解释器**默认使用 `$V05_JEV_HOME/.venv/bin/python`。新装使用 Python 3.12 和[固定依赖](../requirements/jev.txt)，包括 PyTorch 2.10.0、torchvision 0.25.0、Transformers 5.14.1。已有可用解释器时，可将 `V05_JEV_PY` 设为其绝对路径。安装器不会往用户提供的环境里写入软件包。
- **网络受限**时，可在有网络的机器准备同一版本的完整模型目录，再将目录复制到目标机的 `$V05_JEV_HOME/model/`。目标机可通过 `V05_JEV_PY` 复用已有依赖。启动服务只读取本地模型。

#### 2. 启动本机服务

```bash
CUDA_VISIBLE_DEVICES=0 ./run.sh jev
```

进程在前台运行，按 `Ctrl+C` 停止。服务先占用回环端口，再加载一份 BF16 权重，完成一次独立的视觉预热后输出 `ready`。只需启动一次，可供多轮实验复用。它通过本机 HTTP 接收 JSON，按顺序执行请求。推理入口按 8192 个输入 token 和 `max_pixels=1048576` 配置。

| 位置 | 用途 |
| --- | --- |
| `$V05_JEV_HOME/model/` | 上游模型、分词器、图像处理器、`inference.py` 及许可 |
| `$V05_JEV_HOME/.venv/` | Jev 的 Python 环境，与项目根目录下的主机 `.venv` 分开 |
| `$V05_JEV_HOME/api.key` | 服务首次启动时生成的 Bearer 令牌，新文件权限为 `0600`。已有密钥原样保留 |
| `$V05_JEV_HOME/images/` | 客户端可写、服务端可读的私有共享目录。每次调用完成后清理对应图片 |

#### 3. 检查连接与实际推理

在另一个终端进入仓库根目录。使用自定义目录或端口时，两个终端的 `V05_JEV_HOME` 和 `V05_JEV_PORT` 要一致。默认值如下。

```bash
source .venv/bin/activate
export V05_JEV_HOME="$(dirname "$PWD")/sage-decision-27b"
export V05_JEV_PORT=18527
curl --noproxy '*' -fsS "http://127.0.0.1:$V05_JEV_PORT/health"
V05_TEST_JEV=1 ./run.sh test -k live_jev_protocol -s
```

健康检查返回 `{"model":"Sage-Decision-1.5-27B","ready":true}`。客户端测试提交一张红色色卡和一条暂停请求，检查是否分别返回 `R` 和 `HOLD`，验证概率分布，并打印两次耗时。这两个样本只用于部署自检。无 GPU 时可用 `./run.sh test -k test_v05_jev_server` 测试本机 HTTP 服务与替身引擎。

| 现象 | 检查方法 |
| --- | --- |
| 端口已被占用 | 先查 `/health`。已有兼容服务可沿用。要并行启动时为新服务单独指定目录、端口与 GPU |
| 启动时提示 `BF16-capable GPU` | 用 `nvidia-smi` 核对设备和驱动，检查 `CUDA_VISIBLE_DEVICES` 以及独立解释器中的 PyTorch 是否支持 CUDA。服务会在加载权重前检查 GPU |
| `401` 或图片路径错误 | 核对客户端与服务端的共享目录、文件权限和密钥。请求引用 `images/` 内的相对文件名，不接受外部 URL |
| 缺少模型文件或版本不符 | 检查 `model/` 下的上游快照是否完整。不要把旧文件和新分片混放，可在新的仓库外目录重装 |
| 文本可用，图像超时 | 检查 GPU 占用、驱动及 PyTorch 与 torchvision 的组合。建议使用 [Jev 依赖清单](../requirements/jev.txt) 中的版本，单独执行上面的视觉自检 |
| 本机 Jev 正常，正式运行仍失败 | 分开检查语音、仿真环境和远程模型授权。`release check` 与 `/health` 均不会测试远程模型 |

### 本地 Jev 服务契约

复用其他后端时，可实现下列服务契约，也可以在通用运行时直接替换 [Arbiter](../streamrua/v05/runtime/jev.py) 的提供者。六例的 `release run` 使用本机服务，不会自动安装或启动服务。

客户端以 UTF-8 JSON 向 `http://127.0.0.1:18527/predict` 发送 `POST`，端口由 `V05_JEV_PORT` 覆盖。请求头为 `Content-Type: application/json` 和 Bearer 认证。`state` 为字符串，`questions` 可同时包含多个命名选择题。以下示意仅说明字段形状。

```json
{"state":"…","questions":{"q":{"type":"choice","instructions":"…","criteria":{"A":"…","B":"…"}}}}
```

有视觉输入时，顶层 `images` 是相对共享 `images/` 目录的 PNG 或 JPEG 路径列表。仓库提供的服务每次最多接收 4 张图，JSON 请求体上限为 1 MiB。服务端应在返回前读取图片，客户端会清除临时目录。HTTP 200 响应按题名给出结果。

```json
{"answers":{"q":{"decision":"A","probabilities":{"A":0.8,"B":0.2}}}}
```

每题的概率键须与其 `criteria` 完全相同，取值在 0 到 1 之间，总和与 1 的绝对误差不超过 0.005，`decision` 对应最高概率。题名和选项随请求变化，包括意图、指代边界、路由、视觉巡检和[回答核验](../streamrua/v05/runtime/dialogue.py)。包含 `intent` 的请求套接字超时为 3 秒，其他为 1.65 秒，客户端最多读取 131072 字节。

<a id="remote-models"></a>

### 规划、监督与发言

按 [Codex CLI 安装说明](https://github.com/openai/codex)准备客户端并登录。在准备运行示例的终端检查本机命令、登录状态和 `app-server` 的 `--stdio` 支持。

```bash
command -v codex
codex login status
codex app-server --help
```

这些命令不能确认账号是否有权使用示例指定的模型 ID。只有具备对应授权时再执行 `release run`。仅部署和测试本地 Jev 可跳过此节。

[示例运行入口](../streamrua/v05/release/run.py)通过已授权的 `codex app-server --stdio` 调用视觉模型。Astra（`gpt-6.3-astra`）负责规划与最终裁决。Luna（`gpt-6-luna`，推理档位 `none`）使用独立会话进行复核和异步回答。发言须通过证据核验，允许用户打断。未通过核验时保持沉默。

`demo milk` 等固定任务也可用 `--api-base` 和 `--model` 指定支持流式视觉的 Chat Completions 服务，通过 `STREAMRUA_API_KEY` 提供密钥。这两个选项仅适用于支持该后端的 `demo` 入口。

<a id="run-options"></a>

## 运行示例

选择[六个示例](../README.md#仿真演示)中的一个，准备对应平台、本地语音、Jev 和远程模型。以下命令只检查 L1 的语音输入并列出可用选项，不会启动仿真。

```bash
./run.sh release check l1
./run.sh release run --help
```

> [!WARNING]
> `release run`、`demo` 和 `run` 会登记运行记录，可能向远程模型发送仿真画面、用户指令文本与执行上下文并产生费用。请在确认权限和预算后执行。

运行 `./run.sh release run l1` 即可启动一次 LIBERO 示例。其他编号为 `l2`、`t1`、`t2`、`d1`、`d2`。在编号后追加可选参数。

| 选项 | 作用 |
| --- | --- |
| `--duration` | 预热后的运行时限，默认 480 秒 |
| `--planner-effort` | Astra 规划和裁决的推理档位，默认 `low`，也可用 `medium` 或 `high` |
| `--monitor` | `active` 允许监督器提请复核。`shadow` 只观察和记录，仍有调用开销。`off` 关闭持续监督，保留意图判断、发言核验与独立回答 |
| `--standard-luna` | 关闭两路 Luna 默认请求的 `priority` 服务 |
| `--planner`、`--reviews`、`--patrols`、`--repairs`、`--replies` | 分别限制规划、复核、远程巡检、修正和回答次数。未指定的项默认不限次数 |

每次执行单独写入 `$V05_REGISTRY/release/<case>/attempt-NNN/`，默认在仓库旁的 `../runs/` 下。`ticket.json` 保存配置，`events.jsonl` 和 `states.jsonl` 分别保存事件与物理采样。启动失败时记录可能不完整。独立评分需单独执行。

<a id="replay"></a>

## 离线评分和重新渲染

将 `TAKE` 设为自己已封存的 L1 原始目录的绝对路径。准备好对应平台、资产与 FFmpeg 后，可按下例重新评分并从广角机位导出视频。两条命令都不调用模型。下载的播放包只用于观看，重新渲染需要原始物理采样。

```bash
export V05_REGISTRY="${V05_REGISTRY:-$PWD/../runs}"
take="${TAKE:?Set TAKE to an existing l1 attempt directory}"
mkdir -p "$V05_REGISTRY/exports"
out=$(mktemp -d "$V05_REGISTRY/exports/replay.XXXXXXXX")
./run.sh release score l1 "$take" --output "$out/report.json"
./run.sh release render l1 "$take" --view wide --output "$out/wide.mov"
```

### 测试与视频导出

`./run.sh test` 使用主机环境。`./run.sh test libero -rs` 和 `./run.sh test twin -rs` 使用对应平台的解释器，需在其中安装 pytest。设置 `V05_LIVE_VIEW_ARCHIVE` 可测试 LIBERO 相机复原，设置 `STREAMRUA_TWIN_GALLERY` 可复核 RoboTwin 录制数据。依赖本地资产的测试会按可用条件启用。

[原生机位母版](../streamrua/v05/release/media.py)使用 1920×1080、30 fps、BT.709 和 H.264 4:4:4。[剪辑与转码](../tools/v05/edition.py)需要开发环境中的 PyAV 和系统 `PATH` 上的 `ffmpeg`、`ffprobe`，FFmpeg 需支持 `libx264` 和 AAC。[发布视频](../tools/v05/encode.py)使用 4:2:0 和 48 kHz AAC。`FFMPEG_EXE` 可以指定母版编码器，后期工具仍直接查找系统命令。[展映页](../tools/v05/screening.py)可选安装 `fonttools` 生成 WOFF 子集，缺少时嵌入随附 TTF。

[逐帧导出](../tools/v05/gallery_frames.py)和[已有回合视频](../tools/v05/gallery_movie.py)工具分别使用仿真环境和含 PyAV、FFmpeg、DejaVu Sans Mono 的开发环境。系统等宽字体路径可用 `V05_MONO` 指定。所有导出均放在原始回合之外。
