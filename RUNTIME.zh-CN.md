# 中文运行指南

[中文首页](README.md) · [English guide](RUNTIME.md) · [串行对比](COMPARISON.zh-CN.md) · [核验范围](docs/v04/validation.zh.md)

## 选择运行方式

| 目标 | 需要的环境 | 入口 |
| --- | --- | --- |
| 看六个回合、查动作和轨迹 | Python 3.10+、Bash、支持 H.264 和 AAC 的浏览器 | `./run.sh preview 8127` |
| 验证本分支的影片、模型命令和统计 | Python 3.10+，无需 GPU 和网络 | `./run.sh verify` |
| 在桌面场景里直接和机器人说话 | 本地语音识别、对应仿真环境、可用的模型 | `./run.sh v04 live robotwin --lang zh --context steer` |
| 用同一段录音比较执行模式 | 语音、仿真和固定的模型配置 | [RoboTwin 配对命令](#robotwin) |

回放页面默认中文，英文入口为 `http://127.0.0.1:8127/?lang=en`。预览服务只监听本机回环地址。如果代码跑在远端服务器上，请将远端的 8127 端口转发到本地。浏览器控制台与回放页面分别运行，控制台地址以 `live` 的终端输出为准。

## 安装与语音

下面的仿真流程面向 Ubuntu 22.04 x86-64。准备 Bash、Git、Python 3.10、`uv`、`wget`、`tar`、`unzip`、`dpkg-deb` 及构建工具。首次安装会获取外部依赖。请在本分支的新检出目录里操作，避免把安装位置指向正在运行的环境。播放与离线核验可跳过本节。

```bash
export STREAMRUA_HOME="$PWD/.local"
export STREAMRUA_RUNS="$PWD/runs"
./run.sh v04 --help
./run.sh v04 setup voice
./run.sh v04 voice-check --lang both
```

`voice-check` 以原采样时钟重放中英文语音，运行流式识别后再对照文字清单。麦克风与录音测试使用相同的识别器。语音输入为 16 kHz、16 位单声道 PCM，每包 40 毫秒。浏览器收音需要安全上下文和麦克风权限，建议先用本机回环地址测试。

`run` 按场景播放准备好的录音，`live` 接受麦克风或文字。RoboTwin 和 RoboDojo 默认使用已登录的 Codex CLI，需要账户可以访问 `gpt-6.3-astra`。也可以使用[外部视觉模型](#外部视觉模型)。服务端会收到模型输入中的文字和画面，使用前请核实访问权限与计费方式。

## LIBERO

本地运行 Fast-RUA 需要模型权重、已获授权的 SAM 3 权重和空闲的 NVIDIA GPU。Python 工具沙箱依赖 Linux 的 Landlock 和 seccomp。模型、识别器与 MuJoCo 仿真分别运行。安装脚本固定了 Fast-RUA 与 SAM 3 的源码版本。

先把 `GPU` 设为获分配的空闲物理设备编号，把示例中的权重路径改为本机实际路径。`--sam3-device same` 表示分割与策略共用一张卡，需核对剩余显存。使用两张卡时，在 `--gpus` 列表中同时列出两张卡，并在 `--sam3-device` 中指定第二张卡。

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

这条命令按两种顺序运行连续对话。每回独立初始化，同一回合内保留已听到的对话和 Python 状态。`--no-memory` 关闭的是额外拼接此前 Python 单元的功能。`--require-speed` 和 `--require-pose` 启用严格参数检查。命令是新实验示例，历史影片采用的工具默认值详见[核验说明](docs/v04/validation.zh.md)。

模型可在多轮调用中使用 `robot.find()`、`robot.measure()`、`robot.look()`、`robot.goto()` 与 `robot.gripper()`。例如，橙汁回合首次调用时先测量物品与篮子，再要求查看带分割结果的相机图像。[查看模型原文和后续调用](docs/data/juice.json)

## RoboTwin

RoboTwin 2.0 使用 SAPIEN、PhysX 和 Mesa 软件 Vulkan。仿真由 CPU 运行，模型可使用外部推理服务。下面使用第 16 号种子的中文整句改口，各跑一次串行和流式配置。两次应分别保存完整回合。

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

流式组可使用 12 秒内已上传的历史图像及当前编码器数据，并允许更精简的数字表达。两组都在识别终稿时取消旧推理。主对照的全套实验在不同布局上平衡了执行顺序，以上单对命令无法单独复现总体降幅。

其他配对的布局、语言与方向见[计时表](docs/data/timings.csv)。当新目标为左侧时，两个命令都要加 `--reverse`。两边分别使用 `--mode serial` 与 `--mode stream`，固定 `--context session` 并取消两边的画面复用参数，可以检验在相同会话策略下改变执行方式的效果。

双臂任务要求模型明确选择操作臂。第三句会要求搬运第二个方块。

```bash
./run.sh v04 run robotwin --seed 1 --lang en --mode stream --context session --dual-arm --team --reverse
```

在实时控制台中，按住说话或开启连续收音。下列设置允许检测到插话时取消旧推理。若要等到语音识别结束再取消，可加 `--cancel-at final`。

```bash
./run.sh v04 live robotwin --lang zh --context steer --cancel-at onset
```

## RoboDojo

使用已授权的 Isaac Sim 5.1、匹配的 [RoboDojo 源码](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e)、离线场景资产和本地材质缓存。Kit 配置和运行目录应独立。请确认 CUDA 与 Vulkan 只看见分配给实验的空闲设备。

工作进程与客户端使用独立 Python 环境。`ISAAC_PY` 指向可启动 Isaac Sim 的 Python，`ROBODOJO_ROOT` 指向 RoboDojo，`KIT_COPY`、`KIT_ROOT` 和 `MATERIAL_CACHE` 分别指向配置、运行目录与已准备的材质缓存。设置两侧都能访问的短路径 `SHARED_ROOT`，然后在工作进程环境中运行。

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

当终端显示 `READY RoboDojo v4` 后，在另一个已配置 `STREAMRUA_HOME`、`STREAMRUA_RUNS` 和语音环境的终端中执行下面的命令。将套接字路径替换为上一段输出的真实路径。

```bash
export V04_DOJO_PY="$STREAMRUA_HOME/robodojo/venv/bin/python"
uv venv --python 3.10 "$STREAMRUA_HOME/robodojo/venv"
uv pip install --python "$V04_DOJO_PY" -r requirements/robodojo-client.txt
export STREAMRUA_V04_ISAAC_SOCKET=/absolute/path/to/bridge.sock
./run.sh v04 run dojo --lang zh --seed 1 --context session --carry --natural --clear-release
./run.sh v04 run dojo --lang en --seed 1 --context session --carry --natural --clear-release --reverse
```

两个客户端分别启动独立回合。单回合内的撤销、放回、重新观察和第二次抓取都在同一物理场景中完成。

## 模型服务与接口

本地推理网关只在回环地址提供服务。以下用 vLLM 和 Fast-RUA 4B 举例。`GPU` 为已分配的空闲物理卡号。`guard` 会先检查空闲状态，运行期间持续检查竞争进程，无法替代集群调度器的独占分配。

```bash
./run.sh v04 models available
./run.sh v04 setup vllm
./run.sh v04 models download 4b
./run.sh v04 guard --gpus "${GPU:?}" --idle 60 serve \
  --engine vllm --model 4b --gpus "$GPU" --tp 1 --port 8124
```

启动后，使用 `GET /health` 查看每个副本的状态、后端与缓存设置，使用 `GET /v1/models` 获取请求所需的模型 ID。可以为服务进程设置 `STREAMRUA_SERVE_KEY` 来启用 Bearer 鉴权。以下接口示例假设使用上面的本地 4B 服务、未启用鉴权，且请求方安装了 curl。

```bash
curl --fail --no-buffer http://127.0.0.1:8124/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-StreamRUA-Session: table-1' \
  -H 'X-StreamRUA-Version: 1' \
  -d '{"model":"4b","messages":[{"role":"user","content":"What observations do you need?"}],"stream":true,"max_tokens":96}'
```

在另一个终端中可中断这一版请求。中断端点不接收请求体，同一会话的下一次推理需要使用更大的正整数版本号。

```bash
curl --fail -X POST http://127.0.0.1:8124/v1/streamrua/interrupt \
  -H 'X-StreamRUA-Session: table-1' \
  -H 'X-StreamRUA-Version: 1'
```

网关只返回模型文本或工具数据。仿真客户端负责观察、验证和执行。版本号用于淘汰过期请求，完整对话仍由客户端提供。部分兼容服务未实现中断接口，不能假设它们具备相同能力。

| 设备分配示例 | 部署含义 |
| --- | --- |
| `--gpus 0 --tp 1` | 单卡、一个副本 |
| `--gpus 0,1 --tp 1` | 两卡、两个独立副本 |
| `--gpus 0,1 --tp 2` | 两卡、一个张量并行副本 |
| `--gpus 0,1,2,3 --tp 2` | 四卡、两个双卡张量并行副本 |

使用多卡时，`guard` 与 `serve` 的设备列表应一致。适配器支持 1、2、4 张卡，具体配置受后端、权重和显存约束。Transformers 只支持每个副本一张卡。以上是部署参数示例，多卡延迟需在目标设备上实测。

## 外部视觉模型

`--provider chat` 通过兼容 Chat Completions 的视觉服务生成指令。将 `STREAMRUA_BASE_URL` 设为以 `/v1` 结尾的地址，按服务方要求在本机环境中设置 `STREAMRUA_API_KEY` 与 `VISION_MODEL`。远端使用 HTTPS，回环地址可以使用 HTTP。密钥无需写进源码。

```bash
./run.sh v04 live robotwin --lang zh --provider chat --model "${VISION_MODEL:?}" \
  --mode stream --context explicit --keep-alive
```

`--provider responses` 使用 `OPENAI_API_KEY`，请求 Responses 接口。`--keep-alive` 适用于这两种 HTTP 适配器。`--context session` 和 `--context steer` 仅用于 Codex 会话。接口可用和模型成功完成物理任务需要分别验证。

## 测试与复核

以下命令只依赖 Python 标准库。发布检查覆盖受 Git 跟踪的链接、公开文件清单、七个 MP4 的摘要、六回模型输出与 114 条执行命令的对应关系，以及 12 组配对统计和置信区间。

```bash
python3 -B tools/check_release.py
python3 -B -m unittest discover -s tests -p test_release.py -v
```

新实验的输出会写入独立目录。将 `EPISODE` 设为完整的 RoboTwin 或 RoboDojo 回合目录，可以在安装了对应依赖的环境中运行以下命令。

```bash
./run.sh v04 audit --asr "$EPISODE"
./run.sh v04 metrics "$EPISODE"
```

完整复核需要语音、事件和控制记录。首页提供的 JSON 是便于阅读的摘录。更多范围说明见[核验与局限](docs/v04/validation.zh.md)。
