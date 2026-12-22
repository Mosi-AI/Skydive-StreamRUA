<div align="center">

# Skydive StreamRUA

**一个能在运动中听懂改口、保留手中物体状态并重新规划的具身智能框架。**

[演示](#仿真演示) · [模型与部署](#模型与部署) · [快速开始](#快速开始) · [工作原理](#流式控制原理) · [实验结果](#跨环境实验) · [接入新环境](#通用运行时) · [English](#english)

<a href="#观看完整主片"><img src="docs/demos/preview.webp" width="896" alt="用户改口要牛奶时，夹爪还握着橙汁。画面下方同步显示语音、模型请求和实测运动。"></a>

**[《改口与暂停》](#观看完整主片)**　·　12 秒无声预览　·　完整主片 1 分 52 秒

[六段仿真实录](#仿真演示)　·　[运行指南](docs/setup.md)　·　[实验记录与评分](docs/experiments.md#release-results)　·　[旧版完整演示](https://github.com/Mosi-AI/Skydive-StreamRUA/tree/e6d840f110b386af4427b116b31643435cd8d97b#仿真演示)

</div>

“等等，我想要牛奶。”这句话说出口时，夹爪已经把橙汁举到了篮子上方。**用户意图可以瞬间改变，物理状态必须延续。** StreamRUA 保留抓取、接触和已执行动作的记录，让机器人从此刻的状态继续规划。

LIBERO、RoboTwin 和 RoboDojo 共用一套[流式运行时](streamrua/v05/runtime/)。参考部署在本机运行语音和 Jev 决策服务，通过 Codex 调用 Astra 与 Luna。第一次了解项目，可以先[离线运行测试](#快速开始)，无需 GPU 和模型账号。

## 仿真演示

六段动图选自同一运行时版本的开发回合，每段约 8–9 秒。点击可放大，测量值来自完整回合的独立评分。[冻结验收](#跨环境实验)另行统计。

<table>
<tr><th width="33%">LIBERO · Panda</th><th width="33%">RoboTwin · 双 Panda</th><th width="33%">RoboDojo · 双 ARX X5</th></tr>
<tr>
  <td align="center" valign="top">
    <a href="docs/demos/l1-003.webp"><img src="docs/demos/l1-003.webp" width="100%" alt="持物时改拿牛奶"></a><br>
    <strong>持物时改拿牛奶</strong><br>
    目标横移 64 mm 后重新对准，牛奶入篮<br>
    <a href="docs/experiments.md#release-results">L1-003 · 核验记录</a>
  </td>
  <td align="center" valign="top">
    <a href="docs/demos/t1-004.webp"><img src="docs/demos/t1-004.webp" width="100%" alt="双臂端锅，暂停期间持续承重"></a><br>
    <strong>暂停期间，双臂持续承重</strong><br>
    保持 4.9 秒，锅漂移 1.54 mm<br>
    <a href="docs/experiments.md#release-results">T1-004 · 核验记录</a>
  </td>
  <td align="center" valign="top">
    <a href="docs/demos/d1-004.webp"><img src="docs/demos/d1-004.webp" width="100%" alt="外力扰动后对齐推块"></a><br>
    <strong>外力扰动后对齐推块</strong><br>
    最终位置误差 3.21 mm<br>
    <a href="docs/experiments.md#release-results">D1-004 · 核验记录</a>
  </td>
</tr>
<tr>
  <td align="center" valign="top">
    <a href="docs/demos/l2-005.webp"><img src="docs/demos/l2-005.webp" width="100%" alt="把抽屉恢复原样"></a><br>
    <strong>把抽屉恢复原样</strong><br>
    底层开度与初始值相差 0.32 mm<br>
    <a href="docs/experiments.md#release-results">L2-005 · 核验记录</a>
  </td>
  <td align="center" valign="top">
    <a href="docs/demos/t2-006.webp"><img src="docs/demos/t2-006.webp" width="100%" alt="把麦克风换到另一只手"></a><br>
    <strong>把麦克风换到另一只手</strong><br>
    双手共持后，右手单持，麦克风离桌 147 mm<br>
    <a href="docs/experiments.md#release-results">T2-006 · 核验记录</a>
  </td>
  <td align="center" valign="top">
    <a href="docs/demos/d2-003.webp"><img src="docs/demos/d2-003.webp" width="100%" alt="听到追加要求后复奏"></a><br>
    <strong>听到追加要求后复奏</strong><br>
    四次有效敲击，音序 1 → 3 → 2 → 1<br>
    <a href="docs/experiments.md#release-results">D2-003 · 核验记录</a>
  </td>
</tr>
</table>

### 观看完整主片

《改口与暂停》将两段独立的仿真实录原速接在一起，保留了模型等待、执行修正和语音打断。本仓库提供动图预览。1080p 有声主片和中英文字幕收录在单独分发的 `StreamRUA-Homepage.zip` 中，解压后打开 `process/process.mp4`。

- **00:15.6 · LIBERO**　用户改口要牛奶。机械臂先放回橙汁，随后牛奶移位，系统重新观察并修正抓取位置。
- **01:23.0 · RoboTwin**　用户要求暂停。双臂端着锅，在 01:24.5 停稳，听到“继续”后恢复运动。

时间按主片进度标注。主片采用冻结验收 **T1-005**，暂停指令打断了正在执行的动作，从首个有声样本到停稳约 1.53 秒。上方动图采用开发回合 **T1-004**，动作段先自然结束，测量的是暂停期间的持稳表现。

## 模型与部署

**Jev 是 StreamRUA 的本地决策模块。** 六个案例使用 InternLM 的 [Sage-Decision-1.5-27B](https://huggingface.co/internlm/Sage-Decision-1.5-27B) 作为 Jev 后端。它接收上下文、若干选择题和可选图像，返回每题的选择及概率分布。Astra 负责生成机器人动作，Luna 分别承担视觉复核和回答生成。

| 模块 | 参考部署 | 输入与职责 |
| --- | --- | --- |
| [语音识别](streamrua/v05/hearing.py) | 本机 CPU · sherpa-onnx 中文流式 Zipformer INT8 | 接收 16 kHz 音频。开口即可打断播音，定稿后交给 Jev |
| [Jev](streamrua/v05/runtime/jev.py) | 本机 GPU · `internlm/Sage-Decision-1.5-27B` · BF16 | 结合原话、指代、持物状态和执行历史判断意图，也参与视觉巡检、发言时机判断和回答核验 |
| [Astra](streamrua/v05/model.py) | 远程 · `gpt-6.3-astra` · 默认 `low` | 结合视觉与传感器反馈逐行规划。发生争议时根据新观测裁决，决定继续、修正或暂缓 |
| [Luna 视觉复核](streamrua/v05/runtime/monitor.py) | 远程 · `gpt-6-luna` · `none` | 独立查看不同时刻的画面，提出执行偏差或目标冲突的疑点 |
| [Luna 语音回答](streamrua/v05/runtime/dialogue.py) | 远程 · `gpt-6-luna` · `none` · 独立会话 | 依据真实进度决定是否发言及说什么。证据不足、状态改变或被打断时可保持沉默 |
| [语音合成](streamrua/v05/runtime/speech.py) | 本机 CPU · sherpa-onnx `vits-zh-hf-fanchen-C` | 把通过核验的回答合成为语音，六例按实际播放进度独立录音 |

**进程与数据流。** [控制线程](streamrua/v05/runtime/controller.py)独占设备，负责物理检查、执行和记录。Jev 通过本机 `127.0.0.1:18527/predict` 接收请求，图像用共享目录传递。[远程客户端](streamrua/bench/astra.py)通过 `codex app-server --stdio` 调用 Astra 与 Luna，会发送相关观测、用户指令和执行上下文。模型 ID 是本项目实验所用配置，实际访问取决于账号权限。两路 Luna 默认请求 `priority`，可用 `--standard-luna` 关闭。

**谁可以改变动作？** Jev 区分 `KEEP`、`APPEND`、`REPLACE` 和 `HOLD`，也能识别提问和需要澄清的输入。纯语义异常要由不同来源在连续观测中相互印证。监督器只有质疑权。Astra 在新观测上给出有效裁决后，无需等待 Luna 再次批准。物理保护始终独立生效。

[本地 Jev 服务](tools/v05/jev_server.py) · [上游 Intern-Decision](https://github.com/InternLM/Intern-Decision) · [部署与接口契约](docs/setup.md#jev-server) · [替换模型后端](#通用运行时)

## 快速开始

### 第一步 · 离线验证

在仓库根目录使用 Linux、Bash 和 [uv](https://docs.astral.sh/uv/)。主机环境使用 Python 3.11。安装依赖后，以下检查无需模型、GPU 或仿真器。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements/dev.txt
source .venv/bin/activate

./run.sh verify
./run.sh test -k 'test_v05_runtime or test_v05_jev_server'
./run.sh release --help
```

`verify` 核对固定录音，测试使用本地替身验证运行时和 Jev 通信。运行 `./run.sh test -rs` 可查看完整测试与跳过原因。若只想评估或重拍已有记录，可直接看[离线复算](#离线复算)。

### 第二步 · 在本机启动 Jev

已有兼容服务时直接做连通性检查。首次安装需要支持 BF16 的 NVIDIA GPU、匹配的驱动和足够的磁盘空间。权重约 **54.7 GB**，参考机加载后占用约 **52 GiB** 显存，推理还需余量。详见[资源、版本与已有环境复用](docs/setup.md#jev-server)。

**终端 A** 运行安装器和常驻服务。安装器把 Python 3.12 环境与固定版本的模型放在仓库旁的 `../sage-decision-27b/`。首次启动在该目录生成本机凭证，服务完成视觉预热后才开始接收请求。

```bash
./run.sh setup jev
CUDA_VISIBLE_DEVICES=0 ./run.sh jev
```

**终端 B** 在仓库根目录激活主机环境。第一条检查只查询就绪状态，第二条对本机模型做实际推理，不调用 Astra 或 Luna。

```bash
source .venv/bin/activate
curl --noproxy '*' -fsS "http://127.0.0.1:${V05_JEV_PORT:-18527}/health"
V05_TEST_JEV=1 ./run.sh test -k live_jev_protocol -s
```

两个终端应使用相同的 `V05_JEV_HOME` 和 `V05_JEV_PORT`。客户端从 `api.key` 读取凭证，在 `images/` 中临时传递视觉输入。服务代码随仓库维护，权重、密钥和图像留在仓库外。

### 第三步 · 准备仿真与远程模型

六个案例复用[本机语音环境](docs/setup.md#cpu-语音环境)。下列命令只安装语音依赖、逐条核对输入和显示参数，不启动仿真。

```bash
./run.sh setup speech
./run.sh setup tts
./run.sh release check
./run.sh release run --help
```

| 选择一个平台 | 案例 | 设备和准备工作 |
| --- | --- | --- |
| [LIBERO](docs/setup.md#libero) | `l1` · `l2` | MuJoCo、Panda、CPU 离屏渲染。依次安装 `mesa` 和 `libero` |
| [RoboTwin](docs/setup.md#robotwin) | `t1` · `t2` | SAPIEN、双 Panda、CPU Vulkan。使用 `./run.sh setup robotwin` |
| [RoboDojo](docs/setup.md#robodojo) | `d1` · `d2` | 双 ARX X5。另备 Isaac Sim 5.1、Isaac Lab、上游资产与 RTX 显卡 |

准备能访问上述模型的 [Codex CLI 环境](docs/setup.md#remote-models)。`release check` 只验证语音输入，无法确认远程模型权限或仿真资产是否就绪。

> [!WARNING]
> `release run`、`demo` 和 `run` 会登记正式尝试，可能产生费用并向远程服务发送数据。每条 `release run` 命令只运行一轮，失败也会留档。默认预热后限时 480 秒，模型调用次数不限。可用 `--planner`、`--reviews`、`--patrols`、`--repairs` 和 `--replies` 分别设上限。

就绪后，用 `./run.sh release run l1` 运行一次持物改口实验。原始记录保存在 `$V05_REGISTRY/release/l1/attempt-NNN/`，登记簿默认位于仓库旁的 `../runs/`。记录中的 `ticket.json` 保存实验配置，`events.jsonl` 和 `states.jsonl` 分别保存事件与逐步物理状态。

### 离线复算

<details>
<summary>从已有 L1 回合重新评分、换机位，不调用模型</summary>

按[环境配置](docs/setup.md)准备对应平台与 FFmpeg，将 `TAKE` 指向封存的 L1 原始目录。展示包只有成片和证据摘要，重新渲染还需要原生状态记录。

```bash
export V05_REGISTRY="${V05_REGISTRY:-$PWD/../runs}"
take="${TAKE:?Set TAKE to an existing l1 attempt directory}"
mkdir -p "$V05_REGISTRY/exports"
out=$(mktemp -d "$V05_REGISTRY/exports/replay.XXXXXXXX")
./run.sh release score l1 "$take" --output "$out/report.json"
./run.sh release render l1 "$take" --view wide --output "$out/wide.mov"
```

</details>

## 流式控制原理

三个平台都运行同一个控制循环。平台适配器把数值动作转换为机器人运动，返回带时间戳的传感器读数。任务版本可以更新，每只手的抓取来源、夹爪驱动、接触和释放历史随物理会话保留。

[![StreamRUA 流式控制原理。Jev 解释指令，Astra 逐行规划，控制线程校验并执行。传感器和执行历史更新物理记忆，供重新规划、监督与语音回答使用。](docs/streamrua-pipeline.svg)](docs/streamrua-pipeline.svg)

图中 A–D 对应下方四个环节。底部三条时间线来自同一段 [LIBERO 仿真实录](#仿真演示)（L1-003），从第一句语音开始计时。色条分别表示用户语音输入、Astra 请求到返回结束、控制器实际执行动作的区间。

**沿时间线看一次并行规划。** 40.9 秒，机械臂开始提起牛奶。41.2 秒，调度器通过 `NEXT` 请求下一段动作。约 45.0 秒，Astra 已返回后续动作，此时机械臂仍在搬运牛奶。45.8 秒，机械臂接着向篮内下降。[查看独立核验记录](docs/experiments.md#release-results)。

> “帮我把橙汁放进篮子里。” → “你拿到了吗？” → “等等，我想要牛奶。”

1. **边执行，边规划。** [Jev](streamrua/v05/runtime/jev.py) 结合用户原话和执行历史判断意图。Astra 根据画面与传感器读数逐行生成动作。第一条完整动作通过检查后就能启动，后续动作仍可继续生成。[调度器](streamrua/v05/pipeline.py) 可用 `NEXT` 在运动中提前请求下一段，或用 `OBSERVE` 等动作结束后再取景。
2. **改口时，先看手里有什么。** 进度提问不会替换任务。收到新要求后，系统判断应保留、追加、替换还是暂停计划（`KEEP`、`APPEND`、`REPLACE`、`HOLD`）。[物理记忆](streamrua/v05/runtime/physical.py) 仍保留橙汁的抓取位置和夹爪状态。控制线程在启动每条动作前重新检查，让机械臂能先放回橙汁，再去拿牛奶。
3. **目标移动时，重新观察。** [监督与恢复模块](streamrua/v05/runtime/recovery.py) 按实际执行的动作对齐深度、夹爪读数和视觉复核意见。若连续观测显示抓取点已偏移，控制线程可暂缓接近。Jev 与 Luna 可以提出疑点，Astra 根据新观测决定是否修正，执行后再核验。
4. **回答与运动并行。** 用户问“你拿到了吗？”时，[回答线程](streamrua/v05/runtime/dialogue.py) 依据已经发生的动作和接触反馈组织回答。播音前再次检查事实是否仍然成立。用户插话时，旧回答随即取消。

[运行时接口](#通用运行时) · [系统设计](docs/experiments.md#architecture) · [实验与复现](docs/experiments.md#release-workflow) · [引用信息](CITATION.cff)

## 跨环境实验

| 设备 | 两条实验路线 | 重点证据 |
| --- | --- | --- |
| LIBERO · Panda | `l1` 持物改口和位移扰动，`l2` 追加任务并恢复抽屉初态 | 接触与释放历史，原生关节判据 |
| RoboTwin · 双 Panda | `t1` 双臂端锅时暂停，`t2` 交谈中交接麦克风 | 停止距离、双侧约束与接收端实际支撑 |
| RoboDojo · 双 ARX X5 | `d1` 推块对齐与外力，`d2` 琴槌敲击与复奏 | 子步位姿、压力、碰前速度与接触顺序 |

**冻结版本验收通过 4/6。** 六个案例各运行一次。未通过的两项分别是抽屉恢复超时和第四次敲击偏离有效区。上方展示的 D1、D2 开发回合使用了扩展的交互步限。

开发、冻结验收、描述性对照和工程复验共记录 39 次尝试，26 次同时通过物理和协议检查。各组配置和重试条件不同，这一汇总仅说明实验规模，不能推算总体成功率或原平台榜单成绩。

[完整结果与失败分析](docs/experiments.md#release-results) · [评分与重放](docs/experiments.md#release-workflow) · [媒体与来源](docs/experiments.md#capture)

<details>
<summary>观看《改口与暂停》及六场原速实录并核验来源</summary>

解压 `StreamRUA-Process-Gallery.zip`，打开 `index.html` 切换主片、六场开发实录和一次工程复验。使用 `evidence/` 查看事件与独立评分，在解压目录运行 `sha256sum -c SHA256SUMS` 校验文件。开发选片与冻结验收分开统计。

</details>

## 目录结构

| 路径 | 从这里了解 |
| --- | --- |
| [run.sh](run.sh) | 安装、测试、运行、评分和导出的统一入口 |
| [tools/setup_jev.sh](tools/setup_jev.sh) · [requirements/jev.txt](requirements/jev.txt) · [tools/v05/jev_server.py](tools/v05/jev_server.py) | Jev 环境安装、依赖与本机推理服务 |
| [streamrua/v05/runtime/](streamrua/v05/runtime/) | 控制循环、物理记忆、语义仲裁、监督、恢复与对话 |
| [streamrua/v05/release/](streamrua/v05/release/) | 六项实验的输入、登记、运行与独立评分 |
| [libero/](streamrua/v05/libero/) · [twin/](streamrua/v05/twin/) · [dojo/](streamrua/v05/dojo/) | 平台适配、传感器、动作执行和任务判据 |
| [actions/](streamrua/actions/) · [bench/](streamrua/bench/) · [shared/](streamrua/shared/) | 动作接口、模型客户端与仿真底层实现 |
| [tools/v05/](tools/v05/) | 多机位重拍、剪辑、展映和证据核验 |
| [tests/](tests/) · [assets/](assets/) · [requirements/](requirements/) | 测试、固定输入与依赖 |
| [docs/](docs/) | 环境配置、研究设计和实验结果 |

## 通用运行时

[Runtime](streamrua/v05/runtime/) 将一次连续的物理会话和多次用户请求分开管理。单个控制线程读传感器、维护接触历史、检查动作并推进设备。意图、规划、巡检和回答使用独立的工作线程。核心不加载实验登记簿、场景脚本、扰动或评分器。

<details>
<summary>展开 Python 接入示例、设备协议与可替换的模型接口</summary>

下面的函数展示如何接入新环境。宿主传入空的仓库外记录目录、环境、规划器工厂、意图判断函数、[Inbox](streamrua/v05/hearing.py) 和注册停止回调的函数。示例中只启用意图和规划。完整的离线替身及多轮输入见 [通用运行时测试](tests/test_v05_runtime.py)，可用 `./run.sh test -k test_v05_runtime` 验证。

```python
from contextlib import ExitStack, closing
from streamrua.v05.runtime import Arbiter, Camera, Log, Runtime

def serve(folder, env, make_planner, interpret, inbox, register_stop):
    with ExitStack() as stack:
        log = stack.enter_context(closing(Log(folder)))
        camera = stack.enter_context(closing(Camera(folder)))
        planner = stack.enter_context(closing(make_planner(folder)))
        arbiter = stack.enter_context(closing(Arbiter("active", interpret)))
        controller = Runtime(
            folder, "live", env, planner, inbox, log, camera, arbiter=arbiter
        )
        register_stop(controller.stop)
        controller.loop()
```

- 宿主负责关闭传入的工作线程和设备。文本通过 `inbox.submit(text)` 输入，流式语音在开口时调用 `turn = inbox.begin()`，定稿后调用 `inbox.finish(turn, text)`。控制线程在完成任务后继续采样并等待下一轮，其他线程可随时调用 `controller.stop()`。单任务可设置 `persistent=False`。
- 连续发言时，新一轮开口会中断回答。已经定稿的指令依次进入 Jev，每次提交前更新接触和执行快照。过期决定不能授权原队列继续执行。需要立即停止设备时直接使用宿主的停止接口，语音识别和仲裁均有延迟。
- 环境从 `step=0` 开始，提供 `info["hz"]`、设备协议 `instructions`、`parse`、`compatible`、`start`、`preview`、`interrupt`、`status`、`remaining` 和 `duration`。每次 `tick()` 或 `hold()` 前进一步，`tick()` 在动作结束时返回真。保持或中断不能清空夹爪驱动。可用 `precondition(move, physical)` 返回物理限制原因，空串表示允许。可选的 `terminated()` 表示设备终止。
- 默认相机读取 `image()`、`observe()` 和 `proprioception()`，分别返回图像、可见观测文本和编码器文本。异步相机需保留真实曝光时间。默认日志用 `film()` 记录旁观画面，可通过 `info["offline_film"] = True` 关闭。模型只能看到传感器与实际执行记录。独立评分状态留在实验侧。
- 单末端通过 `read_hand()` 返回 [HandReading](streamrua/v05/runtime/physical.py)，位置和开度用毫米，驱动用 0 至 100。多末端通过 `read_hands()` 返回由稳定末端名索引的读数，`effectors(move)` 列出该动作直接驱动的末端。`MultiHand` 分别跟踪来源动作、夹持和释放，丢失测量时保留最近身份假设。一个末端松开不能抹掉另一个末端的负载。
- 驱动占比与夹爪开度是两个物理量。可选的 [ParallelJaw](streamrua/v05/runtime/parallel.py) 使用经过标定的平行夹爪和桌面坐标。`stroke_mm`、`min_contact_mm`、`loss_gap_mm` 分别标定行程、接触判定下界和丢失阈值。内置深度规则还依赖指垫尺寸、桌面上方 150 和 175 毫米的高度区间。移植到新机械臂应重新标定或改用原生传感器。双侧测到接触本身不足以证实共同承重。

| 功能 | 可替换的接口 |
| --- | --- |
| 意图 | `Arbiter(mode, provider)` 接收 [Context](streamrua/v05/runtime/jev.py)，模型给出意图、指代范围和原话边界的分布。默认接本机 Jev。无须指定物体的动作可选 `ACTION` |
| 规划与最终裁决 | 后端提供非阻塞 `submit` 和 `poll`，通过 [Request 和 Reply](streamrua/v05/model.py) 传递可取消的动作流。内置 `Inference(folder, factory=..., model=...)` 使用兼容 Astra 的会话接口，在 `Log` 之后创建 |
| 独立监督 | 通过 `monitor` 传入远端 `Monitor`，通过 `watch=SemanticWatch("active", local_monitor)` 传入独立巡检器。内置后端有 `Luna` 和 `VisualReviewer`。视觉后端实现 `review`，用 `model` 标识来源。相同来源的重复意见无法触发语义仲裁 |
| 回答与播放 | `Dialogue(ReplyModel, gate=opportunity)` 和 `Speaker` 可分别替换。应将合成器支持的语言传入 `ReplyModel(voice_locale=...)`。`visual_questions=True` 给进度问题提供初始和最新观测。发言须经独立核验及播放前状态检查 |

通用运行时默认不限制模型调用次数。需要对照实验时可显式传入 `Limits`。规划请求、未结束的语音输入和无物理进展的默认超时分别为 75、30、120 秒，可通过 `Timeouts` 配置。暂停与任务间等待不消耗无进展时间。取景、意图、复核与最终裁决另有时效检查。历史会话、动作和风险窗口在内存中有界，完整轨迹由日志保存。后端需响应取消信号并设置自己的网络超时，控制线程无法强制结束阻塞中的第三方调用。

</details>

## 历史演示与兼容接口

旧版的[八轮早餐对话录像](https://github.com/Mosi-AI/Skydive-StreamRUA/blob/e6d840f110b386af4427b116b31643435cd8d97b/docs/v05/breakfast/breakfast.mp4?raw=true)、六场演示、模型记录和交互回放工具都保留在 [`showcase/v05-demos` 分支](https://github.com/Mosi-AI/Skydive-StreamRUA/tree/showcase/v05-demos)。旧版使用独立的实验协议和评分标准。

<details>
<summary>七个固定语音任务、LIBERO 检查与旧版动作协议</summary>

### 固定语音任务

| 仿真平台 | 场景参数 | 固定语音任务 |
| --- | --- | --- |
| LIBERO-PRO / MuJoCo | `libero` | `juice` 和 `milk`，改口后回到最初指定的物体 |
| LIBERO-PRO / MuJoCo | `libero` | `handoff`，持物问答、插话换物、放回旧物、目标移位与纠错 |
| RoboTwin / SAPIEN | `twin` | `redirect` 持物改向，`team` 双臂搬运 |
| RoboDojo / Isaac Sim | `dojo` | `car` 和 `shampoo`，放回原物再拿另一件 |

**仅在准备正式运行时使用下面的命令。** `demo` 和 `run` 会登记一次尝试，向模型发送观测与指令，可能产生费用。失败或中断也会占用名额。先用 `budget` 确认记录目录及用量。

```bash
./run.sh demo milk
```

`./run.sh run libero` 运行独立场景。`--flow` 开启移动托盘任务，`--breakfast` 运行八轮早餐会话，另需离线终稿识别模型。`--serial` 沿用旧实验的制动与提交规则，不能直接用于新方案的单变量比较。

### 旧基准接口的兼容性

直接调用 `streamrua.bench.robodojo.create` 或 `streamrua.bench.robotwin.create` 的脚本需改用 `MOVE x y z yaw grip ticks`。模型逐段指定桌面坐标（毫米）、闭合轴角度（度）、开度百分比和控制步数。旧的 `APPROACH A`、`GRASP A`、`LIFT A` 等标签指令已移除。相机输出保留原始画面，物体标签仅用于设置实验输入、记录和评分。RoboDojo 原生基准使用启用深度的服务，评分目标在重置时由 `score_target` 绑定，默认为 `car`。执行期间不能更改。现有 `./run.sh` 任务继续使用各自的数值指令协议。

### 检查 LIBERO

先按[环境配置](docs/setup.md)安装或指定语音和仿真环境。以下命令不会创建实验回合。最后一行需要对应的原始记录。

```bash
./run.sh doctor libero
./run.sh check juice
./run.sh audit libero ../runs/showcase/juice
```

</details>

## 单场景开发验证 · handoff

[handoff](streamrua/v05/libero/handoff/) 将持物问答、用户改口和目标移位放进同一次连续仿真。固定输入是“帮我把橙汁放进篮子里”、持物时的“你拿到了吗？”和问句定稿 1.1 秒后的“等等我想要牛奶”。扰动器在改口后的空手接近阶段沿 X 轴移动牛奶 64 毫米。实验单独评分旧物是否稳定放回、牛奶是否入篮等结果，控制端不接收评分真值或预设动作序列。

<details>
<summary>展开 handoff 离线检查、模型选项、正式名额与复核规则</summary>

### 离线检查

先按[环境配置](docs/setup.md)准备中文语音环境。首次安装 TTS 会下载约 119 MB 的模型到本地缓存。以下命令均不登记回合，不调用远程 Astra 或 Luna。

```bash
./run.sh setup tts
./run.sh check handoff
./run.sh test -k handoff
./run.sh budget --demos
```

下列测试按本地条件启用。第一行连接本机 Jev。第二行对比普通回答与提前准备，两组用相同延迟的回答替身、真实识音、Jev 和 VITS 录音。第三行使用已有回合的编码器、深度、模型回复检查时序和权限。最后一行从原始姿态重建画面，不推进仿真时间。

```bash
V05_HANDOFF_JEV=1 ./run.sh test -k local_sage_choice_wire -s
V05_HANDOFF_AUDIO=1 V05_HANDOFF_JEV=1 ./run.sh test libero -k offline_audio_loop -s
V05_HANDOFF_REPLAY="$PWD/../runs/showcase" ./run.sh test -k 'archived_shift or archived_dispute or archived_fourth or archived_release' -s
V05_LIVE_VIEW_ARCHIVE="$PWD/../runs/showcase/juice" ./run.sh test libero -k shift_visible_in_archived_depth
```

### 模型与权限

`handoff` 复用[同一套 Jev 服务](docs/setup.md#jev-server)。语音定稿后由 Jev 解释。无法可靠解释时保持夹爪驱动，停止派发新动作。下表是该历史实验的选项，默认额度和 Luna 加速设置与六例 `release run` 有区别。

| handoff 实验命令行选项 | 默认 | 作用 |
| --- | --- | --- |
| `--commit line\|turn` | `line` | 逐行校验提交，或等整段输出结束 |
| `--monitor active\|shadow\|off` | `active` | 启用复核与干预、只记录复核、关闭 Luna 视觉复核。编码器和手指侧隙保护始终生效 |
| `--jev active\|shadow\|off` | `active` | 开启提前放行兼容队列与本地视觉判断、只记录建议、关闭这两项。三个档位都使用 Jev 解释语音和核验候选回答 |
| `--semantic active\|shadow\|off` | `active` | 开启定期巡检、只记录或关闭巡检。专项检查另行调度，干预要求 `--monitor active` |
| `--reply luna\|off` | `luna` | 单独异步请求文本模型，或完全静默。无可核验的发言就没有字幕和播音 |
| `--reply-gate jev\|off` | `jev` | 等待期间先由本机 Jev 判断是否值得请求回答，并允许听到语音起始时提前准备接触状态短句。关闭后保留意图理解和播音前的事实核验。与 `--jev` 独立，`--reply off` 时不生效 |
| `--luna-fast` | 关闭 | Luna 的两个独立会话均申请 `priority`，推理档位为 `none`。Astra 保持原设置 |
| `--audio speaker\|record` | `speaker` | SDL2 播放，或按实时节奏录音。无设备时仅录音。输入和回答使用独立音轨 |

仅 `handoff` 实验默认每回合上限为 14 次 Astra 请求（含预热和纠错草案），每个未解决事件最多尝试 2 次。Luna 视觉请求最多 9 次，其中连续巡检最多 4 次，最后 3 次留给结果检查。独立回答另有最多 6 次纯文本请求，预留 1 次给终局。提前准备占用同一预算，即使取消也计入。等待中 Jev 决定静默时不发起对应的文本请求。开启回答可能增加费用。模型超时、证据不足、状态改变、用户打断或语音无法完整合成时均不补写回答。

### 正式名额与复核

`./run.sh demo handoff` 会发送实际观测和指令，可能收费。所有配置共用名额，失败也计入。首轮登记为 `handoff`。只有前序记录完整并另获授权，才能凭绑定前一轮封存清单 SHA-256 的同名 `.approved` 文件登记 `handoff-2`、`handoff-3` 或 `handoff-4`。第二轮和第四轮只允许在紧邻前一轮失败后登记。后两轮要求 `--monitor active --jev active`，第四轮还要求 `--semantic active`。没有自动重跑。

第 5 轮起，获得不限请求次数的授权后，每轮单独在登记簿的 `showcase/handoff-N.approved` 写入一行 `handoff-N uncapped <前一轮 receipts.json 的 SHA-256>`，将 N 替换为轮次。运行 `./run.sh demo handoff --uncapped --monitor active --jev active --semantic active --luna-fast --audio record` 仅登记这一次续跑。该模式取消 Astra、Luna 视觉、回答和纠错的次数限制，保留并发限制、时限、过期丢弃、物理安全检查及独立评分。登记信息与参数必须匹配。

`./run.sh audit libero ../runs/showcase/handoff-5` 只读核验已有回合。按实际回合替换末级目录。历史评分沿用各回合的登记协议，旧视频不能用于证明新裁决和回答策略已在正式仿真中奏效。详见[单场景说明](docs/experiments.md#handoff)。

</details>

## English

Skydive StreamRUA is an asynchronous robot control framework for spoken task changes during motion. A single controller tracks actual contact and load history across requests. Planning, visual review and speech run concurrently. The [animated previews](#仿真演示) show six selected development runs. The 1080p film *A Change of Mind, Then a Pause* pairs LIBERO L1-003 with RoboTwin T1-005. Open `process/process.mp4` in the separate `StreamRUA-Homepage.zip` package for the full 1:52 film with sound. English and Chinese subtitles are included. A separate frozen evaluation passed four of six interactive cases across LIBERO, RoboTwin and RoboDojo. See the [results and limitations](docs/experiments.md#release-results).

Start with the [offline tests](#快速开始) on Linux with Python 3.11 and uv. They need no GPU, simulator or model account. The [runtime example](#通用运行时) and [contract tests](tests/test_v05_runtime.py) show how to attach a new device.

The reference deployment runs speech on CPU and [Jev](docs/setup.md#jev-server) on a local NVIDIA GPU. Jev uses [Sage-Decision-1.5-27B](https://huggingface.co/internlm/Sage-Decision-1.5-27B) for intent, visual checks and speech decisions. Run `./run.sh setup jev` once to install the separate environment and download about 55 GB of weights. Start the service with `CUDA_VISIBLE_DEVICES=0 ./run.sh jev`. In a second terminal, activate the host environment and run `V05_TEST_JEV=1 ./run.sh test -k live_jev_protocol -s`.

Live trials also require authorized Codex access to `gpt-6.3-astra` for planning and final decisions, and `gpt-6-luna` for visual review and dialogue. Trials send observations and instructions to remote services, may incur charges and are recorded even on failure.

## 引用与第三方资源

研究中使用本项目时，请按 [CITATION.cff](CITATION.cff) 引用，并注明使用的模型和仿真平台。模型权重、仿真资产及媒体的使用和再分发条件见 [第三方声明](THIRD_PARTY.md)。
