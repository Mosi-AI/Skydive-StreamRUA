<div align="center">

# Skydive StreamRUA

**让机器人在运动中听懂改口、回答问题，并从当前物理状态继续规划。**

[完整演示](#仿真演示) · [快速开始](#快速开始) · [模型与部署](#模型与部署) · [工作原理](#流式控制原理) · [接入新环境](#通用运行时) · [English](#english)

<a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/process/process.mp4"><img src="docs/demos/preview.webp" width="896" alt="下载完整主片《改口与暂停》。夹爪还握着橙汁时，用户改口要牛奶。下方同步显示语音、规划和实测运动。"></a>

**[↓ 下载主片《改口与暂停》](https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/process/process.mp4)**　·　01:52　·　1080p 原速有声　·　MP4 14.5 MB

[下载全部演示和双语字幕 · ZIP 104 MB](https://github.com/Mosi-AI/Skydive-StreamRUA/archive/refs/heads/gh-pages.zip)　·　[安装指南](docs/setup.md)　·　[运行第一个示例](#运行第一个示例)

</div>

“等等，我想要牛奶。”这时，机械臂已经把橙汁举到了篮子上方。

**用户意图可以瞬间改变，物理状态必须延续。** StreamRUA 可以撤销尚未执行的计划，同时保留每只手的持物状态、接触关系和已执行的动作。机器人据此放回橙汁，重新观察，再去拿牛奶。

LIBERO、RoboTwin 和 RoboDojo 共用一套[流式运行时](streamrua/v05/runtime/)。你可以运行下面的六个示例，也可以接入自己的设备和模型后端。

## 仿真演示

点击动图或下方链接下载对应的完整 MP4。要连续观看六场演示，请[下载离线播放器](https://github.com/Mosi-AI/Skydive-StreamRUA/archive/refs/heads/gh-pages.zip)，解压后打开 `index.html`。可按关键时刻跳转，切换英文字幕，或选择 **连续播放六场**（约 9 分 31 秒）。

<table>
<tr><th width="33%">LIBERO · Panda</th><th width="33%">RoboTwin · 双 Panda</th><th width="33%">RoboDojo · 双 ARX X5</th></tr>
<tr>
  <td align="center" valign="top">
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/l1/l1.mp4"><img src="docs/demos/l1-003.webp" width="100%" alt="下载完整演示 · 持物时改拿牛奶"></a><br>
    <strong>持物时改拿牛奶</strong><br>
    放回橙汁后，牛奶突然移位。机器人重新对准抓取位置。<br>
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/l1/l1.mp4">↓ 01:01 · MP4</a>　<code>l1</code>
  </td>
  <td align="center" valign="top">
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/t1/t1.mp4"><img src="docs/demos/t1-004.webp" width="100%" alt="下载完整演示 · 双臂端锅，暂停后继续"></a><br>
    <strong>双臂端锅，暂停后继续</strong><br>
    双臂共同承重，等待期间保持锅的姿态。<br>
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/t1/t1.mp4">↓ 00:58 · MP4</a>　<code>t1</code>
  </td>
  <td align="center" valign="top">
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/d1/d1.mp4"><img src="docs/demos/d1-004.webp" width="100%" alt="下载完整演示 · 外力扰动后对齐积木"></a><br>
    <strong>外力扰动后对齐积木</strong><br>
    积木受力后偏转，机器人沿桌面把它推回轮廓内。<br>
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/d1/d1.mp4">↓ 01:46 · MP4</a>　<code>d1</code>
  </td>
</tr>
<tr>
  <td align="center" valign="top">
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/l2/l2.mp4"><img src="docs/demos/l2-005.webp" width="100%" alt="下载完整演示 · 把抽屉恢复原样"></a><br>
    <strong>把抽屉恢复原样</strong><br>
    经过五轮对话，机器人根据最初的开度恢复抽屉。<br>
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/l2/l2.mp4">↓ 03:13 · MP4</a>　<code>l2</code>
  </td>
  <td align="center" valign="top">
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/t2/t2.mp4"><img src="docs/demos/t2-006.webp" width="100%" alt="下载完整演示 · 回答中途换手"></a><br>
    <strong>回答中途换手</strong><br>
    用户打断回答。双手短暂共持，麦克风交到右手。<br>
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/t2/t2.mp4">↓ 01:11 · MP4</a>　<code>t2</code>
  </td>
  <td align="center" valign="top">
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/d2/d2.mp4"><img src="docs/demos/d2-003.webp" width="100%" alt="下载完整演示 · 听到追加要求后复奏"></a><br>
    <strong>听到追加要求后复奏</strong><br>
    敲完三个音，机器人根据“第一下”找回最初的落点。<br>
    <a href="https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/d2/d2.mp4">↓ 01:22 · MP4</a>　<code>d2</code>
  </td>
</tr>
</table>

主片在 01:01 切换到双臂端锅。片中“暂停”打断了正在进行的动作，上表的端锅演示则在一个动作段结束后进入保持。两段录像来自不同的执行过程。

视频由实际仿真状态重拍，保留模型等待和纠错时间。对话使用合成语音。RoboDojo 示例使用了扩展步限。演示展示具体行为，不能用于估计总体成功率。

## 快速开始

### 在 CPU 上验证运行时

准备 Linux、Bash、Git 和 [uv](https://docs.astral.sh/uv/)。下列检查无需 GPU、仿真器或模型账号。

```bash
git clone --depth 1 https://github.com/Mosi-AI/Skydive-StreamRUA.git
cd Skydive-StreamRUA
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements/dev.txt
source .venv/bin/activate

./run.sh verify
./run.sh test -k 'test_v05_runtime or test_v05_jev_server'
```

`verify` 检查随代码提供的语音输入。测试使用本地替身验证任务切换、物理记忆、监督和 Jev 通信。用 `./run.sh test -rs` 运行完整测试并查看跳过原因。

## 模型与部署

参考部署把语音处理和 Jev 留在本机，通过 [Codex CLI](docs/setup.md#remote-models) 调用 Astra 和 Luna。Jev 是框架中的语义决策模块，默认后端为 InternLM 的 [Sage-Decision-1.5-27B](https://huggingface.co/internlm/Sage-Decision-1.5-27B)。

| 模块 | 参考配置 | 职责 |
| --- | --- | --- |
| [语音识别](streamrua/v05/hearing.py) | 本机 CPU · sherpa-onnx 中文流式 Zipformer INT8 | 接收 16 kHz 音频，检测用户插话，提交最终文本 |
| [Jev](streamrua/v05/runtime/jev.py) | 本机 GPU · `internlm/Sage-Decision-1.5-27B` · BF16 | 结合原话和持物状态解释意图，参与视觉巡检和回答核验 |
| [Astra](streamrua/v05/model.py) | 远程 · `gpt-6.3-astra` · 默认 `low` | 流式生成动作，重新观测后作最终裁决 |
| [Luna](streamrua/v05/runtime/monitor.py) | 远程 · `gpt-6-luna` · `none` | 分两路独立会话进行视觉复核和[异步回答](streamrua/v05/runtime/dialogue.py) |
| [语音合成](streamrua/v05/runtime/speech.py) | 本机 CPU · sherpa-onnx VITS | 将通过核验的回答合成为语音，允许用户打断 |

这些模型 ID 需要相应账号权限。两路 Luna 默认请求 `priority`，可通过 `--standard-luna` 关闭。自定义接入时，可以分别替换[意图、规划、监督与对话后端](#通用运行时)。

### 启动本地 Jev

已有兼容服务时跳过安装和启动。首次安装将下载约 54.7 GB 权重，并在仓库旁的 `../sage-decision-27b/` 建立独立的 Python 3.12 环境。需要支持 BF16 的 NVIDIA GPU，参考配置加载后约占 52 GiB 显存，推理还需额外空间。

**终端 A** 负责安装和运行服务。等服务输出 `ready` 后再做连接测试。

```bash
./run.sh setup jev
CUDA_VISIBLE_DEVICES=0 ./run.sh jev
```

**终端 B** 在仓库根目录激活主机环境，检查服务和实际推理。两条检查只访问本机。

```bash
source .venv/bin/activate
curl --noproxy '*' -fsS "http://127.0.0.1:${V05_JEV_PORT:-18527}/health"
V05_TEST_JEV=1 ./run.sh test -k live_jev_protocol -s
```

自定义路径或端口时，两个终端须使用相同的 `V05_JEV_HOME` 和 `V05_JEV_PORT`。详见[安装与复用](docs/setup.md#jev-server)、[服务接口](docs/setup.md#本地-jev-服务契约)和[服务实现](tools/v05/jev_server.py)。

### 选择仿真环境

安装本机语音环境并校验输入。`release check` 只验证语音，无需启动仿真或调用远程模型。

```bash
./run.sh setup speech
./run.sh setup tts
./run.sh release check
```

只需准备想运行的平台。点击平台名可查看对应的依赖和检查命令。

| 平台 | 示例编号 | 仿真环境 |
| --- | --- | --- |
| [LIBERO](docs/setup.md#libero) | `l1` 持物改口 · `l2` 抽屉复原 | MuJoCo、Panda、CPU 离屏渲染 |
| [RoboTwin](docs/setup.md#robotwin) | `t1` 端锅暂停 · `t2` 麦克风交接 | SAPIEN、双 Panda、CPU Vulkan |
| [RoboDojo](docs/setup.md#robodojo) | `d1` 推块对齐 · `d2` 琴槌复奏 | Isaac Sim 5.1、Isaac Lab、双 ARX X5、RTX GPU |

### 运行第一个示例

以新装 LIBERO 为例，在终端 B 中执行。已有安装可[直接复用](docs/setup.md#复用已有安装)。

```bash
./run.sh setup mesa
./run.sh setup libero
./run.sh doctor libero --external
./run.sh release run --help
```

> [!WARNING]
> 下面的命令会启动仿真，并向远程模型发送观测、语音指令文本和执行上下文，可能产生费用。先确认 [Astra 与 Luna 的访问权限](docs/setup.md#remote-models)。每次调用只运行一次，失败也会保存。默认预热后限时 480 秒，模型请求次数默认不限。

```bash
./run.sh release run l1
```

把 `l1` 换成表中其他编号即可运行对应场景。可用 `--duration` 限制时长，也可按模型角色设置[请求上限](docs/setup.md#run-options)。输出默认位于 `../runs/release/l1/attempt-NNN/`。已有执行数据可[离线评分和重新渲染](docs/setup.md#replay)，无需再次请求模型。

## 流式控制原理

[![StreamRUA 流式控制原理。Jev 解释指令，Astra 逐行规划，控制线程校验并执行。传感器和执行历史更新物理记忆，供重新规划、监督与语音回答使用。](docs/streamrua-pipeline.svg)](docs/streamrua-pipeline.svg)

1. **边执行，边规划。** Astra 逐行返回动作，第一条动作通过校验后即可启动。[调度器](streamrua/v05/pipeline.py)可以在运动中请求下一段，或在动作完成后重新取景。
2. **改口时保留物理状态。** Jev 区分继续、追加、替换和暂停（`KEEP`、`APPEND`、`REPLACE`、`HOLD`），也能识别提问和需要澄清的输入。[物理记忆](streamrua/v05/runtime/physical.py)跨任务保留持物身份、夹爪驱动和接触历史。
3. **出现疑点时重新观察。** [监督器](streamrua/v05/runtime/semantic.py)在连续观测中交叉核对不同来源的证据，再提出质疑。[恢复模块](streamrua/v05/runtime/recovery.py)将新观测交给 Astra 判断是否修正。物理安全检查始终独立生效。
4. **对话与运动并行。** [回答线程](streamrua/v05/runtime/dialogue.py)根据实际进度决定是否发言。播音前再次核验，用户插话时取消旧回答。缺少依据时保持沉默。

## 通用运行时

[Runtime](streamrua/v05/runtime/) 将一次连续的物理会话和多次用户请求分开管理。单个控制线程读传感器、维护接触历史、检查动作并推进设备。意图、规划、巡检和回答使用独立的工作线程。场景输入、外部扰动和评分逻辑由应用层管理。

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

通用运行时默认不限制模型调用次数。需要上限时可显式传入 `Limits`。规划请求、未结束的语音输入和无物理进展的默认超时分别为 75、30、120 秒，可通过 `Timeouts` 配置。暂停与任务间等待不消耗无进展时间。取景、意图、复核与最终裁决另有时效检查。历史会话、动作和风险窗口在内存中有界，完整轨迹由日志保存。后端需响应取消信号并设置自己的网络超时，控制线程无法强制结束阻塞中的第三方调用。

</details>

## English

Skydive StreamRUA is a streaming robot control framework for spoken interaction during motion. A change of intent can invalidate a plan while the controller keeps track of what each hand is holding. Planning, visual review and speech run concurrently across LIBERO, RoboTwin and RoboDojo.

**[Download the film with sound](https://github.com/Mosi-AI/Skydive-StreamRUA/raw/refs/heads/gh-pages/process/process.mp4)** · **[Get all six demos and the offline player](https://github.com/Mosi-AI/Skydive-StreamRUA/archive/refs/heads/gh-pages.zip)**

Extract the ZIP, open `index.html` and select **EN 字幕** for English captions. Each video also comes with English and Chinese SRT and WebVTT files. The recordings preserve pauses and corrections. The two RoboDojo examples use extended step limits.

Start with the [CPU tests](#快速开始). The [reference deployment](#模型与部署) runs speech locally on CPU and Sage-Decision-1.5-27B on an NVIDIA GPU. Run `./run.sh setup jev` once, then `CUDA_VISIBLE_DEVICES=0 ./run.sh jev`. Live examples require authorized Codex access to `gpt-6.3-astra` and `gpt-6-luna` and may incur charges. See [setup](docs/setup.md) and the [runtime example](#通用运行时) to connect another environment or model backend.

## 引用与第三方资源

引用本项目请参阅 [CITATION.cff](CITATION.cff)。模型、语音、仿真资产与字体的来源及使用说明见[第三方声明](THIRD_PARTY.md)。
