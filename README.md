<div align="center">

# Skydive StreamRUA

**高性能流式机器人智能体框架，支持实时语音交互、连续对话与运动中的任务重规划。**

[English](README.en.md) · [快速开始](#快速开始) · [仿真演示](#仿真演示) · [串行对比](#串行与流式对比) · [系统架构](#流式控制原理) · [模型接入](#模型接入) · [中文运行指南](docs/v05/setup.zh-CN.md)

<a href="docs/v05/breakfast/breakfast.mp4?raw=true"><img src="docs/v05/demos/hero.webp" width="896" alt="机械臂夹着牛奶听到改口，底部时间线同步显示语音、模型请求和实际运动"></a>

**[▶ 帮我收拾一下早餐](docs/v05/breakfast/breakfast.mp4?raw=true)**　·　8 轮中文对话　·　01:37　·　1080p 原速有声

[交互回放](#快速开始) · [关键时刻](docs/v05/breakfast/guide.zh-CN.md) · [模型原文](docs/v05/breakfast/trace.json) · [物理核验](docs/v05/breakfast/audit.json)

</div>

## 核心特性

“诶，先拿牛奶吧。”机械臂从橙汁转向移动中的牛奶。夹起来后，你把目的地从篮子改到桌面，又说“再往左边一点”。听到“继续刚才没做完的事”，它还记得最早那盒橙汁。

- **边做边听。** 浏览器支持按住说话、连续收音和文字输入。运动中可以补充要求、改变目的地，或让机械臂先别松手。
- **连续对话与重规划。** 模型结合已听到的对话和实际执行结果理解指代，决定继续、追加、替换或暂停当前任务。过期输出不能启动新动作。
- **推理与执行并行。** 模型一次生成一段连续动作，首条完整指令通过校验即可执行。调度器根据剩余运动时长和近期响应耗时，提前请求下一段。
- **持续视觉反馈。** 运动期间异步处理 RGB-D，缓存带时间戳的观测。模型可以核对最新画面和关节读数，遇到抓取偏差或路径受阻时自主修正。
- **平滑轨迹衔接。** 相邻路点方向和夹持条件允许时，机械臂带着速度进入下一段。急转、接触或等待确认时仍可减速和停下。
- **模型自主操作，动作可追溯。** 模型通过 Python 工具或逐行动作选择目标、抓取点、姿态、路径、速度和夹爪开度。每个实际动作都能回查模型原文、观测和物理反馈。

## 仿真演示

每列对应一个物理仿真环境。点击封面播放 **1080p 原速有声录像**，点击“动作”查看语音、观测和模型原始输出。语音按播放时钟逐包送入识别器。

<table>
<tr>
  <th width="33%" align="center">LIBERO · MuJoCo</th>
  <th width="33%" align="center">RoboTwin 2.0 · SAPIEN</th>
  <th width="33%" align="center">RoboDojo · Isaac Sim</th>
</tr>
<tr>
  <td valign="top" align="center">
    <a href="docs/v05/demos/juice/replay.mp4?raw=true"><img src="docs/v05/demos/juice/poster.webp" width="100%" alt="最先说的是橙汁"></a><br>
    <strong>最先说的是橙汁</strong><br>
    <a href="docs/v05/demos/juice/replay.mp4?raw=true">01:03 · 中文</a> · <a href="docs/v05/demos/juice/trace.json">动作</a> · <a href="docs/v05/demos/juice/audit.json">核验</a>
  </td>
  <td valign="top" align="center">
    <a href="docs/v05/demos/redirect/replay.mp4?raw=true"><img src="docs/v05/demos/redirect/poster.webp" width="100%" alt="拿稳红块，改放右边"></a><br>
    <strong>拿稳红块，改放右边</strong><br>
    <a href="docs/v05/demos/redirect/replay.mp4?raw=true">01:12 · 中文</a> · <a href="docs/v05/demos/redirect/trace.json">动作</a> · <a href="docs/v05/demos/redirect/audit.json">核验</a>
  </td>
  <td valign="top" align="center">
    <a href="docs/v05/demos/car/replay.mp4?raw=true"><img src="docs/v05/demos/car/poster.webp" width="100%" alt="放回玩具车，再拿洗发水"></a><br>
    <strong>放回玩具车，再拿洗发水 · 未通过</strong><br>
    <a href="docs/v05/demos/car/replay.mp4?raw=true">04:02 · 中文</a> · <a href="docs/v05/demos/car/trace.json">动作</a> · <a href="docs/v05/demos/car/audit.json">核验</a>
  </td>
</tr>
<tr>
  <td valign="top" align="center">
    <a href="docs/v05/demos/milk/replay.mp4?raw=true"><img src="docs/v05/demos/milk/poster.webp" width="100%" alt="换个顺序，先说牛奶"></a><br>
    <strong>换个顺序，先说牛奶</strong><br>
    <a href="docs/v05/demos/milk/replay.mp4?raw=true">01:02 · 中文</a> · <a href="docs/v05/demos/milk/trace.json">动作</a> · <a href="docs/v05/demos/milk/audit.json">核验</a>
  </td>
  <td valign="top" align="center">
    <a href="docs/v05/demos/team/replay.mp4?raw=true"><img src="docs/v05/demos/team/poster.webp" width="100%" alt="双臂分工，各放一盒"></a><br>
    <strong>双臂分工，各放一盒</strong><br>
    <a href="docs/v05/demos/team/replay.mp4?raw=true">03:12 · 英文</a> · <a href="docs/v05/demos/team/trace.json">动作</a> · <a href="docs/v05/demos/team/audit.json">核验</a>
  </td>
  <td valign="top" align="center">
    <a href="docs/v05/demos/shampoo/replay.mp4?raw=true"><img src="docs/v05/demos/shampoo/poster.webp" width="100%" alt="放回洗发水，再拿玩具车"></a><br>
    <strong>放回洗发水，再拿玩具车 · 未通过</strong><br>
    <a href="docs/v05/demos/shampoo/replay.mp4?raw=true">04:31 · 英文</a> · <a href="docs/v05/demos/shampoo/trace.json">动作</a> · <a href="docs/v05/demos/shampoo/audit.json">核验</a>
  </td>
</tr>
</table>

两次 LIBERO 对话以同一段“还是拿我最开始说的那个吧”收尾，考察模型是否记得不同的初始目标。RoboTwin 在夹持方块时改口，双臂任务还展示了路径被拒绝后模型如何让另一只手避让。RoboDojo 要求放回第一件物品、松手、重新观察，再拿第二件。

两条 RoboDojo 都完成了归位和第二次抓取。洗发水瓶底在中文任务末段抬升不足，英文任务在撤销时的抬升和前移距离都不足。两条均标为未通过。[查看判据和实测值](docs/v05/performance.zh-CN.md#robodojo-物理核验)

## 串行与流式对比

用户在搬运途中改变目的地，机械臂多久能响应？串行模式等模型完成整轮回答，流式模式在第一条完整动作通过校验后即可执行。我们从**改口的首个有声包**计时，直到**新指令的首个实际控制步**。

[![RoboTwin 的 12 组配对实验，串行与流式的接管时间中位数分别为 6.604 秒和 4.396 秒](docs/v05/demos/performance.zh.svg)](COMPARISON.zh-CN.md)

RoboTwin 2.0 的 12 组配对实验使用相同模型、初始场景和录音。流式配置还允许复用近期画面，并鼓励精简数字表达。接管时间中位数从 **6.604 秒降至 4.396 秒**，缩短 **33.43%**，两组均成功 12/12 次。若从识别定稿计时，中位数分别为 **4.408 秒和 2.314 秒**。

上方影片是独立的自定义任务。早餐演示中，模型请求共持续 55.58 秒，其中 **39.56 秒**机械臂仍在运动。视频保留了抬升后的 1.93 秒等待和用户要求的暂停。

[逐对结果与统计区间](COMPARISON.zh-CN.md) · [24 条计时记录](docs/data/timings.csv) · [各演示的连续性与接管](docs/v05/performance.zh-CN.md) · [重算脚本](tools/v05/paired.py)

## 快速开始

### 查看交互回放

在 [Skydive StreamRUA](https://github.com/Mosi-AI/Skydive-StreamRUA) 仓库根目录执行。只需 Bash、Python 3.10+ 和支持 H.264/AAC 的浏览器。离线回放无需 GPU、模型权重或密钥。

```bash
./run.sh replay 8145
```

打开 `http://127.0.0.1:8145/`。点击一句对话即可跳转，左右方向键逐个查看控制采样。试试 `?t=15.37&inspect=1`，这时机械臂还在执行第 3 次请求的动作，第 4 次请求已经开始。点击“跟随执行动作”可以高亮生成该动作的原文。

### 运行一次真实仿真

以下以 RoboTwin 为例。准备 Ubuntu 22.04、Git、`uv` 和可访问 GPT-6.3 Astra 的 Codex CLI。语音识别和仿真渲染可用 CPU。也可按[模型接入](#模型接入)切换到兼容的视觉服务。

```bash
./run.sh setup speech
./run.sh setup robotwin
./run.sh doctor twin
./run.sh check redirect
./run.sh demo redirect
```

`check` 只识别输入录音。`demo` 启动仿真和模型，产生新的运行记录。每个任务在同一记录目录中只能登记一次，失败和中断也会保留。要自己发指令，使用实时控制台。

```bash
./run.sh live robotwin --lang zh --context steer
```

[安装与复现](docs/v05/setup.zh-CN.md) · [Fast-RUA 与 SAM 3](RUNTIME.zh-CN.md#libero) · [双臂与串行实验](RUNTIME.zh-CN.md#robotwin) · [原生 Isaac Sim](RUNTIME.zh-CN.md#robodojo)

## 交互速查

| 想做什么 | 操作 |
| --- | --- |
| 说一句或连续改口 | 在实时控制台授予麦克风权限，按住说话，或开启连续收音。 |
| 临时换用文字 | 输入指令并发送，保留当前会话的上下文。 |
| 取消收音或结束任务 | 按 `Esc` 取消本次语音输入，点击“停止本回合”结束仿真。 |
| 查一次改口如何生效 | 在回放中点选对话，展开“查看当前时刻的记录”，对照输入图、原始输出和实际关节状态。 |

## 流式控制原理

![语音和持续视觉进入模型，逐行校验动作，物理控制与下一段推理并行。下方为早餐任务实测时间线。](docs/v05/demos/architecture.zh.svg)

在[持物改向](docs/v05/demos/redirect/trace.json)中，用户在第 31.31 秒开口，识别器在 32.61 秒定稿。模型先输出 `REPLACE`，接着给出第一条动作。

```text
MOVE -125 -48 115 5.2 54 26
```

前三个数是毫米坐标，后面依次为偏航角、夹爪驱动百分比和控制步数。第 35.86 秒机械臂开始执行，直到 37.69 秒模型才完成整段输出。

1. [语音与会话](streamrua/v05/hearing.py)只交给模型已经听到的指令。插话时，队列中新夹爪指令和模型标记 `GUARD` 的接近动作暂缓，已获准的平移可以继续。
2. [视觉与感知](streamrua/v05/evidence.py)记录首帧、最新观测和编码器状态。模型用 `NEXT` 在运动中重新看图，或用 `OBSERVE` 等待接触后的反馈。
3. [流式调度](streamrua/v05/pipeline.py)逐行校验模型指令。`APPEND` 延长队列，`REPLACE` 在第一条新动作到达时切换，`KEEP` 保留计划，`HOLD` 暂停并保持夹爪驱动。
4. [仿真与核验](streamrua/v05/provenance.py)按模型选择的路点执行逆运动学、限速和插值。物体真值仅用于事后评分。回放中的 Voice、Model、Motion 分别来自识别器输入、模型请求区间和实测运动。

## 模型接入

| 模型与入口 | 能力 | 验证范围 |
| --- | --- | --- |
| GPT-6.3 Astra · `demo` | 图文会话、连续动作与任务重规划 | 本页逐条录像与物理核验 |
| Fast-RUA + SAM 3 | LIBERO 原生 Python 工具，支持 `robot.find()`、`robot.measure()`、`robot.goto()` 和 `robot.gripper()` | Fast-RUA 9B 完成连续对话任务，部署细节见[运行指南](RUNTIME.zh-CN.md#libero) |
| 兼容视觉 API | `--api-base` 与 `--model` 指定支持图片和 SSE 的 Chat Completions 服务 | 本地接口测试通过，具体模型需单独验证任务表现 |

[模型服务、打断接口与单卡多卡部署](RUNTIME.zh-CN.md#模型服务与接口) · [外部视觉服务](docs/v05/setup.zh-CN.md)

## 开发与复现

- **核验公开数据。** `./run.sh verify` 检查本地链接、影片摘要、语音、模型原文和控制步，并重算配对统计。
- **复核自己的运行。** `./run.sh budget` 查看已登记任务。对完整目录运行 `./run.sh audit twin "$EPISODE"`，保留音频、模型请求、关节轨迹与物理状态。
- **接入仿真环境。** [共享控制循环](streamrua/v05/showcase.py)与 [LIBERO](streamrua/v05/libero/showcase.py)、[RoboTwin](streamrua/v05/twin/showcase.py)、[RoboDojo](streamrua/v05/dojo/showcase.py) 适配器分离，便于复用语音、感知和动作协议。

[复现命令与测试](docs/v05/setup.zh-CN.md) · [测量方法与局限](docs/v05/performance.zh-CN.md) · [引用信息](CITATION.cff) · [第三方声明](THIRD_PARTY.md)
