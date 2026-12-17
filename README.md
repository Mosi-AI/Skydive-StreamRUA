<div align="center">

# Skydive StreamRUA

**面向机器人操作的流式智能体框架，支持实时语音打断、连续对话与任务重规划。**

[English](README.en.md) · [快速开始](#快速开始) · [仿真演示](#仿真演示) · [串行对比](#串行与流式对比) · [系统架构](#流式控制原理) · [模型接入](#模型接入) · [中文运行指南](RUNTIME.zh-CN.md)

<a href="docs/media/trailer.mp4?raw=true"><img src="docs/media/trailer.webp" width="820" alt="机械臂在搬运时听到改口，更换目的地、找回最初的目标，再把拿错的物品放回原处"></a>

[观看 44 秒宣传片](docs/media/trailer.mp4?raw=true) · 中文原声 · 英文字幕 · 已标注变速片段

</div>

## 核心特性

机械臂正夹着方块往左走。你说“等等，放右边”。机器人需要听清新指令，保留当前的夹持状态，再从此刻的位置规划下一步。Skydive StreamRUA 把语音识别、视觉观察、模型推理和物理执行放在同一段持续运行的会话里。

- **运动中插话。** 浏览器支持按住说话、连续收音和文字输入。新请求生效后，上一轮尚未启动的动作失效。
- **多轮视觉反馈。** 模型可以查阅已听到的对话、测量物体、请求新画面，并根据执行结果修改计划。
- **流式执行。** 在支持逐行动作的环境里，第一条完整指令通过校验就能执行。模型可以同时继续生成后续动作。
- **模型自主操作。** Fast-RUA 通过 Python 工具观察和移动。RoboTwin 与 RoboDojo 支持模型逐条给出目标位姿、夹爪开度和运动时长。
- **动作可追溯。** 从一句改口可以查到对应的模型原文、作废的动作、实际控制步和仿真反馈。串行与流式模式共用计时口径。

## 仿真演示

每列是一个仿真环境，点击任意预览可打开 **1080p 原速有声录像**。六回均为精选成功案例，预录语音按播放时钟送入识别器。下方的性能对比使用独立实验。

<table>
<tr>
  <th width="33%" align="center">01 · 连续对话</th>
  <th width="33%" align="center">02 · 持物改向</th>
  <th width="33%" align="center">03 · 撤销与重规划</th>
</tr>
<tr>
  <td width="33%" align="center"><strong>LIBERO · Fast-RUA 9B</strong><br>MuJoCo</td>
  <td width="33%" align="center"><strong>RoboTwin 2.0 · GPT-6.3 Astra</strong><br>SAPIEN</td>
  <td width="33%" align="center"><strong>RoboDojo · GPT-6.3 Astra</strong><br>Isaac Sim</td>
</tr>
<tr>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/juice.mp4?raw=true"><img src="docs/media/juice.webp" alt="最先要橙汁"></a><br>
    <strong>最先要橙汁</strong><br>橙汁 → 牛奶 → 橙汁<br>
    <a href="docs/media/juice.mp4?raw=true">01:03 · 中文</a> · <a href="docs/data/juice.json">动作记录</a>
  </td>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/redirect.mp4?raw=true"><img src="docs/media/redirect.webp" alt="单臂持物转向"></a><br>
    <strong>单臂持物转向</strong><br>红块改放右边的盒子<br>
    <a href="docs/media/redirect.mp4?raw=true">00:47 · 中文</a> · <a href="docs/data/redirect.json">动作记录</a>
  </td>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/car.mp4?raw=true"><img src="docs/media/car.webp" alt="放回玩具车"></a><br>
    <strong>放回玩具车</strong><br>再拿洗发水 · 归位误差 0.385 mm<br>
    <a href="docs/media/car.mp4?raw=true">02:16 · 中文</a> · <a href="docs/data/car.json">动作记录</a>
  </td>
</tr>
<tr>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/milk.mp4?raw=true"><img src="docs/media/milk.webp" alt="最先要牛奶"></a><br>
    <strong>最先要牛奶</strong><br>牛奶 → 橙汁 → 牛奶<br>
    <a href="docs/media/milk.mp4?raw=true">01:16 · 中文</a> · <a href="docs/data/milk.json">动作记录</a>
  </td>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/team.mp4?raw=true"><img src="docs/media/team.webp" alt="双臂分工"></a><br>
    <strong>双臂分工</strong><br>红块改放左边，再搬绿块<br>
    <a href="docs/media/team.mp4?raw=true">02:52 · 英文</a> · <a href="docs/data/team.json">动作记录</a>
  </td>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/shampoo.mp4?raw=true"><img src="docs/media/shampoo.webp" alt="放回洗发水"></a><br>
    <strong>放回洗发水</strong><br>再拿玩具车 · 归位误差 0.774 mm<br>
    <a href="docs/media/shampoo.mp4?raw=true">02:12 · 英文</a> · <a href="docs/data/shampoo.json">动作记录</a>
  </td>
</tr>
</table>

两次 LIBERO 对话最后一句“还是拿我最开始说的那个吧”用了同一段录音。RoboTwin 在夹持方块时改口。RoboDojo 在同一场景中放回第一件物品、松手、重新观察，再拿起另一件。表中归位误差为放回后测得的最大位置偏差。

## 串行与流式对比

串行模式等待模型完成整轮回答。流式模式在可执行的动作到达后就能交给控制器。我们关心的是从**改口的首个有声包到新动作开始驱动机械臂**，这段时间包含说话和识别。

[![RoboTwin 的 12 组配对实验中，接管耗时中位数从 6.604 秒降至 4.396 秒](docs/ui/comparison.zh.svg)](COMPARISON.zh-CN.md)

在 RoboTwin 的 12 组配对实验中，接管耗时中位数从 **6.604 秒降到 4.396 秒**，缩短 2.208 秒。每对使用相同模型、初始场景和录音。两组都完成了 12/12 次任务。

整套流式配置还启用了近期画面复用和更简短的数字表达，综合降幅为 **33.43%**。另有 8 对沿用相同会话策略、两边都上传新画面的实验，降幅为 **22.68%**。这两组都没有达到亚秒接管。

[查看逐对结果和统计区间](COMPARISON.zh-CN.md) · [下载 24 条计时记录](docs/data/timings.csv) · [查看方块实测轨迹](docs/data/movement.json)

## 快速开始

### 在本地查看回放

只需 Git、Bash、Python 3.10 或更高版本，以及支持 H.264 和 AAC 的浏览器。离线核验和回放无需 GPU、模型权重或 API 密钥。

```bash
git clone --depth 1 https://github.com/Mosi-AI/Skydive-StreamRUA.git
cd Skydive-StreamRUA
./run.sh verify
./run.sh preview 8127
```

打开 `http://127.0.0.1:8127/`。点击“对齐改口播放”，两段录像都会从各自首次改口前一秒开始。展开“查看语音和模型原文”可逐帧查看动作。切换到“串行对比”，可以按种子重放两条实测轨迹。

### 跑一次真实仿真

以 RoboTwin 为例。参考环境为 Ubuntu 22.04 x86-64，需要 `uv`、CPU 软件渲染环境，以及已登录且可访问 GPT-6.3 Astra 的 Codex CLI。也可按[模型接入](#模型接入)切换到兼容视觉模型。

```bash
export STREAMRUA_HOME="$PWD/.local"
export STREAMRUA_RUNS="$PWD/runs"
./run.sh v04 setup voice
./run.sh v04 setup robotwin
./run.sh v04 run robotwin --seed 0 --lang zh --mode stream --context session
```

`run` 使用预录语音，适合对照实验。改用 `live` 就能在浏览器中发出自己的指令，控制台地址会打印到终端。

```bash
./run.sh v04 live robotwin --lang zh --context steer
```

[安装与环境要求](RUNTIME.zh-CN.md) · [Fast-RUA 与 SAM 3](RUNTIME.zh-CN.md#libero) · [双臂任务与串行复现](RUNTIME.zh-CN.md#robotwin) · [原生 Isaac Sim](RUNTIME.zh-CN.md#robodojo)

## 交互速查

| 想做什么 | 在实时控制台操作 |
| --- | --- |
| 只说一句话 | 授予麦克风权限后按住语音按钮，松开提交。按钮聚焦时也可以按住空格或回车。 |
| 运动中连续改口 | 点击“开启连续收音”，说完一句稍作停顿，再直接说下一句。切换任务时可以引用此前的描述。 |
| 暂时不用语音 | 输入文字并点击“发送”。同一回合的历史会保留。 |
| 取消收音或结束任务 | 按 `Esc` 关闭当前语音输入。要结束仿真，点击“停止本回合”。 |

## 流式控制原理

![语音改口使旧队列失效。模型根据当前观测重新规划，校验通过的新动作接管机械臂。物理仿真返回新观测，评分数据单独记录。](docs/v04/architecture.zh.svg)

以[红色方块改向回合](docs/data/redirect.json)为例。用户在录像第 21.485 秒开口，识别器在第 22.799 秒给出终稿。模型结合新目标和当前观察，生成了这条动作。

```text
MOVE -371.3 -80.3 120 5.2 45 85
```

前三个数是目标位置，单位为毫米。后面依次是偏航角、夹爪驱动百分比和控制步数。第 198 个控制步在第 25.140 秒开始执行它，第 25.370 秒确认转向。**接管和物体转向是两个独立事件。**

1. [语音与会话](streamrua/v04/session.py)为指令分配版本号。插话可以在检测到语音或识别终稿时取消旧推理，过期结果不能启动新动作。
2. [观察与提示](streamrua/v04/perception.py)把当前可用的画面、机器人状态和已发生的对话交给模型。模型可继续请求观察。
3. [仿真执行](streamrua/v04/robotwin/environment.py)校验动作、求解逆运动学并插值。新动作到来前，当前动作可以继续执行或保持末端设定值。
4. [记录与评估](streamrua/v04/metrics.py)分别计算识别、首段输出、首条动作、物理接管和转向时间。评分时再核对夹持、释放与旁物扰动。

## 模型接入

| 路径 | 配置方式 | 当前验证范围 |
| --- | --- | --- |
| Fast-RUA + SAM 3 | LIBERO 原生 Python 工具，可选 `cached`、`vllm`、`sglang` 等后端 | 本页两个连续对话回合使用 Fast-RUA 9B |
| GPT-6.3 Astra | RoboTwin、RoboDojo 默认使用 `--provider codex` | 本页四个持物改向和撤销回合，以及独立配对实验 |
| OpenAI 兼容服务 | `--provider chat` 配合 `STREAMRUA_BASE_URL`，或 `--provider responses` | 提供流式接口适配，实际操作能力取决于模型 |
| 本地视觉模型 | `--provider hf` 或通过常驻网关调用模型 | 可用权重由 `./run.sh v04 models available` 列出，清单不代表任务通过率 |

本地网关支持 Chat Completions、流式返回和按会话中断。部署前请确认所用模型、显存和设备分配。[配置模型、鉴权与多卡服务](RUNTIME.zh-CN.md#模型服务与接口)

## 开发与复现

- **验证当前提交。** `python3 -B tools/check_release.py` 检查本地链接、影片摘要、模型输出与控制步的对应关系，并重算配对统计。
- **分析新实验。** RoboTwin 和 RoboDojo 运行完成后，对输出目录执行 `./run.sh v04 audit "$EPISODE"` 和 `./run.sh v04 metrics "$EPISODE"`。保留完整回合目录才能复核。
- **继续研究。** 当前还需要扩大不同布局下的样本量、补充 LIBERO 同口径串行对照，并验证更低延迟下的操作成功率。所有结果均来自自定义仿真任务，不代表官方榜单成绩或真机表现。

[核验与局限](docs/v04/validation.zh.md) · [实验方法](COMPARISON.zh-CN.md) · [回归测试](RUNTIME.zh-CN.md#测试与复核) · [引用信息](CITATION.cff) · [第三方声明](THIRD_PARTY.md)

## 历史版本

[查看上一版完整仓库](https://github.com/Mosi-AI/Skydive-StreamRUA/tree/0dccd9ffc3138a87d6db0d7af141b43b751a1cbd)，其中保留了 `./run.sh bench` 等旧命令、实验记录和 91 条录像。复现旧实验请使用该提交。本页的仿真命令使用 `./run.sh v04`。

当前版本包含仿真运行环境、模型接入、语音识别和七条精选影片。模型权重和外部仿真资产需单独安装。LIBERO 接入基于 [Fast-RUA](https://github.com/roboterax/Fast-RUA)。
