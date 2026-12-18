<div align="center">

# Skydive StreamRUA

**高性能流式机器人智能体框架 · 边听，边想，边执行**

[English](README.en.md) · [仿真演示](#仿真演示) · [系统架构](#系统架构) · [性能对比](#性能对比) · [快速开始](#快速开始) · [模型与 API](docs/v05/setup.zh-CN.md)

<a href="docs/v05/breakfast/breakfast.mp4?raw=true"><img src="docs/v05/demos/hero.webp" width="896" alt="机械臂夹着牛奶听到改口，底部时间线同步显示语音、模型请求和实际运动"></a>

**[▶ 帮我收拾一下早餐](docs/v05/breakfast/breakfast.mp4?raw=true)**　·　8 轮中文对话　·　01:37　·　1080p 原速有声

[交互回放](#快速开始) · [关键时刻](docs/v05/breakfast/notes.md) · [模型原文](docs/v05/breakfast/trace.json) · [物理核验](docs/v05/breakfast/audit.json)

</div>

“诶，先拿牛奶吧。”机械臂转向移动中的牛奶。夹起来后，你把目的地从篮子改到桌面，又说“再往左边一点”。听到“继续刚才没做完的事”，它还记得最早那盒橙汁。

片中三条时间线来自同一回合。**Voice** 是送入识别器的语音，**Model** 是模型请求在途时间，**Motion** 取自实测末端和夹爪运动。模型请求共持续 55.58 秒，其中 **39.56 秒**机械臂仍在运动。抬升后的 1.93 秒等待和“先别松手”后的停顿也完整保留。

## 核心特性

- **边执行，边推理。** [调度器](streamrua/v05/pipeline.py)根据近期首条动作延迟、控制周期和队列剩余时长决定何时重新取图。模型用 `NEXT` 提前续写，用 `OBSERVE` 等待接触结果。
- **一次生成一段，逐行执行。** [流式协议](streamrua/v05/protocol.py)只接收完整动作。第一行通过校验即可启动，后续行可以继续到达。改口时，主模型决定追加、替换、保持或暂停。
- **持续观察。** [视觉与会话](streamrua/v05/model.py)保留带时间戳的观测。模型结合历史参考、最新可用的 RGB-D、编码器读数和未执行队列，判断下一段是否仍然合适。
- **平滑衔接。** [Panda](streamrua/v05/libero/smoothing.py)、[双臂](streamrua/v05/twin/profile.py)和 [X5](streamrua/v05/dojo/transit.py)在方向、夹爪和运动约束允许时衔接相邻段的速度。保留模型给出的路点，急转、接触或等待确认时仍可减速和停下。

## 仿真演示

六个固定任务共用同一套流式控制流程，每个任务只运行一次。点击封面看 **1080p 原速有声录像**，点击“动作”查阅当时的画面、对话和模型输出。 当前有 4 条新版录像，未运行的项目不计入对比。

<table>
<tr>
  <th width="50%" align="center">LIBERO · MuJoCo</th>
  <th width="50%" align="center">RoboTwin 2.0 · SAPIEN</th>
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
</tr>
</table>

**RoboDojo · Isaac Sim** 待实测。两项任务分别从玩具车和洗发水开始，旧版录像见[历史版本](#历史版本)。

两次 LIBERO 的最后一句使用同一段录音“还是拿我最开始说的那个吧”。RoboTwin 单臂任务在红块已抬起 79 mm 时改口，双臂任务保留了一次碰撞预检拒绝和模型重新选路。RoboDojo 要求先把第一件物品放回原位，再拿第二件。

## 系统架构

![早餐整理实测时间线，语音和感知进入模型，通过校验的动作交给同一个物理执行循环，新的观测返回模型](docs/v05/demos/architecture.zh.svg)

在[持物改向](docs/v05/demos/redirect/trace.json)中，第 31.31 秒用户开口，32.61 秒识别定稿。模型用 `REPLACE` 开始第 4 次请求的回答，第一条动作是 `MOVE -125 -48 115 5.2 54 26`。第 35.86 秒机械臂开始执行，直到 37.69 秒模型才输出完整段。**手在执行第一行，模型还在生成后面的路点。**

[执行记录](streamrua/v05/provenance.py)把每个非保持控制步关联到请求、原始行号和语音版本。模型决定目标、路径、姿态、速度和夹爪指令。仿真器负责校验、逆运动学和物理积分。物体真值只用于事后评分。用户说话时，队列中新的夹爪变化和标记 `GUARD` 的动作暂缓，已获准的平移可以继续。

## 性能对比

[![旧版 main 与 v0.5 按任务对比模型请求期间的运动占比和改口接管秒数](docs/v05/demos/performance.zh.svg)](docs/v05/performance.zh-CN.md)

**连续性提高，接管仍需数秒。** 同用 GPT-6.3 Astra 的 RoboTwin 持物改向中，模型请求期间的运动占比从 **38.9% 升至 66.8%**，最长停顿从 **3.09 秒缩至 0.63 秒**。识别定稿到新动作首个控制步从 **2.34 秒增至 3.25 秒**，整段任务也更长。双臂任务同样出现接管变慢。

每项只有一条旧记录和最多一次新版运行，输入语音逐句校验。LIBERO 从 Fast-RUA 9B 切换到 Astra，模型与执行策略同时发生了变化。结果仅描述自定义仿真样例，尚未实现亚秒接管。

[测量方法与逐项结果](docs/v05/performance.zh-CN.md) · [计时数据](docs/v05/demos/comparison.json) · [重算脚本](tools/v05/paired.py) · [旧版独立的 12 对实验](COMPARISON.zh-CN.md)

## 快速开始

在包含 v0.5 的 [Skydive StreamRUA](https://github.com/Mosi-AI/Skydive-StreamRUA) 仓库根目录运行。回放和公开记录核验只需 Bash、Python 3.10+ 和支持 H.264/AAC 的浏览器，无需 GPU 或密钥。

```bash
./run.sh v05 verify
./run.sh v05 preview 8145
```

打开 `http://127.0.0.1:8145/`。选一句语音跳转，展开模型输入和原始输出，按左右方向键逐个检查控制步。加上 `?demo=redirect` 可直接看持物改向。

### 运行一个演示

先按[安装与复现](docs/v05/setup.zh-CN.md)准备所选环境、语音识别和模型访问权限。以下以 RoboTwin 为例，前三行不启动仿真，最后一行会消耗该任务唯一一次运行机会。失败或中断也会留下记录。

```bash
./run.sh v05 budget
./run.sh v05 doctor twin
./run.sh v05 check redirect
./run.sh v05 demo redirect
```

### 模型与 API

| 入口 | 适用范围 | 验证情况 |
| --- | --- | --- |
| `v05 demo` · GPT-6.3 Astra | 已获授权的 Codex CLI，流式图文会话 | 见上方逐条录像和审计 |
| `v05 demo KEY --api-base … --model …` | 支持图片和 SSE 的 Chat Completions 服务 | 已做本地接口测试，外部模型未做完整任务验证 |
| `v04` · Fast-RUA 与 SAM 3 | 原生 Python 工具、常驻模型服务和打断接口 | 旧版 9B 录像独立保留，其他权重见部署指南 |

[模型部署、API 与测试](docs/v05/setup.zh-CN.md) · [Fast-RUA 服务与实时麦克风](RUNTIME.zh-CN.md) · [动作协议](streamrua/v05/steering.py) · [第三方声明](THIRD_PARTY.md) · [引用](CITATION.cff)

## 历史版本

<details>
<summary>展开 v0.4 的六个原始演示与宣传片</summary>

[![旧版宣传片](docs/media/trailer.webp)](docs/media/trailer.mp4?raw=true)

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

</details>

[旧版 main · 7d99668](https://github.com/Mosi-AI/Skydive-StreamRUA/tree/7d99668a239d219d40edfdb28998cba1b15a6487) · [更早的实验和录像](https://github.com/Mosi-AI/Skydive-StreamRUA/tree/0dccd9ffc3138a87d6db0d7af141b43b751a1cbd) · 仍可用 `./run.sh preview 8127` 打开原播放器。
