<div align="center">

# Skydive StreamRUA

**当机械臂听到「先别松手」**

[系统架构](#系统架构) · [八轮早餐任务](#八轮早餐任务) · [接管时间](#接管时间) · [双臂协作与失败案例](#双臂协作与失败案例) · [快速开始](#快速开始) · [English](README.en.md)

<a href="docs/v05/breakfast/breakfast.mp4?raw=true"><img src="docs/v05/demos/hero.webp" width="896" alt="机械臂夹着牛奶，用户在运动途中改口。点击观看完整早餐任务"></a>

**[🌐 在线打开项目交互主页](https://raw.githack.com/Mosi-AI/Skydive-StreamRUA/pzj/homepage/index.html)**　·　[主页源码目录 `homepage/`](homepage/)　·　[主页入口 `index.html`](homepage/index.html)

**[▶ 播放早餐任务 · 01:37](docs/v05/breakfast/breakfast.mp4?raw=true)**　·　[五页交互汇报 HTML](docs/StreamRUA-Report.html)　·　[原始实验数据](docs/data/timings.csv)

</div>

机械臂夹着牛奶，正要放进篮子。你改口让它放到桌上，又说「先别松手」。等你允许它松手，再让它继续刚才的任务，它还能记起最早要收拾的那盒橙汁吗？

**StreamRUA** 在机械臂运动时持续接收语音和视觉反馈。模型可以修改还没执行的动作，也能根据对话和执行记录恢复中断的任务。在下面的早餐仿真中，牛奶最终放在桌上，橙汁进入篮子。

## 系统架构

[![StreamRUA 的语音、视觉、动作队列和控制循环，以及早餐实测第 20 至 44 秒的三条时间线](docs/v05/demos/architecture.zh.svg)](docs/v05/demos/architecture.zh.svg)

1. **听取新指令。** [语音模块](streamrua/v05/hearing.py)按 40 毫秒接收音频。用户插话时，系统先暂缓队列中尚未执行的夹爪指令，给识别和判断留出时间。
2. **核对现场。** [视觉模块](streamrua/v05/evidence.py)缓存 RGB-D 画面与关节读数。模型可以在运动时再看一眼，也可以等动作结束后检查结果。
3. **更新计划。** [动作调度器](streamrua/v05/pipeline.py)逐行校验输出。`APPEND` 追加动作，`REPLACE` 在新动作就绪时替换旧计划，`KEEP` 继续执行，`HOLD` 暂停并保持夹持。
4. **边执行边规划。** [控制循环](streamrua/v05/showcase.py)在第一条完整动作通过校验后就能执行。机械臂仍在运动时，模型可以规划下一段。图中紫色和橙色重叠的部分就是两者同时工作的时间。

## 八轮早餐任务

[观看 LIBERO / MuJoCo 完整录像](docs/v05/breakfast/breakfast.mp4?raw=true) · [逐句解读](docs/v05/breakfast/guide.zh-CN.md) · [模型原文](docs/v05/breakfast/trace.json) · [物理核验](docs/v05/breakfast/audit.json)

这段仿真持续 96.60 秒。系统根据机械臂动作和传感器读数，依次播放八句中文合成语音。模型只能看到已经识别的对话。

| 原片时间 | 用户说了什么 | 观察机械臂的反应 |
| --- | --- | --- |
| 00:00 | 帮我把橙汁放进篮子里。 | 开始整理橙汁。 |
| 00:07 | 诶，先拿牛奶吧。 | 转向正在移动的牛奶。 |
| 00:23 | 对，就是那盒，放进篮子里。 | 夹起牛奶，准备送往篮子。 |
| 00:33 | 算了，牛奶放桌子中间。 | 保持夹持，改变目的地。 |
| 00:41 | 再往左边一点……对，就这儿。 | 将落点向左调整约 55 毫米。 |
| 00:50 | 等等，先别松手。 | 暂缓尚未执行的松爪动作。 |
| 00:53 | 好了，放下吧，继续刚才没做完的事。 | 放下牛奶，恢复整理橙汁。 |
| 01:01 | 对，还是放进篮子里。 | 把橙汁放进篮子。 |

## 接管时间

在 RoboTwin 2.0 中，用户要求机械臂把夹住的红块改送到另一侧。我们从用户改口的首个有声包开始计时，直到新指令首次实际驱动机械臂。

[![12 组配对实验中，串行接管时间中位数为 6.604 秒，流式为 4.396 秒](docs/v05/demos/performance.zh.svg)](COMPARISON.zh-CN.md)

**12 组配对实验中，接管时间中位数从 6.604 秒降至 4.396 秒，缩短 33.43%。** 两组均完成 12 次任务，过期动作启动次数都为零。每对实验使用相同模型、初始布局和录音。

流式配置还复用了近期画面并调整了提示词。另做的 8 组实验固定会话策略、两边都上传新图，接管时间中位数缩短了 **22.68%**。[逐组计时与实验设置](COMPARISON.zh-CN.md) · [计时 CSV](docs/data/timings.csv)

## 双臂协作与失败案例

点击任务名称播放原片，点击结果查看物理核验记录。

| 仿真任务 | 结果 | 发生了什么 |
| --- | --- | --- |
| [双臂分别搬运一盒 · 03:12](docs/v05/demos/team/replay.mp4?raw=true) | [通过](docs/v05/demos/team/audit.json) | RoboTwin 的碰撞预检拒绝了一条路径。模型让另一只手避开，再规划搬运路径。 |
| [放回玩具车，再拿洗发水 · 04:02](docs/v05/demos/car/replay.mp4?raw=true) | [未通过](docs/v05/demos/car/audit.json) | RoboDojo 中成功换了物体，洗发水瓶底抬升 77.50 毫米，低于 80 毫米的要求。 |
| [放回洗发水，再拿玩具车 · 04:31](docs/v05/demos/shampoo/replay.mp4?raw=true) | [未通过](docs/v05/demos/shampoo/audit.json) | 撤销时洗发水抬升 45.41 毫米、前移 17.98 毫米，两项均未达到要求。 |

这三段录像来自独立的仿真回合，和上面的配对计时分开统计。[核验标准与逐项数据](docs/v05/performance.zh-CN.md)

<details>
<summary><strong>展开六段仿真录像、动作记录与核验结果</strong></summary>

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

</details>

## 快速开始

**演示五页汇报**　打开 [StreamRUA-Report.html](docs/StreamRUA-Report.html)，点击文件工具栏的 **Download raw file**，下载后用 Chrome 或 Edge 打开。单独下载时，封面和视频从本仓库加载。完整下载 `pzj` 分支并解压后，打开 `docs/StreamRUA-Report.html` 即可离线演示。

用 ← 和 → 翻页，按 F 全屏、M 打开目录、N 查看讲稿。点击架构图可以放大。第 3 页可以从任意一句开始播放，第 4 页可以逐组查看计时，第 5 页可以切换三段实验。演示默认以 1.25 倍速播放，时间标注按原片计算。

**逐帧查看早餐任务**　在仓库根目录运行以下命令，需要 Bash 和 Python 3.10 或更高版本。

```bash
./run.sh replay 8145
```

用浏览器打开 `http://127.0.0.1:8145/?t=33.50&inspect=1`，即可查看第四句改口时机械臂的动作和模型当时收到的画面。

**实时语音操作**　按[中文运行指南](docs/v05/setup.zh-CN.md)配置语音识别、模型和 RoboTwin 环境后运行以下命令。

```bash
./run.sh live robotwin --lang zh --context steer
```

[模型与部署](RUNTIME.zh-CN.md) · [实验复现](docs/v05/setup.zh-CN.md) · [引用信息](CITATION.cff) · [第三方声明](THIRD_PARTY.md)
