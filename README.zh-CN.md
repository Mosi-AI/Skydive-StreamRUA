<div align="center">

# 🪂 Skydive StreamRUA · v0.4

**机械臂动起来，你还可以改主意。** 让它记起最初的请求、夹着物体换方向，或把拿错的东西放回去。

[English](README.md) · [▶ 播放宣传片](docs/media/trailer.mp4?raw=true) · [六个精选回合](#六个精选回合) · [串行与流式对比](#串行与流式对比) · [本地播放](#本地播放)

<a href="docs/media/trailer.mp4?raw=true"><img src="docs/media/trailer.webp" width="820" alt="点击观看 44 秒有声宣传片，三个仿真环境中的机器人在运动时听懂改口"></a>

**[▶ 44 秒有声宣传片](docs/media/trailer.mp4?raw=true)**　中文原声 · 英文字幕 · 画面标注变速倍率

</div>

## 机器人怎样听懂改口？

- 🎙️ **边动边听。** 机械臂运动时持续识别语音。新指令生效时，旧指令下尚未执行的动作失效。
- 🧠 **记得前面说了什么。** 模型结合对话和历史观察，理解“最开始那个”和“放回刚才的位置”。
- ⚡ **生成一条，执行一条。** 模型给出完整动作并通过校验后即可执行，后续输出继续生成。持物改向时保留夹爪驱动。
- 🔎 **能查到每个动作的来历。** 逐条对照语音、模型原文、实际执行命令和仿真测量值。

## 六个精选回合

点击任意一侧的动图，打开 **1× 原速有声完整版**。这里展示六次成功的物理仿真，后面的速度对比使用单独的配对实验。

### 01　LIBERO · 连续对话

*Fast-RUA 9B · SAM3 · MuJoCo*　最后一句“还是拿我最开始说的那个吧”使用**同一段录音**。把前两次请求的顺序调换，机器人最终放进篮子的物品也要跟着变。

| 橙汁 → 牛奶 → **橙汁** | 牛奶 → 橙汁 → **牛奶** |
| :---: | :---: |
| [![回到最先说的橙汁](docs/media/juice.webp)](docs/media/juice.mp4?raw=true) | [![回到最先说的牛奶](docs/media/milk.webp)](docs/media/milk.mp4?raw=true) |
| [▶ 01:03 · 中文](docs/media/juice.mp4?raw=true) · [动作记录](docs/data/juice.json) | [▶ 01:16 · 中文](docs/media/milk.mp4?raw=true) · [动作记录](docs/data/milk.json) |

### 02　RoboTwin · 持物改向

*GPT-6.3 Astra · SAPIEN / PhysX*　改口时红色方块已经离开桌面。左边看单臂保持夹持并转向，右边看另一只手接着把绿色方块放进另一个盒子。

| 单臂 · 左边 → **右边** | 双臂分工 · 右边 → **左边**，再搬绿块 |
| :---: | :---: |
| [![夹持红色方块时改向](docs/media/redirect.webp)](docs/media/redirect.mp4?raw=true) | [![两只手分别搬运红绿方块](docs/media/team.webp)](docs/media/team.mp4?raw=true) |
| [▶ 00:47 · 中文](docs/media/redirect.mp4?raw=true) · [动作记录](docs/data/redirect.json) | [▶ 02:52 · 英文](docs/media/team.mp4?raw=true) · [动作记录](docs/data/team.json) |

### 03　RoboDojo · 撤销与重规划

*GPT-6.3 Astra · Isaac Sim 5.1*　放回第一件物品、完全松手、重新观察，再拿起第二件物品。场景全程不重置。下方数字为放回后测得的最大位置误差。

| 玩具车 → **洗发水** · 0.385 mm | 洗发水 → **玩具车** · 0.774 mm |
| :---: | :---: |
| [![放回玩具车，拿起洗发水](docs/media/car.webp)](docs/media/car.mp4?raw=true) | [![放回洗发水，拿起玩具车](docs/media/shampoo.webp)](docs/media/shampoo.mp4?raw=true) |
| [▶ 02:16 · 中文](docs/media/car.mp4?raw=true) · [动作记录](docs/data/car.json) | [▶ 02:12 · 英文](docs/media/shampoo.mp4?raw=true) · [动作记录](docs/data/shampoo.json) |

## 串行与流式对比

[![RoboTwin 的 12 组配对实验中，接管耗时中位数从 6.604 秒降至 4.396 秒](docs/ui/comparison.zh.svg)](COMPARISON.zh-CN.md)

从用户改口的首个有声包到新指令开始驱动机械臂，**接管时间中位数缩短了 2.208 秒**。每对使用相同模型、相同初始场景和相同录音。两组各成功 **12/12** 次，流式在 12 对中均更快。

**33.43%** 来自整套配置的变化，其中还包括复用画面和精简提示。另有 8 对保持相同会话策略的实验，按同一口径降幅为 **22.68%**。这两组实验都没有实现亚秒接管。

[查看对比方法与局限](COMPARISON.zh-CN.md) · [24 条计时记录](docs/data/timings.csv) · [方块实际运动轨迹](docs/data/movement.json)

## 本地播放

只需 Python 3.10 及以上版本和浏览器。可以按改口时刻同步播放左右两回，查看模型逐条输出，也可以沿同一时间轴拖动串行和流式两条实测轨迹。

```bash
git clone --depth 1 --single-branch --branch showcase/v04-demos https://github.com/yuhongwei22/StreamRUA.git
cd StreamRUA
./run.sh verify
./run.sh preview 8127
```

在同一台电脑打开 `http://127.0.0.1:8127/?lang=zh`。有些浏览器点击 GitHub 动图会下载 MP4。本地播放器还提供另一种语言的翻译字幕。

[模型与仿真配置](RUNTIME.md) · [宣传片剪辑表](docs/data/cut.json) · [影片校验](docs/data/verification.json) · [核验与局限](docs/v04/validation.zh.md) · [第三方声明](THIRD_PARTY.md)

本分支基于 [Skydive StreamRUA](https://github.com/Mosi-AI/Skydive-StreamRUA)，精简保留仿真运行代码与七条影片。展示使用自定义交互任务，预录语音实际进入识别链路。完整实验存档、模型权重与仿真资产单独保留。
