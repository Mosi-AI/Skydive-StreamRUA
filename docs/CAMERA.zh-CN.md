# v0.1 历史记录 · Fast-RUA 看到了什么，怎样控制机械臂

[English](CAMERA.md) · [项目首页](../README.zh-CN.md) · [四卡历史回放](http://127.0.0.1:8080/history.html?lang=zh) · [四卡原速](media/legacy-camera-stream-real.mp4) · [四卡纯文字](media/camera-fleet.mp4) · [18 秒交接定格](media/camera-focus.mp4) · [单卡 14 秒实速](media/camera-live.mp4)

本文记录 v0.1 的相机实验。四卡回放使用 4 份本地 Fast-RUA-9B-SFT 副本，模型选择区域字母，控制器用首帧深度定位。新版实录见[当前演示首页](http://127.0.0.1:8080/?lang=zh)。

## 四卡历史回放里，哪张卡在控制机械臂？

运行 `./run.sh preview`，打开[四路并行时刻](http://127.0.0.1:8080/history.html?lang=zh&at=peak)。下方六条轨道里，第一条是用户最新请求，最后一条是机械臂已采用的动作。中间四条色块表示各副本正在计算。点击色块可看输入图、提示词和当时已到达的输出。

[这次文字与语音混合输入的运行](data/camera/mixed/trace.json)中，第一句与最后一句由脚本打字。第 6.028 秒和第 18.278 秒开始，程序把[换成牛奶](../assets/relay/v2.wav)和[放回原处](../assets/relay/v3.wav)两段合成测试音频按原速送入本地语音识别器。录音结束后又分别经过约 130 和 152 毫秒，最终文字才发给 Fast-RUA。识别中的临时字幕不会触发切换。

| 查看位置 | 模型与机械臂当时分别做了什么 |
| --- | --- |
| [第三句](http://127.0.0.1:8080/history.html?lang=zh&at=v3) | 转写正确。GPU 6 把“放回原处”误解为“送进篮子”。随后收到新文字，旧计划 `BACK D, SEND A A` 未通过检查，第 422 步被丢弃，执行 0 步。 |
| [四路同时推理](method.zh.svg) | GPU 4、5 各用一张新图复核 v2。GPU 6 正在为 v3 看图，GPU 7 读四句对话。四个进程的模型调用在主机时钟上重叠 35.668 毫秒。 |
| [模型选择](http://127.0.0.1:8080/history.html?lang=zh&at=vision#io) | GPU 7 把“最开始那盒”理解为橙汁，再看[第 412 步的彩色图和特写](data/camera/mixed/15.webp)，输出 `G A`。区域 D 的 XY 来自程序处理的首帧深度。 |
| [首行](http://127.0.0.1:8080/history.html?lang=zh&at=line) → [交接](http://127.0.0.1:8080/history.html?lang=zh&at=commit) | 第四句送达后 846.864 毫秒，主机收到 `MOVE D 270`。在第 430 步首次执行，距第四句 851.425 毫秒。这之前机械臂沿 v2 走了 17 步。 |

[44 秒慢看](media/legacy-camera-stream.mp4)和[原速](media/legacy-camera-stream-real.mp4)来自同一场运行，均保留全部 766 张相机画面。慢看版只调整播放时间，语音段仍为原速。[控制日志](data/camera/mixed/trace.json)记录了实际时间，重跑时延和并行窗口会随机器负载变化。仅有最新版有效动作通过检查后才交接，四张卡不对同一个控制步投票。

安装仿真和语音环境后，可以在仓库根目录用 CPU 复核这次演示。

```bash
./run.sh score-camera --public mixed
(source tools/env.sh && python3 -B -m tools.check_mixed)
python3 -B tools/draw_method.py --check
./run.sh playback
```

## 另一场实验 · 四句均为文字

下文的 `relay` 使用纯文字输入。它的第三句被正确理解，第四句在第 428 步接手。片中没有语音，计时与上面的混合输入回合分别记录。

在仓库根目录运行 `./run.sh preview`，进入[第 413 步](http://127.0.0.1:8080/camera.html?lang=zh#relay/peak)。点选某张卡，下面会展开这次请求的相机图、文字、模型回答和词元。逐点暂停便于从改口走到交接。大画面跟着机械臂走，小图保留推理使用的那一帧。展开的记录允许回看后来才收到的完整回答，实时色块只按当时的进度变化。

## 怎样看交接慢放

运行 `./run.sh preview` 后打开[逐点回放](http://127.0.0.1:8080/handover.html?lang=zh&pause=1#410)，也可以直接看 [52 秒无声视频](media/camera-decisions.mp4)。左侧是同一回合的仿真相机画面。右侧只列出每次调用变化的内容和模型输出。首帧特写由仿真相机的深度图分区得到，字母按种子打乱。“牛奶”“橙汁”“篮子”是给观众看的图例。输入里没有这些物体的名称与字母对照表，也没有仿真器提供的目标坐标。

- 选[再次改口](http://127.0.0.1:8080/handover.html?lang=zh&pause=1#410)。GPU 7 收到四句对话，模型补全成一句新指令。再选[选出物品与终点](http://127.0.0.1:8080/handover.html?lang=zh&pause=1#421)，展开窗口下的“完整提示词与示例”，可以核对这句话如何随图交给视觉调用。
- 对照[首行到达](http://127.0.0.1:8080/handover.html?lang=zh&pause=1#line)和[控制权交接](http://127.0.0.1:8080/handover.html?lang=zh&pause=1#428)。前者重复显示第 427 步画面并更新收件时间，后者才是 v4 的第一个控制步。查看实际动作可以展开 `env.step` 的七个分量。
- 底部竖线跟随播放器，可以双向拖动。上面四个 GPU 色条表示当时正在生成的阶段，视频中保留上一组输入输出供阅读。点击色块看这次计算的问题，点 GPU 看对应画面中的那一组。动作只列出当时已收到的完整行。
- [剪辑时钟](data/camera/pacing.json)逐帧绑定原始记录。第 401 至 769 步全部保留，改口窗口减速并在 15 个决策点留出阅读时间，末段搬运 4 倍速。比较延迟要用[原速回放](http://127.0.0.1:8080/camera.html?lang=zh#relay/peak)和记录的单调时钟。

## 四张卡如何接住一次临时反悔

[完整回合](data/camera/relay/trace.json)只重置一次场景。四张 RTX 4090 各驻留一份独立的 BF16 Fast-RUA-9B-SFT。新消息到达时，调度器把对话交给空闲副本。各副本有独立的模型状态，所有副本共用一个机械臂控制入口。

| 步数 | 收到的文字 | 实际结果 |
| --- | --- | --- |
| 12 | 把橙汁放进篮子里。 | v1 第 13 步启动，夹起橙汁 |
| 146 | 换成牛奶。 | v2 第 163 步接手，先把橙汁放回去，再夹起牛奶 |
| 406 | 先把手里的放回原处。 | v3 已分发，还在生成时又收到一条消息，没执行过 |
| 409 | 还是把最开始要的那盒放进篮子里。 | v4 判断最开始要的是橙汁，第 428 步接手 |

第 413 步，机械臂还在按 v2 的 `MOVE A 275` 移向篮子。此时有四路模型调用重叠。下表的返回结果是事后查到的。该步仍在计算，不能提前使用结果。

| 卡号 | 当时在做什么 | 实际输入摘要 | 返回 |
| --- | --- | --- | --- |
| 4 | 复核 v2 | [第 404 步图像](data/camera/relay/12.webp)，夹持 D，把牛奶放进篮子里 | `D A`，丢弃 |
| 5 | 复核 v2 | [第 405 步图像](data/camera/relay/13.webp)，同一任务、更新的画面 | `D A`，丢弃 |
| 6 | 读图处理 v3 | [第 406 步图像](data/camera/relay/14.webp)，夹持 D，把牛奶放回原处 | `D D`，没有提交控制 |
| 7 | 理解 v4 | 按顺序输入上表四条中文消息，这一步只读文字 | `把橙汁放进篮子里。` |

[并行时间记录](data/camera/overlap.json)取四个进程中“输入张量就绪至生成结束”的单调时钟区间，交集为 **53.684903 毫秒**。这个值只表示四张不同卡上的模型调用同时在进行，不能据此推断每个 CUDA 内核的占用率。为了观察并行，本片特意在 404、405 步连续发起复核，并允许旧请求完成。后面的同机对照用的是另一套复核计划，允许提前截断旧生成。

### 最后一次改口后

| 距收到 v4 | 记录 |
| --- | --- |
| 0.13 ms | 调度器把 v4 分给 7 号卡。渲染[第 409 步画面](data/camera/relay/15.webp)的同时即可开始理解文字。 |
| 226 ms | 收到模型补全的“把橙汁放进篮子里。”，视觉调用使用这句文字和同次改口绑定的图。 |
| 505 ms | 视觉模型返回 `G A`。这一轮 G 是橙汁，A 是篮子。 |
| 704 ms | 同一副本给出 `BACK D, SEND G A`，先放回牛奶，再送橙汁。 |
| 900 ms | 收到第一整行 `MOVE D 270`。D 的平面坐标由深度图测得，为 (−123.8, −237.8) mm。270 mm 由模型写出。 |
| [902 ms](http://127.0.0.1:8080/camera.html?lang=zh#relay/19) | 检查通过，控制器从当前位姿、速度和加速度接上新轨迹。等待期间 v2 继续走了 18 步。从第 428 步起只有 v4 控制机械臂。 |
| 1,002 ms | v3 返回的旧结果被丢弃。 |
| 2,218 ms | 完整动作序列收齐。此时新动作已经执行了一秒多。 |
| 2,411 ms | 复核返回 `G A`。这次使用[第 447 步画面](data/camera/relay/16.webp)，核对的内容是物品与目的地。 |

[独立重放](../streamrua/camera/score.py)核对了 757 个动作步和 758 帧。橙汁已松爪并由篮子支撑，牛奶距初始位置 1.38 mm。17 次可采纳的复核全部一致。另有两次旧复核和 v3 的请求被丢弃。短片选取 386–461 步，在九个时刻定格。全程版保留原时间戳，两部都没有旁白。

[混合四卡实验](http://127.0.0.1:8080/camera.html?lang=zh#parallel/peak)里，三份 9B 负责决策和复核，一份 4B 把计划写成动作。最后一条消息第 416 步发出，1,031 毫秒后接手。55 次复核中有两次在松爪已开始后出现分歧，下一次闭爪前已重新确认。这一回合最多两路调用同时进行。[短间隔连续改口](http://127.0.0.1:8080/camera.html?lang=zh#burst/peak)最多三路。这两条较早的记录从输入预处理前开始计时。[核验工具](../tools/camera_parallel.py)保留这些口径差异。

## 单卡上的连续改口

一张卡上的一个副本一次只能处理一路推理。控制器在另一个进程里，因此可以边推理边执行机械臂动作。[14 秒实录](data/camera/rapid/trace.json)的三条消息都是脚本在指定仿真步发送。真人也能从浏览器走同一条队列。

| 距第一次改口 | 输入或模型返回 | 机械臂 |
| --- | --- | --- |
| 改口前 | 用户要求把橙汁放进篮子里。9B 看[首帧](data/camera/rapid/1.webp)返回 `G A`。 | v1 夹着橙汁去篮子 |
| [0 ms](http://127.0.0.1:8080/camera.html?lang=zh#rapid/4) | “换成牛奶。”和第 146 步画面进入队列。 | v1 |
| 400 ms | 视觉回答 `D A`。 | v1 |
| [500 ms](http://127.0.0.1:8080/camera.html?lang=zh#rapid/6) | “先把手里的放回原处。”绑定第 156 步画面。 | v1 |
| [603 ms](http://127.0.0.1:8080/camera.html?lang=zh#rapid/7) | v2 已生成七个词元，第一行 `MOVE G 270` 完成。检查版本后截断。 | v1，v2 未控制任何一步 |
| 914 ms | 视觉返回 `G G`，重复字母表示送回原位。 | v1 |
| [1,115 ms](http://127.0.0.1:8080/camera.html?lang=zh#rapid/9) | 收到并接受 `MOVE G 278`，后续指令继续流入。 | v3 接手 |
| [1,967 ms](http://127.0.0.1:8080/camera.html?lang=zh#rapid/10) | 新画面的复核也给出 `G G`。 | v3 |

从第二次改口到接手用了 615 毫秒，其间 v1 走了 12 步。独立重放验证 275 步、276 帧，橙汁距初始位置 0.641 mm。表内毫秒取整。

### 模型究竟读了什么

[视觉提示词的固定部分](../streamrua/camera/policy.py)说明怎样识别字母、按什么顺序回答、如何处理改口和歧义。视觉调用只收到一张组合 RGB 图和文字。图的上半部分是这次取图的全景，下面是第一帧自动分出的各区域特写。上述单卡案例最后一次改口的视觉提示词以这几行结束。

```text
Gripper: holding G.
Previous user request: 把橙汁放进篮子里。
Previous user request: 换成牛奶。
User: 先把手里的放回原处。
```

模型回答 `G G`。动作调用只读文字，包括工具用法、五个使用其他字母的示例以及最后一句 `Holding G, goal G G:`。下面是实际输出。

```text
MOVE G 278
MOVE G 95
OPEN
MOVE G 265
END
```

在该回合，G 对应首帧深度测出的 (150.1, 30.4) mm。模型写字母和毫米高度，第一行在控制器中换算成 (0.1501, 0.0304, 0.278) 米。持物下降时，腕力传感器检测到支撑可提前结束下降。松爪仍需模型的 `OPEN`。点击网页的“当前位置、腕力与七维控制量”可检查每步送进 `env.step` 的数字。

在另一条[真值辅助 D02 录像](http://127.0.0.1:8080/four.html?lang=zh&pause=1#D02/cue/6)中，`G 150 30 237` 的 G 是移动操作码，后面三个数分别是 XYZ 毫米坐标。D01–D10 全程提供物体位置和接触信息。详见[辅助协议](PROTOCOL.md)和[四种模式对照](MEASUREMENTS.zh-CN.md)。

## 从仿真直接读取了什么

| 来源 | 可用信息 | 用途 |
| --- | --- | --- |
| MuJoCo 相机 | 每步 640 × 480 RGB，初始深度、相机位姿和内参 | 观察桌面、一次性测量位置 |
| 仿真机械臂 | 末端位姿、手指位置、腕力 | 估计速度、加速度、夹持和支撑，跟踪轨迹 |
| [图像处理](../streamrua/camera/sensors.py) | 工作区内高于桌面、面积和高度符合阈值的所有连通区域，字母打乱 | 生成首帧特写，通过可见顶面推算 XY |
| Fast-RUA | 对话、夹持估计、带字母特写的画面、工具定义和示例、前序模型回答 | 选物品和目的地、规划顺序、生成动作、用新画面复核 |
| [控制器](../streamrua/camera/control.py) | 字母与平面位置的映射、机械臂状态、模型动作和版本 | 检查工作空间与格式，平滑接轨，输出平移、旋转和夹爪控制量 |
| [事后评分](../streamrua/camera/score.py) | 具名物体位姿、接触关系、期望结果 | 回合结束后在另一个仿真实例里验证结果 |

仿真提供精确的标定和合成深度。提示词示例给出常见抓取高度和持物切换的操作方式。模型输入没有物体坐标表、实例掩码、接触标签、任务成功标志或评测答案。特写旁只标字母。网页和视频中的物品名称是给人看的注释。

区域特写从首帧固定下来，后续全景会变化。物品被挪走后，首帧位置可能已经不准。遮挡、物品挨在一起、倾斜和夹爪误测都会影响结果。持物字母来自上一次闭爪位置和 5 至 75 mm 的指间开度。这里验证的是一张仿真桌上的工具调用，轨迹跟踪由笛卡尔控制器完成，不涉及实体硬件或直接预测电机力矩。

## 改口时如何处理输入和控制权

- **直接读图**（`direct`）把最多四条最近消息、夹持估计和本次图片一起交给视觉模型。动作模型接收它选择的字母对。复核在新图上重新提问。
- **先补全再读图**（`resolved`）让模型把多轮对话补全成一句。把这句话交给视觉调用，再把视觉结果直接交给动作调用。复核会在更新的画面上重复前两个阶段。
- **分步规划**（`planned`）先让模型把改口补全为一句独立指令，再由视觉调用选择物品和目的地。另一次模型调用生成 `BACK G, SEND D A` 这样的短计划，最后把短计划转换成动作行。复核会重新补全指令并读图。[查看补全的文字](http://127.0.0.1:8080/camera.html?lang=zh#online/4)。程序没有饮料名称到位置的查找表。
- **复核**将新画面的视觉回答与当前目标比较。后续一致的复核可消除冲突。若冲突仍在，禁止开始新的开合爪。乱序返回的旧画面不能推翻更新的检查。复核本身不能证明物体已经抓稳。模型输出 `Q` 或无效计划会终止相机实验。真值辅助版另有澄清流程。
- **交接**将待处理的版本和正在执行的版本分开。新消息可覆盖还在排队的请求。启用 `--preempt` 后，过期推理在下一个决策回答或完整动作行的边界结束。已批准的可逆轨迹继续。新动作必须从符合当前夹持状态的有效 `MOVE` 开始。沿不同路径运动时以当前位姿、速度和加速度平滑接轨。等待期间不能执行旧版的下一次开合爪，不能越过安全下降边界。用尽可逆路程仍未接上就记录失败。显式暂停单独处理。
- **推理与缓存**由常驻工作进程、独立渲染和完整动作行流式下发组成。CUDA Graph 加速视觉和解码。每个副本可复用完全一致的静态指令前缀，包含注意力 KV 和混合模型的循环状态。默认路径重新计算对话、新图、动态夹持句和模型回答。[4B](data/camera/predictions-4b.json) 和 [9B](data/camera/predictions-9b.json) 的 CPU 对照共 27 个请求、442 个输出词元。优化路径与原版贪心解码逐词元一致，复用 2,304 个前缀词元。这项测试检查一致性，GPU 延迟另测。

## 单卡实测

[持物改口](data/camera/series.json)和[连续改口](data/camera/interruptions.json)使用单张 RTX 4090、一份已预热的 BF16 Fast-RUA-9B-SFT。第一次改口在第 146 步，第二次若有则在第 156 步。每轮重新初始化，前一组轮遍三种方法的六种排列，后一组交替先后次序。保留全部尝试。耗时从**最后一条**文字送达算到新版本第一步，六个样本的最近秩 p95 就是最大值。

| 处理方式 | 通过 | 接手中位数 | p95 |
| --- | --- | --- | --- |
| 分步规划 | 5/6 | 1,112 ms | 1,228 ms |
| 直接决策，空闲后取图 | 6/6 | 875 ms | 971 ms |
| 直接决策，改口时取图 | 6/6 | 773 ms | 1,095 ms |
| 连续改口，旧版继续生成 | 0/6 | 无交接 | 无交接 |
| 连续改口，截断旧版 | 6/6 | 603 ms | 728 ms |

分步规划有一轮在交接后[复核发生分歧](http://127.0.0.1:8080/camera.html?lang=zh#conflict/12)，耗时仍计入。提前取图降低了中位数，最慢的一次却更久。旧版继续生成时，没有一次在[下降边界](http://127.0.0.1:8080/camera.html?lang=zh#bound/6)前接手。截断组的最长步间隔为 134.971 ms。控制目标为 20 Hz，部分步超时。这些少量试验不能估计泛化成功率。

[定位实验](http://127.0.0.1:8080/camera.html?lang=zh#points)对比直接预测归一化像素与选择深度分区。像素误差和桌面毫米误差是两个不同的量。[23 道视觉问答](http://127.0.0.1:8080/camera.html?lang=zh#models)只检查选出的字母对。严格匹配为 4B 19/23、9B 23/23、35B 19/23。其中 6 道持物问题只用了两张不同画面。35B 没有控制本次 RGB-D 回合。[模型环境与复测命令](../experiments/models/README.md)。

## 对调最初两句话会怎样

[交互对照](http://127.0.0.1:8080/choices.html?lang=zh#original/7)让两次实验都以“先把手里的放回原处”“还是把最开始要的那盒放进篮子里”结束。若第一句要橙汁，机械臂就送橙汁。若第一句要牛奶，结果变成牛奶。再改字母分配，回答随之改变。四次独立重放全部完成。选择哪件物品的答案没有提前传给模型。脚本负责发送指令和规定发送步数，评分器在回合结束后使用预期物品名。

| 首先要的饮料 | 编号种子 34 | 编号种子 97 |
| --- | --- | --- |
| 橙汁 | [G A](data/camera/juicefirst/trace.json) | [C G](data/camera/juiceagain/trace.json) |
| 牛奶 | [D A](data/camera/milkfirst/trace.json) | [D G](data/camera/milkagain/trace.json) |

## 末次改口的 9B 同机对照

[逐轮检查](http://127.0.0.1:8080/camera.html?lang=zh#performance)中，计时从收到第 4 句开始，到新版本首次调用仿真控制为止。先测四卡，再测单卡。控制器、场景和八次指定复核保持一致。两种输入准备顺序在六组内交替。下表每行六次，最近秩 p95 等于最大值。

| 工作进程 | 准备方式 | 中位数 | p95 | 通过 |
| --- | --- | ---: | ---: | ---: |
| [单卡](data/camera/scaling-1.json) | 先备图 | 1,070 ms | 1,153 ms | 6/6 |
| [四卡](data/camera/scaling-4.json) | 先备图 | 1,017 ms | 1,087 ms | 6/6 |
| 单卡 | 备图时读对话 | 916 ms | 980 ms | 6/6 |
| 四卡 | 备图时读对话 | 840 ms | 926 ms | 6/6 |

单卡的第 3 句全部在队列里被第 4 句覆盖。四卡每次都将两条指令发往不同副本。两组都没有执行 v3。[预试](data/camera/scaling-probe.json)另计，定期复核与第 405 步的强制复核冲突，12 次中 9 次按协议失败。正式实验只用固定的八个复核步。慢放影片使用另一种发卡安排，保留过期推理以展示四路重叠。

[另一组 12 次](data/camera/scaling-route.json)都开着四卡、对话与备图重叠和过期截断。同一副本单独生成搬运计划时，末次接手中位数 925 ms，最大 953 ms。直接从视觉选择写动作时，中位数 713 ms，最大 733 ms。两种路径各通过 6/6。控制周期目标 50 ms，实测超过 100 ms 的间隔分别有 4 次和 1 次。结果只适用于这四句和这套仿真。

### 4B 写动作时保留单独的规划

单独一次本地浏览器试验中，虚拟麦克风送入相同的普通话录音，转写成“不对改拿牛奶”。在 9B 选出目标后，4B 直接写动作曾带着橙汁向牛奶移动，触发受力保护。新增的[动作检查](../streamrua/camera/session.py)会在当前物品尚未放回时拒绝移向另一件物品的指令。复测在第 179 步拒绝了错误行。两次均按失败记录。9B 明确写出归还与再取的计划后，4B 按计划写动作的那次在第 178 步接手，重放核验 544 步、545 帧，牛奶入篮，橙汁距原位 1.814 mm。浏览器输入日志只保留在运行机器。这几次个例不代表成功率。

### 解码时延和一致性

`--engine stream` 是 GPU 默认路径。`--engine lookup` 仅在运动生成阶段从本次提示词和已有输出中提出候选词元，由同一模型按因果顺序核验。每个块至多 6 个词元，校验通过后才能送出对应动作行。下面在同一张空闲 RTX 4090 上重放完整动作提示，每条提示正反顺序各一对。首行和完整响应分开计时，均为中位数。

| 提示集 | 每种解码次数 | 首行，常规 / 候选 | 完整响应，常规 / 候选 | 两种解码输出相同的提示 |
| --- | ---: | ---: | ---: | ---: |
| [4B](data/camera/lookup-4b.json) | 32 | 122 / 129 ms | 658 / 412 ms | 16/16 |
| [9B](data/camera/lookup-9b.json) | 48 | 171 / 163 ms | 1,020 / 556 ms | 24/24 |
| [9B 新对话](data/camera/lookup-dialogue.json) | 24 | 171 / 135 ms | 1,486 / 975 ms | 10/12 |

4B 在首组一条提示上，两种 BF16 解码都与历史 FP32 录像不同。新对话集里，同一 9B 模型两次把 `MOVE C 98` 写为 `MOVE C 96`，各自复测都重复该差异。整回合仍可成功。默认路径保持逐词元生成。更早的完整响应不保证第一行或接手更早到达。

### 同一句对话换图复核时，能复用什么

`--engine history` 在每个副本上只留一份当前轮文字补全的输入状态，包含注意力 KV、卷积状态和循环状态。命中后从相同的输入预填充结果重新解码，回答和图片都要重新计算。会话、版本、未填充的输入词元必须完全一致。给新指令或换进程时，只可能复用固定前缀。动态解码回退、调用中断或无效输入会放弃这份快照。详见[缓存边界](../streamrua/camera/history.py)。

[独立物理重放与逐次记录](data/camera/history.json)覆盖上面四次对话重跑。36 次文字补全中 20 次不能复用动态输入，16 次命中，共复用 1,928 个输入词元，包含固定部分。12 次命中随后重新读入新画面，4 次在旧版文字返回后遇到改口而截断。与先运行的标准组相同位置、相同输入词元的 16 次调用相比，文字首词元中位数从 51.167 ms 变为 7.183 ms，完整文字从 196.204 ms 变为 149.026 ms。四轮中每条补全与对照组的输出词元都一致。两组分批运行。这些数字只计文字补全，无法据此推算总体控制延迟。

## 本地复现

先看[系统要求](../README.zh-CN.md)。下面各段都在仓库根目录执行。检查随附记录不需要权重或 GPU，物理重放需要仿真环境。输出目录请使用新名字。

```bash
./run.sh setup sim
./run.sh doctor
./run.sh test
./run.sh camera-parallel
./run.sh score-camera --public relay
./run.sh score-camera --public conflict --expect-failure
./run.sh verify-cameras --physics
./run.sh grounding verify --physics
./run.sh vision-pairs
./run.sh camera-report docs/data/camera/series.json
./run.sh camera-report docs/data/camera/interruptions.json
./run.sh scaling-report docs/data/camera/scaling-route.json
./run.sh camera-lookup docs/data/camera/lookup-dialogue.json
./run.sh camera-history docs/data/camera/history.json
./run.sh camera-decisions handover-film --lang zh
```

实速控制需空闲的 RTX 4090。把示例卡号换成你有权使用的设备。分配器会检查显存、计算进程和利用率，工作进程还会在首次使用前复查。只使用 4B 的场合可以跳过 9B 下载。

```bash
./run.sh setup model
./run.sh weights --download
python3 experiments/models/download.py 9b --download
export STREAMRUA_GPUS=0,1,2,3
export STREAMRUA_FUSED_DELTA=on
STREAMRUA_FUSED_DELTA=on ./run.sh camera '把橙汁放进篮子里。' \
  --turn 146 '换成牛奶。' --turn 406 '先把手里的放回原处。' \
  --turn 409 '还是把最开始要的那盒放进篮子里。' \
  --gpus 4 --vision 9b --actor 9b --clock wall --strategy planned \
  --early-text --review-every 42 --check 404 --check 405 --budget 1100
```

这段命令复现四路同时推理影片的运行条件。因墙钟、进程调度和负载变化，重跑时的重叠毫秒数、交接步和结果可能变化。运行结束后，用 `./run.sh score-camera 运行目录 --expect juice` 事后评分。期望结果不会传给执行模型。要复现混合四卡，把 `--actor` 改成 `4b`，最后一条消息改到第 416 步，使用 `--review-every 6 --preempt`，去掉 `--early-text` 和两条 `--check`。若只有两张空闲卡，`--vision 9b --actor 4b --gpus 2 --clock wall` 会让两种模型各用一张卡。

单卡的两次示例分别用 `--expect return`、`--expect milk` 评分。

```bash
./run.sh camera '把橙汁放进篮子里。' --turn 146 '换成牛奶。' \
  --turn 156 '先把手里的放回原处。' --vision 9b --actor 9b \
  --strategy direct --clock wall --gpus 1 --review-every 42 --preempt
./run.sh camera '把橙汁放进篮子里。' --turn 26 '换成牛奶。' \
  --vision 4b --actor 4b --strategy direct --clock wall --gpus 1 --review-every 36
```

浏览器控制台使用启动后打印的回环地址。只要文字时可省略语音安装和 `--voice`。按住说话时，本地普通话识别只把定稿文字送到指令队列。浏览器测试使用虚拟麦克风，按原速播放已有测试录音的一段，尚未测试实体麦克风。

```bash
./run.sh setup voice
./run.sh camera --port 0 --voice --vision 9b --actor 9b --gpus 1 \
  --clock wall --strategy direct --review-every 36 --preempt
```


用 CPU 测试大模型决策和小模型写动作时，需为两份 FP32 权重预留足够主存。步进模式每秒播放 20 个仿真步，省略等待推理的时间。[早期换盒](http://127.0.0.1:8080/camera.html?lang=zh#swap/3)保留第一版补全提示词。[一次指代失败](http://127.0.0.1:8080/camera.html?lang=zh#ambiguous/3)后调整了提示词，[重试](http://127.0.0.1:8080/camera.html?lang=zh#repeat/3)保留改后的完整输入。

```bash
./run.sh camera '把橙汁放进篮子里。' --turn 146 '换成牛奶。' --check 167 \
  --vision 9b --actor 4b --strategy planned --gpus 0 --clock step
```

单卡试验汇总各要求完整的六组。以下示例使用不同的输出目录。视频命令读取随附回合，按日志重新绘制。

```bash
./run.sh camera-series carry-batch
./run.sh camera-report carry-batch --output carry-results.json --workers 4
./run.sh camera-series interrupt-batch --study interrupt
./run.sh camera-report interrupt-batch --output interrupt-results.json --workers 4
./run.sh camera-predict 4b pred-4b --threads 6
./run.sh vision-pairs --rerun 9b --output answers-9b.jsonl
./run.sh camera-live film-one --lang zh
./run.sh camera-fleet film-four --lang zh
```

在准备好两种模型和四张授权空闲卡后，可用以下命令重跑多卡对照。批次使用新目录，按顺序运行。本机重测两组对话时，让两个批次使用同一组卡。两组都重新做物理重放。

```bash
./run.sh camera-scaling four-gpus --gpus 4
./run.sh camera-scaling one-gpu --gpus 1
./run.sh camera-scaling two-paths --gpus 4 --schedule route
./run.sh scaling-report four-gpus --output four.json --workers 4
./run.sh scaling-report one-gpu --output one.json --workers 4
./run.sh scaling-report two-paths --output paths.json --workers 4
./run.sh camera-dialogue orders
./run.sh camera-dialogue orders-history --engine history
./run.sh camera-history orders-history --reference orders --workers 4 --output reused.json
./run.sh camera-lookup motion-4b --run 4b
./run.sh camera-lookup motion-9b --run 9b
./run.sh camera-lookup motion-extra --run 9b --dialogue
```

浏览器采集的私人音频和操作日志只留本机。导出器只接收脚本发送的可检查回合。仿真画面所用资产见[第三方说明](../THIRD_PARTY.md)。
