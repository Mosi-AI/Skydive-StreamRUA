# Following an arm command · 追踪一条机械臂指令

D01–D10 use object poses throughout. The [camera route](CAMERA.md) uses letters from a depth image. D01–D10 全程使用物体位姿。[相机路线](CAMERA.zh-CN.md)中的字母是根据深度图得到的位置编号。

[Home](../README.md) · [中文首页](../README.zh-CN.md) · [CPU replay · 物理回放校验](REPLAY.md) · [D05 input and output](http://127.0.0.1:8080/reference.html?lang=zh#action/D05/2/1) · [Replay record](data/traces/D05.json.gz)

## Camera, measurement and control · 图像、测量与控制

In the assisted D02, D05 and D08 viewer, 185 requests cover eight plan requests and 177 observations. Seven plans took control. One plan and three observations expired. Among 174 evaluated checks, 150 agreed and 24 were inconclusive. No direct conflict was observed. In the wider 19-recording archive, 166 of 268 generated `G` lines reached the arm, 95 were replaced and seven were discarded before takeover. Every XY pair came from a prompt and all six heights were specified. No image-only coordinate accuracy can be inferred from those actions.

真值辅助模式下，四路视频的 185 条记录包含 8 个动作请求和 177 次观察。7 个计划接手，1 个计划和 3 次观察过期。实际参与复核的 174 次中，150 次一致，24 次无法确认，未出现直接冲突。全部 19 段录像中，268 条 `G` 里 166 条参与控制，95 条被替换，7 条在交接前淘汰。XY 复用了提示词所列的坐标，高度取自固定的六个值。这批动作不能证明仅凭图像就能定位。

```bash
./run.sh four-data --verify docs/data
./run.sh inputs "$RUN_DIR" --output "$PRIVATE_DIR/inputs.html" --reviews
```

The first command checks the public data and image pixels. The second writes an offline report for one **private raw** run. Choose a new filename. Omit `--reviews` for commands alone. Keep it private as it contains the typed or transcribed instructions. During a live assisted run, the loopback console also links to `/inputs` for recent commands.

第一条命令核对公开记录与图像像素。第二条从单个**私有原始回合**导出独立 HTML，输出文件必须是新文件。去掉 `--reviews` 只保留用户指令。文件含用户输入和语音转写，请勿公开。真值辅助交互期间，控制台也可以通过 `/inputs` 查看最近的用户请求。

## From token to control · 从 token 核对到控制步

The [command inspector](../tools/origin.py) needs Python 3.10+ with its standard library. Commands run in the checkout root.

[控制步查询](../tools/origin.py)只依赖 Python 3.10 以上版本的标准库。在仓库根目录运行。

```bash
./run.sh trace D05 187
./run.sh trace D03 64
./run.sh trace
```

The first command reports the opening instruction. `source.line` counts from one, while the event log's `index` starts at zero. `source.token_ids` includes the line terminator. `action` contains all seven OSC_POSE inputs. `contacts` is the observation after the step. All nanosecond timestamps are relative to the first active control. The second example shows an explicit resume. The executing version is v3 and the model line still belongs to v1. A pause or clarification has a null source.

第一条命令核对开爪。`source.line` 从 1 开始，事件中的 `index` 从 0 开始。`source.token_ids` 含行尾标识，`action` 是送入 OSC_POSE 的七个数，`contacts` 是执行后的接触状态。纳秒时间戳以首个动作步开始时刻为零点。第二个例子是显式恢复，执行版本是 v3，沿用的模型行来自 v1。暂停和澄清期间动作来源显示为空。

Across all 19 recordings, the inspector matches 3,689 motion tokens from the stock decoder to 401 received lines. Of these, 214 supplied at least one control step. The rest were end markers, discarded calls or lines replaced before execution. Of 6,887 post-settle steps, 6,648 track model lines including 257 after resume. The other 203 and 36 steps are explicit pause and clarification holds. This is a consistency check on saved records. Use `./run.sh reproduce D05` for fresh model inference or `./run.sh replay D05 --all-frames` for a new physics replay after installing the respective dependencies.

19 段记录中，原版解码的 3,689 个动作 token 对应 401 行，其中 214 行实际参与控制。其余是结束标识、被淘汰或在执行前被替换的行。静置后的 6,887 步中，6,648 步跟踪模型行，含显式恢复后的 257 步。其余 203 步为显式暂停，36 步为澄清。此处只核对已保存记录的一致性。安装对应环境后，可用 `./run.sh reproduce D05` 重新推理，或用 `./run.sh replay D05 --all-frames` 重跑物理与相机。

## What changes at handover? · 接管的那一步发生了什么？

Run `./run.sh preview` and open [D01 at step 55](http://127.0.0.1:8080/reference.html?lang=en#action/D01/1/1/55). Turn on **Full precision**, focus the slider and press →. The inspector follows the version that actually controlled the next step. It skips a stale reply in [D08](http://127.0.0.1:8080/reference.html?lang=en#action/D08/1/1/41) and follows the second attempt in [D09](http://127.0.0.1:8080/reference.html?lang=en#action/D09/1/1/62).

运行 `./run.sh preview`，打开 [D01 第 55 步](http://127.0.0.1:8080/reference.html?lang=zh#action/D01/1/1/55)，点**完整精度**，选中滑块后按 →。网页按实际控制步跨版本前进。[D08](http://127.0.0.1:8080/reference.html?lang=zh#action/D08/1/1/41) 会跳过已过时的 v2，[D09](http://127.0.0.1:8080/reference.html?lang=zh#action/D09/1/1/62) 会打开 v2 的第二次推理。

| D01 | Requested · 请求 | Active · 执行 | Fast-RUA · mm | Measured X velocity · 实测 X 速度 (mm/s) | Speed · 合速度 (mm/s) |
| --- | --- | --- | --- | ---: | ---: |
| 55 | v2 | v1 | `G 150 30 237` | +107.87 | 108.6 |
| 56 | v2 | v2 | `G -125 -239 237` | +102.23 | 102.8 |
| 57 | v2 | v2 | `G -125 -239 237` | +74.83 | 76.2 |
| 58 | v2 | v2 | `G -125 -239 237` | +23.94 | 64.3 |
| 59 | v2 | v2 | `G -125 -239 237` | −24.05 | 109.1 |

The waypoint changes at step 56. The gripper keeps its forward velocity while turning. X velocity changes sign at step 59 as lateral motion builds. The official turn metric uses distances to **both** cartons. In [D05](http://127.0.0.1:8080/reference.html?lang=en#action/D05/1/1/139), two distinct programs initially agree on the same lift point. The source changes from inference 1 to 29. The new program then sets the juice down.

第 56 步更换路点时，夹爪仍保持向前的速度。随后侧向运动增大，第 59 步 X 速度变号。正式转向指标同时检查到两盒饮料的距离。[D05](http://127.0.0.1:8080/reference.html?lang=zh#action/D05/1/1/139) 则有不同表现。两个程序此时指向同一个抬升点，来源从第 1 次推理切换至第 29 次，随后新程序把橙汁放回桌上。

## Why does the gripper open at step 187? · 为什么第 187 步才开爪？

In D05, the correction arrives after step 130 while the Panda is lifting the juice. The same Fast-RUA weights select milk and generate a replacement program. The first complete waypoint reaches the controller at step 139. The old version has executed nine more steps. Version 2 starts with step 140. The model is still generating the rest of the program.

D05 在第 130 步后收到改口，夹爪正举起橙汁。Fast-RUA 先选中牛奶，随后生成新的动作程序。第 139 步控制器收到首个完整路点，旧版本多执行了九步。新版本从第 140 步开始接管，此时后续指令仍在生成。

| Program line · 原文 | Request / line · 请求与行索引 | Decoded after edit · 改口至生成 | First applied · 首次执行 |
| --- | --- | ---: | ---: |
| `G 150 30 286` | 29 / 0 | 448.54 ms | [#140](http://127.0.0.1:8080/reference.html?lang=zh#step/D05/140) |
| `G 150 30 98` | 29 / 1 | 622.29 ms | [#148](http://127.0.0.1:8080/reference.html?lang=zh#step/D05/148) |
| `O` | 29 / 2 | 649.35 ms | [#187](http://127.0.0.1:8080/reference.html?lang=zh#step/D05/187) |

A complete line can be received long before execution. The controller tracks the first two points, then checks position and support before it will open the gripper. At step 187 the saved source is `{"seq":29,"index":2,"call":{"op":"open"}}`. The commanded position remains [0.150, 0.030, 0.098] m. The gripper command becomes −1. This is still the juice phase of a request for milk.

收到一行完整指令后，控制器要按顺序执行。前两个点到位，且通过位置和支撑检查后，才能开爪。第 187 步的指令来源是第 29 次推理中索引为 2 的一行。目标坐标仍为 [0.150, 0.030, 0.098] 米，夹爪指令变为 −1。这一步处理的是手中的橙汁，最终要拿的是牛奶。

Open the [step inspector](http://127.0.0.1:8080/reference.html?lang=en#action/D05/2/1/187) with `./run.sh preview`. The first six values are normalized position and rotation inputs to robosuite’s OSC_POSE controller. The seventh operates the gripper. Select **Full precision** to read the recorded vector. Positions in the last column are measured after that step. The thumbnail shows the resulting camera frame. The three images below it are the earlier observation used by Fast-RUA.

运行 `./run.sh preview` 后打开[逐步核查](http://127.0.0.1:8080/reference.html?lang=zh#action/D05/2/1/187)。前六个数值是 robosuite 的 OSC_POSE 控制器接收的归一化平移与旋转输入，第七个数值控制夹爪。点**完整精度**可查看记录的原值。末端位置和缩略图取自执行后，下方三张模型输入图取自推理前。

| Applied step · 执行步 | Model · 模型 | Measured after the step · 执行后实测 |
| --- | --- | --- |
| [187–191](http://127.0.0.1:8080/reference.html?lang=zh#action/D05/2/1/187) | `O` | Both finger pads touch the juice carton · 双指垫仍接触橙汁盒 |
| [192–200](http://127.0.0.1:8080/reference.html?lang=zh#action/D05/2/1/192) | `O` | Some gripper contact remains · 夹爪仍有接触，已不满足双指垫抓持条件 |
| [201](http://127.0.0.1:8080/reference.html?lang=zh#action/D05/2/1/201) | `G 150 30 300` | No gripper contact with either carton · 夹爪已与两盒饮料分离 |

Across the 19 recordings, 6,648 of 6,887 post-settling controls trace back to a generated motion line. The remaining 203 pause and 36 clarification steps hold the pose. After [resume](http://127.0.0.1:8080/reference.html?lang=en#action/D03/3/1/95), the active request is v3 and the saved motion still comes from v1. The inspector checks each compressed trace against its SHA-256 before showing controls.

19 段记录在初始静置后共有 6,887 个控制步，其中 6,648 步可以追溯到模型生成的具体一行。另有 203 步显式暂停和 36 步澄清，由控制器保持位姿。[恢复时](http://127.0.0.1:8080/reference.html?lang=zh#action/D03/3/1/95)执行版本为 v3，沿用的动作来自 v1。网页会先核对压缩轨迹的 SHA-256，再展示控制量。

Run from the repository root with Python 3.10 or later. The following query reads the actual recorded control sources. 从仓库根目录用 Python 3.10 以上版本读取每一行首次应用的步数。

```bash
python3 - <<'PY'
import gzip, json
with gzip.open("docs/data/traces/D05.json.gz") as f:
    trace = json.load(f)
first = {}
for step in trace["steps"]:
    source = step.get("arm")
    if source:
        first.setdefault((source["seq"], source["index"]), step["step"])
edit = next(e for e in trace["events"] if e["event"] == "command" and e["version"] == 2)
for e in trace["events"]:
    if e["event"] == "arm_call" and e["seq"] == 29:
        delay = (e["decoded_ns"] - edit["received_ns"]) / 1e6
        print(f'{delay:8.2f} ms   {e["text"]:18s}', first.get((29, e["index"]), "—"))
PY
```

The end marker `E` has no control step. Rebuild the physics separately with `./run.sh replay D05 --all-frames`. Run the stock model with `./run.sh reproduce D05` to compare the generated tokens. 结束符 `E` 不占控制步。物理重放与模型复算是两项独立检查。

## A correction near the end of a lift · 抬升即将结束时改口

These three MuJoCo frames come from a separate [offline controller test](../tools/late.py) using the two D04 instructions. Each request runs the full 4B checkpoint on the current observations. The test withholds the second program for ten **simulation steps**. CPU generation time is excluded. The wall-clock D04 demo is a separate recording.

下面三帧来自[离线控制测试](../tools/late.py)。测试使用 D04 的两条指令，每条都将当时画面交给完整 4B 重新推理。测试在仿真里将第二段程序延后十个控制步交付，CPU 生成耗时不计入这十步。主页的 D04 实速录像属于独立回合。

| Step 121 · 收到改口 | Step 131 · 交接前 | Step 231 · 放回完成 |
| --- | --- | --- |
| ![Milk above its starting point](data/probes/held/request-121.png) | ![Moving toward the basket under the previous program](data/probes/held/before-switch-131.png) | ![Milk back on the table](data/probes/held/final-231.png) |
| v1 · `G -125 -239 286` | v1 · `G -1 263 286` | v2 · `G -125 -239 300` |

Only 13.60 mm remained in the lift at step 121. The earlier controller would brake here. The new controller can count the next carry if the model has already sent it and the destination agrees with the grasp and task. The fingers stayed closed and the gripper moved 76.97 mm closer to the basket in XY before the switch. At step 132 the new program began with `G -125 -239 286`. It inherited the measured pose, velocity and acceleration. Milk settled within 0.41 mm of its initial XY.

第 121 步离本次抬升终点只剩 13.60 毫米，旧控制器此时会提前制动。新控制器检查已收到的下一行。只有抓持和目标都允许继续搬运，才将那段距离计入制动余量。交接前夹爪保持闭合，水平上向篮子靠近了 76.97 毫米。第 132 步起新程序以 `G -125 -239 286` 接管，衔接当时的位姿、速度和加速度。牛奶放稳后的水平误差不超过 0.41 毫米。

At the end of a carry, the controller may count only the upper part of an already decoded vertical descent. It reserves braking distance above 205 mm. Later lines, an open command and an unverified destination contribute no distance. The next step still checks the physical state before committing.

搬运即将结束时，只有已生成的垂直下降段上部可以计入余量。控制器在 205 毫米以上保留制动距离。改口后才到的旧指令、开爪指令和目的地未通过校验的动作都不能增加余量。执行前仍会用真实状态复核。

[Frames and poses · 画面与位姿](data/probes/held/frames.json) · [4B results · 逐次记录](data/probes/late.json)

```bash
./run.sh late --verify docs/data/probes/late.json --frames runs/held-replay
./run.sh late --threads 6 --output runs/held-fresh
```

The first command uses the simulation environment. The second needs the model environment and the verified weights. Use new output directories. 第一条命令仅需仿真环境。第二条需要模型环境与已校验权重。每次使用新目录。

## Model worker · 推理进程

1. [Dispatch](../streamrua/pool.py) writes one UTF-8 JSON line to the worker pipe followed by the three RGB images. Each buffer is exactly `width × height × 3` bytes. A foreground request carries the instruction, previous task, grasp context and anonymous measurements. Inputs are frozen at the assigned observation. The request has a unique `seq` and a user revision `version`. Background reviews and retries also consume sequence numbers.
2. [The model](../streamrua/model.py) reports `started` on request. After the visual decision it [generates a program](../streamrua/program.py) if movement is required. The first complete instruction travels with `decision.arm_first`. The parent acknowledges its sequence and may cancel an obsolete reply. Subsequent `arm_call` messages contain one complete line each. An `arm_end` carries the token sequence and completion status. A partial line grants no authority.
3. [Gate](../streamrua/runtime.py) validates the latest candidate under the same lock as the physical step. The [arm interpreter](../streamrua/arm.py) checks each line again when it becomes executable. No message from a worker can call `env.step`. Upon a correction the allowed extent of the old program freezes. On handover no later control may carry the old version. An explicit resume can authorize the suspended program under a new version, so track both the control version and the source line.

1. 调度器通过进程管道发送一行 UTF-8 JSON，随后是三张连续 RGB 图。每张图严格占用宽 × 高 × 3 字节。前台请求包含当前指令、前一任务、夹持状态与匿名测量值。观察一经选定就不会被换成后来的画面。`seq` 区分每次推理，含后台复核和重试。`version` 区分用户修订。
2. 模型可在视觉前向开始时报告 `started`。需要运动时，首条完整指令随 `decision.arm_first` 送达。主进程确认序号，可取消已经过时的回复。后续每个 `arm_call` 含一条完整指令，最后的 `arm_end` 带回 token 序列与完成状态。半行坐标不能接管。
3. 交接检查和物理步共用一把锁，解释器在逐行执行前再次检查。仅仿真线程能调用 `env.step`。改口时冻结旧程序可使用的范围，交接后任何新控制都不能属于旧版本。显式恢复可以在新版本下继续已暂停的程序，核查时需同时看控制版本和来源行。

### Rapid edits · 连续改口

In an interactive session the worker sends `before_motion` after scoring the images. The parent replies with the inference sequence number and the latest requested version. If that version is newer, the worker keeps the visual scores, records `cancelled_by` and skips the entire motion decode. The reply cannot supply a coordinate or change the visual choice. A later edit still has to pass both the first-line and commit checks. The scripted D08 comparison deliberately waits for a real first line so it can test a late result.

在交互会话中，工作进程计算完视觉得分后发出 `before_motion`。主进程只回传推理序号和最新请求版本。如果请求已过时，工作进程会保留视觉得分，写入 `cancelled_by`，跳过动作生成。这个接口不能传坐标或更改模型选择。之后到达的改口仍受首行动作和实际提交时的版本检查约束。脚本 D08 保留真实的首行生成，用于测试旧结果晚到。

While the first line is incomplete, the interactive worker checks again after token 1 and every four tokens thereafter. An obsolete request keeps the decoded prefix and the replacing version in the log. It sends zero arm calls. These checks end at the first complete line. An active program can still supply the rest of its motion after a pause and explicit resume.

现场模式还会在第一行未完成时复查版本，从首个 token 开始，每四个 token 检查一次。过时的请求保留已生成的前缀和取代它的版本号，不发动作。第一行完整后结束这项复查，避免误删显式暂停后仍可恢复的动作。

| D08 v2 on CPU · CPU 上重跑第二条指令 | Generated text · 实际生成内容 | Calls sent · 发出动作数 |
| --- | --- | --- |
| Edit at token 1 · 第 1 个 token 时改口 | `G` | 0 |
| 5 | `G -125` | 0 |
| 9 | `G -125 -239` | 0 |
| 13 | `G -125 -239 237` | 0 |
| First complete line at 14 · 生成完整首行 | `G -125 -239 237` + newline | 1 |

The [CPU diagnostic](data/probes/preempt.json) uses the full FP32 checkpoint, recorded images and actual worker pipes. It injects version changes at the specified token counts. The same process then generated all 81 recorded v3 tokens and nine calls. No simulator runs here. The timing does not enter the GPU measurements.

[CPU 诊断](data/probes/preempt.json)使用完整 FP32 权重、录像对应的三张输入图和实际进程管道，在指定 token 处注入新版本。随后同一进程完整生成 v3 的九行程序，81 个 token 全部匹配。这个测试没有驱动仿真，不计入 GPU 耗时。

```bash
./run.sh preempt --verify docs/data/probes/preempt.json
# Full CPU run after model setup · 安装模型后重新推理
./run.sh preempt --threads 6 --output fresh-preemption.json
```

## Local browser · 本机浏览器

Open [the loopback console](http://127.0.0.1:8765/) after `./run.sh live` reports ready. Click the checkpoint name to see the admitted program. Its highlighted row follows the latest completed control. The command at the bottom follows the video frame, which has a display buffer. The two step numbers can differ. The interface is local to one simulation episode.

运行 `./run.sh live`，等准备就绪后打开[本机控制台](http://127.0.0.1:8765/)。点模型名展开当前程序。高亮行对应最近完成的控制步，底栏指令对应已显示的视频帧。显示缓冲会让两个步号存在差异。服务仅供本机单次仿真使用。

Enable **Show versions and display delay** in Preferences to see two different times. The age estimate runs from the start of a server control step to the first animation callback after its image was drawn. The shortest observed round trip estimates the clock offset. The second time runs entirely on this tab's clock. It starts on text submission or microphone release and ends with the first such callback carrying that active version. A receipt alone cannot generate a reading. A revision that never controlled a frame gets none. Each number is labeled with the version that actually appeared. The physical turn may be several steps later.

在偏好设置中勾选**显示版本与画面延迟**，可查看两种时间。画面年龄从服务端控制步开始算到该张画面绘制后的第一次动画帧回调，使用已测最短往返时间估算时钟偏差。第二项完全使用当前标签页的时钟，从提交文字或松开麦克风算到第一次看到该执行版本的帧回调。收到回执不会产生这条计时。被淘汰且未出现在画面里的请求也没有这条计时。界面标出实际出现的版本，物理转向可能还需几步。

Each viewer joins at the latest published frame. The server retains eight packets and advances each reader independently. A reader that falls behind that window sees a step gap. Count the gap even if the next image looks smooth. The publisher targets step start + 210 ms by default. Select `--display-ms 175` or `--display-ms 135` for a shorter buffer. It bounds the next send target to 42–58 ms from the last send. A late render can still miss that target. Neither the arm nor the model waits for the browser.

浏览器从最新已发布帧接入。服务端保留八帧，每个连接独立读取。若连接落后超过这个窗口，步号会跳变，验收时照实计为缺帧。默认发送目标为控制步开始后 210 毫秒，`--display-ms` 也可选 175 或 135 毫秒。相邻两次发送的目标间隔限制在 42–58 毫秒，渲染超时仍可能错过。控制与模型都无需等待网页。

The suggestion bar reads the latest two-pad contact and grasp state from `/state`. For instance, during a return it offers a new request to deliver the held carton. These are text shortcuts. Only an explicit pause bypasses the model. See the [wording trials](../experiments/models/utterances.json).

建议栏从 `/state` 读取最新的双指接触与抓持状态。放回途中可以再次要求把手里这盒送去篮子。建议按钮只发送文字，只有明确暂停会绕过模型。[测试过的说法](../experiments/models/utterances.json)

Escape and `/pause` take priority over an uncommitted edit. From acknowledgement until the next control step applies the pause, `pausing` is true. The server rejects new text, another pause and new recordings during that interval. Your unsent text stays in the browser. Once the arm holds its pose, you can resume or give a different instruction. A transcript that started before the pause cannot resume motion.

Esc 和 `/pause` 优先于尚未执行的改口。服务端收到暂停后，到下一控制步真正暂停前，`pausing` 为真。这段时间内，服务端拒绝新文字、重复暂停和新录音，浏览器保留尚未发送的草稿。机械臂保持姿态后，可以继续或另给指令。暂停之前开始的录音即使迟到，也不能恢复运动。

| Path | Data · 内容 |
| --- | --- |
| `GET /state` | Latest requested and active versions, control step, accepted program and latest observation. 当前请求版本、执行版本、控制步、已接管程序与最近复核。 |
| `GET /frames` | Repeated 4-byte big-endian header length, UTF-8 JSON header and `length` JPEG bytes. 每帧由四字节大端头长度、JSON 头和指定长度的 JPEG 组成。 |
| `POST /command` | Text and the last known request version. The response acknowledges receipt. It does not certify a handover. 发送文字和最近一次请求版本，返回值仅确认收件。 |
| `POST /voice/start`, `/voice/pcm`, `/voice/cancel` | Optional local audio. Ordered 16 kHz mono PCM16 chunks, empty final chunk, 30 s limit. 可选语音按序发送，空块表示结束，最长 30 秒。 |

Send a unique `X-Utterance` on all three voice routes. On press, `/voice/start` takes `X-Request-Version` from the current UI, before waiting for permission. The server rejects a delayed start if another edit has already advanced the version. Number each `/voice/pcm` request in `X-Chunk` from zero, including the last empty chunk. Release before the first sample, lost focus or a typed edit cancels capture. A late permission grant closes its own tracks. Partial captions never enter the action queue.

同一段录音的三个接口共用唯一的 `X-Utterance`。按下按钮时，页面把当时的请求版本通过 `X-Request-Version` 发给 `/voice/start`，同时请求麦克风权限。如果另一条修改先到，服务器拒绝旧版本的录音。每个 `/voice/pcm` 请求用从零开始的 `X-Chunk` 编号，最后的空块也要编号。首个采样前就松手、窗口失焦或提交文字会取消录音。迟到的授权只关闭属于该次录音的音轨。中间字幕不进入动作队列。

The [browser](../streamrua/live.html) and [server](../streamrua/live.py) use a per-session header for writes. Keep the server on loopback and never save that header in public records. For recorded timing use the [two-clock measurement guide](MEASUREMENTS.md#audio-and-browser).

页面与服务端用每次会话独有的请求头校验写入。保持回环地址监听，不要把该请求头写入公开记录。计时详见[双时钟测量方法](MEASUREMENTS.zh-CN.md#语音与浏览器)。
