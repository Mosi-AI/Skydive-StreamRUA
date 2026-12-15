# Following an arm command · 追踪一条机械臂指令

[Home](../README.md) · [中文首页](../README.zh-CN.md) · [D05 input and output](http://127.0.0.1:8080/?lang=zh#action/D05/2/1) · [Replay record](data/traces/D05.json.gz)

## Why does the gripper open at step 187? · 为什么第 187 步才开爪？

In D05, the correction arrives after step 130 while the Panda is lifting the juice. The same Fast-RUA weights select milk and generate a replacement program. The first complete waypoint reaches the controller at step 139. The old version has executed nine more steps. Version 2 starts with step 140. The model is still generating the rest of the program.

D05 在第 130 步后收到改口，夹爪正举起橙汁。Fast-RUA 先选中牛奶，随后生成新的动作程序。第 139 步控制器收到首个完整路点，旧版本多执行了九步。新版本从第 140 步开始接管，此时后续指令仍在生成。

| Program line · 原文 | Request / line · 请求与行索引 | Decoded after edit · 改口至生成 | First applied · 首次执行 |
| --- | --- | ---: | ---: |
| `G 150 30 286` | 29 / 0 | 448.54 ms | [#140](http://127.0.0.1:8080/?lang=zh#step/D05/140) |
| `G 150 30 98` | 29 / 1 | 622.29 ms | [#148](http://127.0.0.1:8080/?lang=zh#step/D05/148) |
| `O` | 29 / 2 | 649.35 ms | [#187](http://127.0.0.1:8080/?lang=zh#step/D05/187) |

A complete line can be received long before execution. The controller tracks the first two points, then checks position and support before it will open the gripper. At step 187 the saved source is `{"seq":29,"index":2,"call":{"op":"open"}}`. The commanded position remains [0.150, 0.030, 0.098] m. The gripper command becomes −1. This is still the juice phase of a request for milk.

收到一行完整指令后，控制器要按顺序执行。前两个点到位，且通过位置和支撑检查后，才能开爪。第 187 步的指令来源是第 29 次推理中索引为 2 的一行。目标坐标仍为 [0.150, 0.030, 0.098] 米，夹爪指令变为 −1。这一步处理的是手中的橙汁，最终要拿的是牛奶。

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

## Local browser · 本机浏览器

Open [the loopback console](http://127.0.0.1:8765/) after `./run.sh live` reports ready. Click the checkpoint name to see the admitted program. Its highlighted row follows the latest completed control. The command at the bottom follows the video frame, which has a display buffer. The two step numbers can differ. The interface is local to one simulation episode.

运行 `./run.sh live`，等准备就绪后打开[本机控制台](http://127.0.0.1:8765/)。点模型名展开当前程序。高亮行对应最近完成的控制步，底栏指令对应已显示的视频帧。显示缓冲会让两个步号存在差异。服务仅供本机单次仿真使用。

The suggestion bar reads the latest two-pad contact and grasp state from `/state`. For instance, during a return it offers a new request to deliver the held carton. These are text shortcuts. Only an explicit pause bypasses the model. See the [wording trials](../experiments/models/utterances.json).

建议栏从 `/state` 读取最新的双指接触与抓持状态。放回途中可以再次要求把手里这盒送去篮子。建议按钮只发送文字，只有明确暂停会绕过模型。[测试过的说法](../experiments/models/utterances.json)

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
