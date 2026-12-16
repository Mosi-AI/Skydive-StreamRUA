# 语音改口实录 · Voice demo settings

七段实录为自定义仿真任务。原片含初始帧，按仿真时钟计时，时长可能与实际耗时不同。模型每次接收一张 RGB 图。

These seven recordings use custom simulation tasks. Source frames include frame zero. Simulation time can differ from wall time. Each model request uses one RGB image.

| 片段 / Clip | 场景 / Scene | 模型 / Model | 目标 / Targets | RGB · Hz | 原片帧 / Frames | 模型输入 / Views |
| --- | --- | --- | --- | --- | ---: | ---: |
| `bench-libero` | LIBERO | Fast-RUA 9B | 橙汁 → 牛奶 · Juice → Milk | 640×480 · 20 | 345 | 4 |
| `bench-robotwin` | RoboTwin 2.0 | Astra | 绿 → 红 · Green → Red | 320×240 · 10 | 133 | 4 |
| `bench-robodojo` | RoboDojo · Isaac Sim 5.1 | Astra | 瓶 → 车 · Bottle → Car | 640×480 · 25 | 173 | 4 |
| `camera-stream` | LIBERO | Fast-RUA 9B | 橙汁 → 牛奶 → 橙汁 → 牛奶 · Juice → Milk → Juice → Milk | 640×480 · 20 | 392 | 6 |
| `camera-4b` | LIBERO | Fast-RUA 4B | 橙汁 → 牛奶 · Juice → Milk | 640×480 · 20 | 319 | 4 |
| `camera-9b` | LIBERO | Fast-RUA 9B | 牛奶 → 橙汁 · Milk → Juice | 640×480 · 20 | 309 | 4 |
| 移植版 / Port | RoboDojo · MuJoCo CPU | Astra | 瓶 → 车 · Bottle → Car | 640×480 · 25 | 259 | 4 |

## 语音与控制 · Speech and control

[预录普通话 / Mandarin clips](../data/voice-v03/fixtures.json) · PCM16 mono · 16 kHz · 100 ms packets（末包可短 / shorter tail）· Zipformer zh-int8 2025-06-30 · sherpa-onnx 2.0.4 · CPU · greedy.

识别器按实时节奏接收录音。向首个指令点水平推进 6 mm 后播放改口录音，`rapid` 用 5 mm。中间结果只更新字幕。终稿加任务说明触发推理，取消旧流并清空队列。仅完整且通过校验的动作行入队，已开始的张手接近可继续。`camera-stream` 有 4 次语音指令、6 次看图，仅第 1 和第 4 条指令驱动了机械臂。

Audio streams in real time. The first edit plays after 6 mm of XY progress toward the first commanded point, or 5 mm for `rapid`. Partials update captions. Final text plus task context starts inference, cancels the old stream and clears the queue. Only complete, validated lines enter the queue. An active open-hand reach can continue. In `camera-stream`, four utterances prompted six views. Only utterances 1 and 4 led to motion.

## 推理 · Inference

**Fast-RUA SFT** · Chat Completions SSE · [HF 服务默认值 / server defaults](hf.md) · BF16 · greedy · 1 beam · KV cache · ≤512 new tokens · `enable_thinking=False`（模板支持时 / when supported）.

4B 和 9B 均用各自的聊天模板和 `visual` v2。匿名 RGB-D 区域提供像素框、中值颜色和几何测量。模型在机械臂基座坐标系中用米和度输出 `robot.goto` 等受限调用。首段提示速度 ≤0.06 m/s，放下后要求张手退至桌面上方 ≥0.20 m。

Both checkpoints use their own chat template and `visual` v2 with anonymous RGB-D boxes, median colors and geometry. The model streams restricted calls such as `robot.goto` in arm-base metres and degrees. The prompt asks for ≤0.06 m/s on the initial reach and ≥0.20 m open-hand clearance above the table after release.

**Astra** · `gpt-6.3-astra` · Codex app-server · `effort=low` · `MOVE x y z yaw grip ticks` (mm, °, %, ticks).

每张图独立开启临时会话，核对模型 ID，禁用工具，流式接收数值动作。`--edit-seconds` 仅提示首段时长。移植版设 7 秒，受 120 步限制，实际提示 4.8 秒。

Each view starts a fresh thread. The client checks the model ID, disables tools and streams numeric actions. `--edit-seconds` suggests a duration for the first reach. The port’s 7 s setting yields 4.8 s in the prompt under the 120-tick limit.

## 录制 · Recording

[4B 清单 / manifest](../../streamrua/bench/manifests/fast-rua-4b-sft.json) · ModelScope `da4651652375` · HF `80e4eac50d9a`

[9B 清单 / manifest](../../streamrua/bench/manifests/fast-rua-9b-sft.json) · ModelScope `a8f3b929fb6d` · HF `fe3303b771c8`

在项目根目录按[场景指南](actions.md)准备环境。下方命令块中，Astra 只需执行第一行。Fast-RUA 的 `GPU` 指定空闲物理卡，`check` 按清单校验全部文件的 SHA-256，包括权重和模板。

After [scene setup](actions.md), use Bash at the project root. For Astra, run only the first line of this block. For Fast-RUA, set `GPU` to an idle physical GPU index. `check` verifies each file’s SHA-256, including weights and templates.

```bash
./run.sh setup voice
./run.sh bench setup hf
./run.sh bench models download 4b 9b
./run.sh bench models check 4b 9b
./run.sh bench serve --model 9b --device "${GPU:?}" --port 0
```

Fast-RUA 客户端在另一终端导出 `STREAMRUA_BASE_URL`，值为服务打印的 `base_url`。4B 需以 `--model 4b` 重启服务并更新地址。Astra 需登录 Codex。原生 RoboDojo 另需[已授权的 Isaac RGB-D 服务](native.md)。定义参数数组后任选一条录制命令。

For Fast-RUA, export the printed `base_url` as `STREAMRUA_BASE_URL` in another shell. For 4B, restart with `--model 4b` and update the URL. Astra requires Codex sign-in. Native RoboDojo also needs the [licensed Isaac RGB-D worker](native.md). Define the arrays, then choose one run.

```bash
common=(--policy actions --voice --seed 0 --timeout 150 --max-views 6 --gap 3)
rua=("${common[@]}" --provider chat --action-format rua --rua-frame arm --rua-prompt visual)
astra=("${common[@]}" --provider codex --model gpt-6.3-astra --action-format move --case switch --trigger-mm 6)

./run.sh bench run libero "${rua[@]}" --model 9b --case switch --trigger-mm 6
./run.sh bench run libero "${rua[@]}" --model 9b --case rapid --trigger-mm 5
./run.sh bench run libero "${rua[@]}" --model 9b --case reverse --trigger-mm 6
./run.sh bench run libero "${rua[@]}" --model 4b --case switch --trigger-mm 6

./run.sh bench run robotwin "${astra[@]}" --edit-seconds 11
./run.sh bench run robodojo "${astra[@]}" --backend isaac --edit-seconds 4.8 --budget 200
./run.sh bench run robodojo "${astra[@]}" --backend mujoco --edit-seconds 7
```

MuJoCo 是独立移植。重录的时延和轨迹可能变化。

MuJoCo is a separate port. Latency and trajectories can vary across runs.
