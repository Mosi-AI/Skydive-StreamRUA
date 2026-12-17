<div align="center">

# Skydive StreamRUA

**A streaming robot agent framework for spoken interruptions, continuous dialogue and task replanning.**

[简体中文](README.md) · [Quick start](#quick-start) · [Demos](#simulation-demos) · [Serial vs streaming](#serial-vs-streaming) · [Architecture](#how-streaming-control-works) · [Models](#model-integration) · [Runtime guide](RUNTIME.md)

<a href="docs/media/trailer.mp4?raw=true"><img src="docs/media/trailer.webp" width="820" alt="A simulated robot changes direction mid-carry, recalls an earlier request and returns an object"></a>

[Watch the 44-second film](docs/media/trailer.mp4?raw=true) · Mandarin audio · English captions · Speed changes marked

</div>

## Key features

A robot is carrying a block to the left. You say, “Wait, put it on the right!” It needs to hear the correction, maintain its grip and plan from its current position. Skydive StreamRUA keeps recognition, visual observations, model inference and physical control running within one conversation.

- **Interrupt during motion.** Use push-to-talk, hands-free speech or text. When a new request takes effect, queued commands from the previous request expire.
- **Use feedback across turns.** The model can refer to earlier dialogue, measure objects, ask for fresh images and respond to execution results.
- **Execute complete commands as they arrive.** With the line-based protocol, the model can keep generating while the robot starts a validated action.
- **Let the model choose the motion.** Fast-RUA calls Python tools. In RoboTwin and RoboDojo the model can specify a target pose, gripper setting and move duration for each command.
- **Trace a correction.** Follow the model output, discarded commands, control steps and simulated feedback. Serial and streaming runs use the same clock definitions.

## Simulation demos

Each column shows one environment. Open a preview for the **1080p recording at 1× speed with sound**. These are six selected successes. The recognizer received prerecorded speech at playback speed. The timing study uses separate trials.

<table>
<tr>
  <th width="33%" align="center">01 · Con&shy;tinu&shy;ous Con&shy;ver&shy;sa&shy;tion</th>
  <th width="33%" align="center">02 · Change the Des&shy;ti&shy;na&shy;tion</th>
  <th width="33%" align="center">03 · Undo and Replan</th>
</tr>
<tr>
  <td width="33%" align="center"><strong>LIBERO · Fast-RUA 9B</strong><br>MuJoCo</td>
  <td width="33%" align="center"><strong>Robo&shy;Twin 2.0 · GPT-6.3 Astra</strong><br>SAPIEN</td>
  <td width="33%" align="center"><strong>Robo&shy;Dojo · GPT-6.3 Astra</strong><br>Isaac Sim</td>
</tr>
<tr>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/juice.mp4?raw=true"><img src="docs/media/juice.webp" alt="Orange juice comes first"></a><br>
    <strong>Orange juice comes first</strong><br>Juice → Milk → Juice<br>
    <a href="docs/media/juice.mp4?raw=true">01:03 · Man&shy;darin</a> · <a href="docs/data/juice.json">Trace</a>
  </td>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/redirect.mp4?raw=true"><img src="docs/media/redirect.webp" alt="One arm changes direction"></a><br>
    <strong>One arm changes di&shy;rec&shy;tion</strong><br>Red block from left to right bin<br>
    <a href="docs/media/redirect.mp4?raw=true">00:47 · Man&shy;darin</a> · <a href="docs/data/redirect.json">Trace</a>
  </td>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/car.mp4?raw=true"><img src="docs/media/car.webp" alt="Put the toy car back"></a><br>
    <strong>Put the toy car back</strong><br>Sham&shy;poo next · 0.385 mm<br>
    <a href="docs/media/car.mp4?raw=true">02:16 · Man&shy;darin</a> · <a href="docs/data/car.json">Trace</a>
  </td>
</tr>
<tr>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/milk.mp4?raw=true"><img src="docs/media/milk.webp" alt="Milk comes first"></a><br>
    <strong>Milk comes first</strong><br>Milk → Juice → Milk<br>
    <a href="docs/media/milk.mp4?raw=true">01:16 · Man&shy;darin</a> · <a href="docs/data/milk.json">Trace</a>
  </td>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/team.mp4?raw=true"><img src="docs/media/team.webp" alt="Two arms split the task"></a><br>
    <strong>Two arms split the task</strong><br>Red to the left, green to the right<br>
    <a href="docs/media/team.mp4?raw=true">02:52 · English</a> · <a href="docs/data/team.json">Trace</a>
  </td>
  <td width="33%" valign="top" align="center">
    <a href="docs/media/shampoo.mp4?raw=true"><img src="docs/media/shampoo.webp" alt="Put the shampoo back"></a><br>
    <strong>Put the sham&shy;poo back</strong><br>Toy car next · 0.774 mm<br>
    <a href="docs/media/shampoo.mp4?raw=true">02:12 · English</a> · <a href="docs/data/shampoo.json">Trace</a>
  </td>
</tr>
</table>

Both LIBERO runs end with exactly the same audio asking for “the first one.” In RoboTwin the gripper is already carrying the block when the destination changes. RoboDojo measures the first item’s maximum return error as the second one is picked up. Each scene runs continuously.

## Serial vs streaming

Serial execution waits for the entire model response. Streaming starts with the first validated action. Our primary clock runs **from the first audible packet of a correction to the first control step driven by the new request**, including speech and recognition.

[![RoboTwin median takeover time drops from 6.604 s to 4.396 s across 12 matched layouts](docs/ui/comparison.en.svg)](COMPARISON.md)

Across 12 paired RoboTwin layouts, median takeover fell from **6.604 to 4.396 seconds**, saving 2.208 seconds. Each pair matched on model, initial state and audio. Both conditions completed 12/12 tasks.

The **33.43%** reduction includes image reuse and more concise numeric formatting. A separate eight-pair comparison using the same session policy and fresh images on both sides measured **22.68%**. All takeovers in both studies exceeded one second.

[Paired results and interval](COMPARISON.md) · [24 timing rows](docs/data/timings.csv) · [Measured block motion](docs/data/movement.json)

## Quick start

### Inspect the recordings

Use Git, Bash, Python 3.10+ and a browser that plays H.264 and AAC. Verification and replay run locally without model weights, a GPU or API credentials.

```bash
git clone --depth 1 https://github.com/Mosi-AI/Skydive-StreamRUA.git
cd Skydive-StreamRUA
./run.sh verify
./run.sh preview 8127
```

Open `http://127.0.0.1:8127/?lang=en`. Select **Play at correction** to start both movies one second before their respective first corrections. Expand **Inspect voice and model output** to step through the recording. The comparison view replays both measured trajectories by seed.

### Run a simulation

The RoboTwin example uses Ubuntu 22.04 x86-64, `uv`, software rendering and a signed-in Codex CLI with access to GPT-6.3 Astra. See [model integration](#model-integration) for other providers.

```bash
export STREAMRUA_HOME="$PWD/.local"
export STREAMRUA_RUNS="$PWD/runs"
./run.sh v04 setup voice
./run.sh v04 setup robotwin
./run.sh v04 run robotwin --seed 0 --lang zh --mode stream --context session
```

The `run` command uses recorded prompts for reproducible experiments. Use `live` to speak or type in the browser. The terminal prints the console address.

```bash
./run.sh v04 live robotwin --lang en --context steer
```

[Installation](RUNTIME.md) · [Fast-RUA and SAM 3](streamrua/v04/libero) · [RoboTwin control](streamrua/v04/robotwin) · [Isaac Sim worker](tools/v04_dojo_server.py)

## Interaction guide

| Goal | Live control |
| --- | --- |
| Issue one instruction | Allow microphone access and hold the talk button. Release it to submit. Space and Enter also work while that button has focus. |
| Change the task while the arm moves | Enable hands-free mode. Pause between requests and refer to earlier observations or instructions. |
| Type a correction | Enter the request and select Send. The current episode stays active. |
| Cancel input or end the episode | Press `Esc` to close audio capture. Use the stop button to end the episode. |

## How streaming control works

![A correction invalidates queued actions. The model issues a new command from the current robot state and receives fresh observations. Scoring stays offline.](docs/v04/architecture.svg)

In the [red block run](docs/data/redirect.json) the speaker started correcting the robot at 21.485 s. ASR finalized the request at 22.799 s. The model produced the following command.

```text
MOVE -371.3 -80.3 120 5.2 45 85
```

The first three values specify the target position in millimeters, followed by yaw, gripper drive percentage and control ticks. Control step 198 started at 25.140 s. The direction change was confirmed at 25.370 s. **Takeover and physical reversal are measured separately.**

1. [Speech and session handling](streamrua/v04/session.py) assigns each request a revision. Speech onset or final recognition can cancel inference. Stale results cannot start new moves.
2. [Observation and prompting](streamrua/v04/perception.py) supplies the current view, robot state and dialogue so far. The model can request another observation.
3. [Execution](streamrua/v04/robotwin/environment.py) validates commands, solves inverse kinematics and interpolates motion. Until takeover, the active command can continue or hold its final setpoint.
4. [Measurement](streamrua/v04/metrics.py) separates recognition, first output, first action, takeover and turning. The scorer also checks grasp stability, release and disturbance to nearby objects.

## Model integration

| Route | Configuration | Evidence in this branch |
| --- | --- | --- |
| Fast-RUA + SAM 3 | Native LIBERO Python tools with backend options including `cached`, `vllm` and `sglang` | Both selected conversations use Fast-RUA 9B |
| GPT-6.3 Astra | Default RoboTwin and RoboDojo adapter, `--provider codex` | Four selected runs and independent paired experiments |
| Compatible API | `--provider chat` with `STREAMRUA_BASE_URL`, or `--provider responses` | Streaming adapters. Task performance depends on the model |
| Local vision models | `--provider hf` or a resident gateway | `./run.sh v04 models available` lists checkpoint manifests. Each task needs separate evaluation |

The local gateway exposes Chat Completions, streaming and per-session cancellation. Check device allocation and available memory before serving a model. [Deployment and API notes](RUNTIME.md)

## Development and reproducibility

- **Check a release.** `python3 -B tools/check_release.py` verifies links, video digests, model text and command correspondence, then recalculates the paired statistics.
- **Inspect a new experiment.** Retain the complete RoboTwin or RoboDojo episode directory. Run `./run.sh v04 audit "$EPISODE"` and `./run.sh v04 metrics "$EPISODE"`.
- **Open questions.** Larger samples across layouts, comparable serial LIBERO trials and the success rate at lower latencies remain open. These custom simulation tasks do not establish official benchmark scores or real-world performance.

[Verification](docs/v04/validation.md) · [Experiment design](COMPARISON.md) · [Regression tests](RUNTIME.md) · [Citation](CITATION.cff) · [Third-party notices](THIRD_PARTY.md)

## Previous version

The [earlier release](https://github.com/Mosi-AI/Skydive-StreamRUA/tree/0dccd9ffc3138a87d6db0d7af141b43b751a1cbd) includes the original `./run.sh bench` commands, experiment records and 91 videos. Use that revision to reproduce earlier runs. The commands on this page use `./run.sh v04`.

This release includes the simulation runtime, model adapters, speech recognition and seven selected films. Weights and external simulator assets are installed separately. The LIBERO integration uses [Fast-RUA](https://github.com/roboterax/Fast-RUA).
