<div align="center">

# Skydive StreamRUA

**A high-performance streaming robot agent framework for live speech, continuous dialogue and replanning in motion.**

[简体中文](README.md) · [Quick start](#quick-start) · [Demos](#demos) · [Serial comparison](#serial-vs-streaming) · [Architecture](#streaming-control) · [Models](#models) · [Setup guide](docs/v05/setup.md)

<a href="docs/v05/breakfast/breakfast.mp4?raw=true"><img src="docs/v05/demos/hero.webp" width="896" alt="A robot redirects the milk while listening. Three synchronized tracks show speech, model requests and physical motion."></a>

**[🌐 Open Interactive Project Homepage](https://raw.githack.com/Mosi-AI/Skydive-StreamRUA/pzj/homepage/index.html)** · [Homepage Folder `homepage/`](homepage/) · [Entry `index.html`](homepage/index.html)

**[▶ Clear the breakfast table](docs/v05/breakfast/breakfast.mp4?raw=true)** · 8 spoken turns · 01:37 · Mandarin audio · 1080p at 1×

[Interactive replay](#quick-start) · [Key moments](docs/v05/breakfast/guide.md) · [Model output](docs/v05/breakfast/trace.json) · [Physics audit](docs/v05/breakfast/audit.json)

</div>

## Core features

“Wait, get the milk first.” The arm turns from the orange juice toward the moving carton. You change the destination from the basket to the table, then ask for a small adjustment to the left. When you say “finish what you started,” it remembers the orange juice.

- **Listen while moving.** The browser supports push-to-talk, continuous listening and text. Add a detail, change the destination or ask the robot to hold on before releasing.
- **Remember and replan.** The model resolves references using past speech and actual execution. It decides whether to keep, extend, replace or pause a plan. Stale responses cannot start new actions.
- **Overlap inference and execution.** The model streams a sequence of commands. Execution can begin on the first validated line. The scheduler uses remaining motion and recent response times to request the next block early.
- **Observe continuously.** RGB-D processing runs alongside motion. The model can check timestamped views and joint measurements to correct its own grasp or revise an obstructed path.
- **Join trajectories smoothly.** Compatible moves carry speed across waypoints without changing their positions. Sharp turns, contact and confirmation can still require a stop.
- **Trace model decisions to the robot.** Through Python tools or streamed commands, the model chooses the target, grasp, pose, path, speed and gripper opening. Inspect the source output, observations and physical feedback for each executed action.

## Demos

Each column shows one physics simulator. Open a cover for the **uncut 1080p film with sound** or select Trace to inspect speech, observations and model output. Recorded speech enters recognition packet by packet in real time.

<table>
<tr>
  <th width="33%" align="center">LIBERO · MuJoCo</th>
  <th width="33%" align="center">RoboTwin 2.0 · SAPIEN</th>
  <th width="33%" align="center">RoboDojo · Isaac Sim</th>
</tr>
<tr>
  <td valign="top" align="center">
    <a href="docs/v05/demos/juice/replay.mp4?raw=true"><img src="docs/v05/demos/juice/poster.webp" width="100%" alt="Orange juice came first"></a><br>
    <strong>Orange juice came first</strong><br>
    <a href="docs/v05/demos/juice/replay.mp4?raw=true">01:03 · ZH</a> · <a href="docs/v05/demos/juice/trace.json">Trace</a> · <a href="docs/v05/demos/juice/audit.json">Audit</a>
  </td>
  <td valign="top" align="center">
    <a href="docs/v05/demos/redirect/replay.mp4?raw=true"><img src="docs/v05/demos/redirect/poster.webp" width="100%" alt="Change the destination"></a><br>
    <strong>Change the destination</strong><br>
    <a href="docs/v05/demos/redirect/replay.mp4?raw=true">01:12 · ZH</a> · <a href="docs/v05/demos/redirect/trace.json">Trace</a> · <a href="docs/v05/demos/redirect/audit.json">Audit</a>
  </td>
  <td valign="top" align="center">
    <a href="docs/v05/demos/car/replay.mp4?raw=true"><img src="docs/v05/demos/car/poster.webp" width="100%" alt="Return the car, fetch shampoo"></a><br>
    <strong>Return the car, fetch shampoo · Incomplete</strong><br>
    <a href="docs/v05/demos/car/replay.mp4?raw=true">04:02 · ZH</a> · <a href="docs/v05/demos/car/trace.json">Trace</a> · <a href="docs/v05/demos/car/audit.json">Audit</a>
  </td>
</tr>
<tr>
  <td valign="top" align="center">
    <a href="docs/v05/demos/milk/replay.mp4?raw=true"><img src="docs/v05/demos/milk/poster.webp" width="100%" alt="Milk came first"></a><br>
    <strong>Milk came first</strong><br>
    <a href="docs/v05/demos/milk/replay.mp4?raw=true">01:02 · ZH</a> · <a href="docs/v05/demos/milk/trace.json">Trace</a> · <a href="docs/v05/demos/milk/audit.json">Audit</a>
  </td>
  <td valign="top" align="center">
    <a href="docs/v05/demos/team/replay.mp4?raw=true"><img src="docs/v05/demos/team/poster.webp" width="100%" alt="Two arms, two deliveries"></a><br>
    <strong>Two arms, two deliveries</strong><br>
    <a href="docs/v05/demos/team/replay.mp4?raw=true">03:12 · EN</a> · <a href="docs/v05/demos/team/trace.json">Trace</a> · <a href="docs/v05/demos/team/audit.json">Audit</a>
  </td>
  <td valign="top" align="center">
    <a href="docs/v05/demos/shampoo/replay.mp4?raw=true"><img src="docs/v05/demos/shampoo/poster.webp" width="100%" alt="Return the bottle, fetch the car"></a><br>
    <strong>Return the bottle, fetch the car · Incomplete</strong><br>
    <a href="docs/v05/demos/shampoo/replay.mp4?raw=true">04:31 · EN</a> · <a href="docs/v05/demos/shampoo/trace.json">Trace</a> · <a href="docs/v05/demos/shampoo/audit.json">Audit</a>
  </td>
</tr>
</table>

Both LIBERO conversations end with the same recording, “Get the one I mentioned first.” RoboTwin changes the destination while the block is held. The two-arm example includes a collision check and the model’s decision to move one arm clear. RoboDojo asks the robot to return the first item, release it, look again and pick up another.

Both RoboDojo runs returned the first item and grasped the second. In Mandarin the bottle base fell short of the final lift requirement. In English it fell short of both lift and forward travel at the undo request. Both are marked incomplete. [Check the measurements](docs/v05/performance.md#robodojo-physics-checks)

## Serial vs streaming

How long does a correction take while the robot is already carrying an object? Serial execution waits for the full reply. Streaming can start after one complete command passes validation. The clock runs from **the first audible packet of the correction** to **the first active control tick for the new instruction**.

[![RoboTwin matched pairs. Median time from speech onset to takeover falls from 6.604 to 4.396 seconds.](docs/v05/demos/performance.en.svg)](COMPARISON.md)

The 12 RoboTwin 2.0 pairs matched on model, initial scene and audio. Streaming also allowed recent image reuse and encouraged compact numbers. Median takeover fell from **6.604 s to 4.396 s**, a **33.43%** reduction. Both conditions completed 12/12 tasks. Measured from final recognition, the medians were **4.408 s and 2.314 s**.

The films above are independent custom tasks. In the breakfast example the arm moved during **39.56 of 55.58 seconds** of model requests. The video includes the 1.93-second wait after lifting and the requested pause.

[Pair-level results and interval](COMPARISON.md) · [24 timing records](docs/data/timings.csv) · [Motion and takeover by demo](docs/v05/performance.md) · [Recompute](tools/v05/paired.py)

## Quick start

### Explore a replay

Run from the root of [Skydive StreamRUA](https://github.com/Mosi-AI/Skydive-StreamRUA) with Bash, Python 3.10+ and an H.264/AAC browser. No GPU, weights or credentials are needed for playback.

```bash
./run.sh replay 8145
```

Open `http://127.0.0.1:8145/?lang=en`. Select a turn or use the arrow keys to inspect control samples. Append `&t=15.37&inspect=1` to see request 4 begin while the robot executes request 3. Select “Follow executed action” to highlight the source line.

### Run a simulation

This RoboTwin example uses Ubuntu 22.04, Git, `uv` and an authenticated Codex CLI with access to GPT-6.3 Astra. Speech recognition and rendering can run on CPU. You can also use a compatible [vision service](#models).

```bash
./run.sh setup speech
./run.sh setup robotwin
./run.sh doctor twin
./run.sh check redirect
./run.sh demo redirect
```

`check` decodes the selected recording. `demo` starts a simulation and contacts the model. Each task can be registered once per recording root. Failed and interrupted runs are preserved. For your own instructions, start the live console.

```bash
./run.sh live robotwin --lang en --context steer
```

[Setup and reproduction](docs/v05/setup.md) · [Fast-RUA and SAM 3](RUNTIME.md#libero) · [Dual arms and serial experiments](RUNTIME.md#robotwin) · [Native Isaac Sim](RUNTIME.md#robodojo)

## Interaction guide

| Goal | Control |
| --- | --- |
| Speak once or interrupt repeatedly | Allow microphone access in the live console. Hold the talk button or turn on continuous listening. |
| Switch to text | Type and send a command in the same conversation. |
| Cancel or stop | Press `Esc` to cancel the current utterance. Stop the episode to end the simulation. |
| Inspect a correction | Select a turn in the player and expand “Inspect this instant” for the input image, model output and joint state. |

## Streaming control

![Speech and live vision feed the policy. The arm executes validated lines while the model plans the next block. The timeline comes from the breakfast recording.](docs/v05/demos/architecture.en.svg)

In [Change the destination](docs/v05/demos/redirect/trace.json), the user speaks at 31.31 s and recognition finalizes at 32.61 s. The model replies `REPLACE` and streams its first action.

```text
MOVE -125 -48 115 5.2 54 26
```

The first three values are millimetres, followed by yaw, gripper drive percentage and control ticks. The new command starts at 35.86 s. The full reply arrives at 37.69 s.

1. [Speech and sessions](streamrua/v05/hearing.py) expose only speech already heard. During an interruption, queued grip changes and `GUARD` approaches wait for a decision. Authorized transit can continue.
2. [Perception](streamrua/v05/evidence.py) retains the initial view, current observations and encoders. `NEXT` requests a view in motion. `OBSERVE` waits for the outcome of the preceding actions.
3. [The scheduler](streamrua/v05/pipeline.py) validates complete lines. `APPEND` extends the queue. `REPLACE` switches at the first new command. `KEEP` retains the plan. `HOLD` pauses with the gripper drive retained.
4. [Execution and audit](streamrua/v05/provenance.py) preserve model waypoints through inverse kinematics, speed limits and interpolation. Object ground truth stays in evaluation. Voice, Model and Motion show recognition input, request intervals and measured movement.

## Models

| Model and entry point | Capability | Evidence |
| --- | --- | --- |
| GPT-6.3 Astra · `demo` | Multimodal sessions, action blocks and replanning | Individual films and physics checks above |
| Fast-RUA + SAM 3 | Native LIBERO tools including `robot.find()`, `robot.measure()`, `robot.goto()` and `robot.gripper()` | Fast-RUA 9B completed the conversation task. See [deployment](RUNTIME.md#libero) |
| Compatible vision API | Set `--api-base` and `--model` for Chat Completions with images and SSE | Local interface tests. Verify task performance separately for each model |

[Serving, interrupts and GPU layouts](RUNTIME.md) · [External vision services](docs/v05/setup.md)

## Development and reproduction

- **Verify public data.** `./run.sh verify` checks local links, video digests, speech, model output and control ticks. It recomputes matched timing statistics.
- **Audit your own run.** `./run.sh budget` lists registered tasks. Use `./run.sh audit twin "$EPISODE"` with a complete recording directory. Retain audio, model requests, joint trajectories and physical states.
- **Add an environment.** The [shared loop](streamrua/v05/showcase.py) reuses speech, perception and action protocols across [LIBERO](streamrua/v05/libero/showcase.py), [RoboTwin](streamrua/v05/twin/showcase.py) and [RoboDojo](streamrua/v05/dojo/showcase.py).

[Reproduction and tests](docs/v05/setup.md) · [Measurements and limitations](docs/v05/performance.md) · [Citation](CITATION.cff) · [Third-party notices](THIRD_PARTY.md)
