<div align="center">

# Skydive StreamRUA

**A high-performance streaming robot agent framework · Listen, plan and move at the same time**

[简体中文](README.md) · [Demos](#demos) · [Architecture](#architecture) · [Performance](#performance) · [Quick start](#quick-start) · [Models and API](docs/v05/setup.md)

<a href="docs/v05/breakfast/breakfast.mp4?raw=true"><img src="docs/v05/demos/hero.webp" width="896" alt="A robot redirects the milk while listening. Three synchronized tracks show speech, model requests and measured motion."></a>

**[▶ Clear the breakfast table](docs/v05/breakfast/breakfast.mp4?raw=true)** · 8 spoken turns · 01:37 · Mandarin audio · 1080p at 1×

[Interactive replay](#quick-start) · [Key moments in Chinese](docs/v05/breakfast/notes.md) · [Model output](docs/v05/breakfast/trace.json) · [Physics audit](docs/v05/breakfast/audit.json)

</div>

“Wait, get the milk first.” The arm turns toward the moving carton. As it lifts, you change the destination from the basket to the table and ask for a small adjustment to the left. When you say “finish what you were doing,” it remembers the orange juice.

The three tracks come from one uninterrupted run. **Voice** shows the audio fed to recognition. **Model** covers in-flight requests. **Motion** comes from measured tool and gripper movement. The arm moved during **39.56 of 55.58 seconds** of model requests. The film includes the 1.93-second wait after lifting and the pause after “don’t let go.”

## Core features

- **Plan during execution.** The [scheduler](streamrua/v05/pipeline.py) estimates when to take the next observation from recent first-action delays, control periods and remaining motion. The model can request `NEXT` during motion or `OBSERVE` after contact.
- **Generate a sequence, execute one line at a time.** The [stream parser](streamrua/v05/protocol.py) admits complete commands. The first can start while the rest arrive. The model decides whether to append, replace, keep or pause the plan.
- **Observe continuously.** [Vision and session state](streamrua/v05/model.py) retain timestamped observations. The model can compare its earlier view with the latest available RGB-D, current encoders and pending commands before extending a plan.
- **Join compatible segments.** The [Panda](streamrua/v05/libero/smoothing.py), [dual-arm](streamrua/v05/twin/profile.py) and [X5](streamrua/v05/dojo/transit.py) adapters carry speed across aligned segments when the gripper and motion constraints allow it. Model waypoints stay fixed. Sharp turns, contact and confirmation may require a stop.

## Demos

Six fixed tasks share one streaming loop with one attempt per task. Open a cover for the **uncut 1080p film with sound**, or select Trace to inspect observations, speech and model output. 4 new recordings are available. Pending tasks are excluded from comparisons.

<table>
<tr>
  <th width="50%" align="center">LIBERO · MuJoCo</th>
  <th width="50%" align="center">RoboTwin 2.0 · SAPIEN</th>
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
</tr>
</table>

**RoboDojo · Isaac Sim** runs are pending. The two tasks start with the car and the shampoo bottle respectively. See the [archive](#archive) for v0.4 films.

Both LIBERO runs end with the same recording, “Get the one I mentioned first.” In RoboTwin the red block is already 79 mm up when the destination changes. The two-arm film includes a rejected collision check and the model’s new route. RoboDojo asks the robot to return one object before fetching another.

## Architecture

![The breakfast timeline and control loop. Speech and perception inform the policy. One physics loop executes validated actions and returns observations.](docs/v05/demos/architecture.en.svg)

In [Change the destination](docs/v05/demos/redirect/trace.json), the user speaks at 31.31 s. Recognition finalizes at 32.61 s. Request 4 begins its response with `REPLACE`, followed by `MOVE -125 -48 115 5.2 54 26`. Motion starts at 35.86 s and the response ends at 37.69 s. **The arm is already executing the first line while the model generates the remaining waypoints.**

The [audit](streamrua/v05/provenance.py) links every active control tick to a request, line and utterance version. The model selects the object, path, pose, speed and grip. The simulator validates commands, solves inverse kinematics and integrates physics. Object ground truth stays in evaluation. During speech, queued grip changes and `GUARD` lines wait for a decision. Authorized transit can continue.

## Performance

[![Earlier main and v0.5 compared per task by fraction of model time in motion and time to take over after an edit](docs/v05/demos/performance.en.svg)](docs/v05/performance.md)

**Motion is more continuous. Takeover still takes seconds.** In the RoboTwin redirect with GPT-6.3 Astra on both sides, the arm moved during **38.9% → 66.8%** of request time and the longest pause fell from **3.09 s to 0.63 s**. The delay from final recognition to the new command’s first control tick increased from **2.34 s to 3.25 s**. The task took longer overall. The two-arm case also took longer to respond.

Each task has one archived example and at most one new attempt, with matching audio verified per utterance. LIBERO changed from Fast-RUA 9B to Astra alongside the runtime changes. These custom examples do not establish a general speedup or subsecond takeover.

[Method and results](docs/v05/performance.md) · [Data](docs/v05/demos/comparison.json) · [Recompute](tools/v05/paired.py) · [Separate 12-pair study from v0.4](COMPARISON.md)

## Quick start

Run from a [Skydive StreamRUA](https://github.com/Mosi-AI/Skydive-StreamRUA) checkout containing v0.5. Playback and public verification require Bash, Python 3.10+ and an H.264/AAC browser. No GPU or credentials are required.

```bash
./run.sh v05 verify
./run.sh v05 preview 8145
```

Open `http://127.0.0.1:8145/?lang=en`. Select an utterance, inspect the input and raw output, and step through control samples with the arrow keys. Append `&demo=redirect` to open the red block example.

### Run one demo

Follow the [installation guide](docs/v05/setup.md) for the selected simulator, speech runtime and model access. In this RoboTwin example only the last command starts a simulation. It consumes the single slot for that task even on failure or interruption.

```bash
./run.sh v05 budget
./run.sh v05 doctor twin
./run.sh v05 check redirect
./run.sh v05 demo redirect
```

### Models and API

| Entry point | Usage | Evidence |
| --- | --- | --- |
| `v05 demo` · GPT-6.3 Astra | Authorized Codex CLI with streaming image and text sessions | Individual films and audits above |
| `v05 demo KEY --api-base … --model …` | Chat Completions with images and SSE | Local interface tests only. No external model task result |
| `v04` · Fast-RUA and SAM 3 | Native Python tools, resident model serving and interrupts | Archived 9B films. See the deployment guide for other weights |

[Deployment, API and tests](docs/v05/setup.md) · [Fast-RUA and live microphone](RUNTIME.md) · [Policy protocol](streamrua/v05/steering.py) · [Third-party notices](THIRD_PARTY.md) · [Citation](CITATION.cff)

## Archive

<details>
<summary>Show the original six v0.4 films and trailer</summary>

[![Previous trailer](docs/media/trailer.webp)](docs/media/trailer.mp4?raw=true)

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

</details>

[Previous main · 7d99668](https://github.com/Mosi-AI/Skydive-StreamRUA/tree/7d99668a239d219d40edfdb28998cba1b15a6487) · [Earlier experiments and films](https://github.com/Mosi-AI/Skydive-StreamRUA/tree/0dccd9ffc3138a87d6db0d7af141b43b751a1cbd) · `./run.sh preview 8127` opens the original viewer.
