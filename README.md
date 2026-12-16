# Skydive StreamRUA

**Change the instruction while the robot is moving.** Watch the arm change course, then inspect the model output that moved it.

[简体中文](README.zh-CN.md) · [v0.3 code](https://github.com/yuhongwei22/StreamRUA/tree/feat/streamrua-v03-model-actions) · [Run a demo](#run-a-demo) · [Model server and API](#model-server-and-api)

<p align="center">
<a href="docs/media/bench-libero-en.mp4?raw=1"><img width="232" alt="LIBERO · Orange juice to milk" src="docs/media/bench-libero-en.webp"></a>
<a href="docs/media/bench-robotwin-en.mp4?raw=1"><img width="232" alt="RoboTwin · Green to red cube" src="docs/media/bench-robotwin-en.webp"></a>
<a href="docs/media/bench-robodojo-en.mp4?raw=1"><img width="232" alt="RoboDojo · Shampoo to toy car" src="docs/media/bench-robodojo-en.webp"></a>
</p>

<p align="center"><a href="docs/bench/showcase/StreamRUA-Sync.html?raw=1"><b>Download the synchronized replay</b></a> &nbsp;·&nbsp; <a href="docs/bench/showcase/actions-evidence.json">Model output and control steps</a></p>

Open the downloaded HTML offline. Start at the edit, step through all three recordings and click a command to see its camera input, raw text and execution interval. The loops above compress time. Click a panel for the full motion with the original waits.

| Simulation | Text | Action | Control | Turn | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| LIBERO · 4B | 0.57 | 2.12 | **2.15** | 2.51 | Milk in basket, stable for 29 ticks |
| RoboTwin · Astra | 4.05 | 4.25 | **4.27** | 4.39 | Red cube up 11.52 cm, held 15 ticks |
| RoboDojo · Astra | 5.65 | 5.82 | **6.08** | 6.77 | Toy car up 10.12 cm, native success |

Each row is a selected run with a scripted text edit. Times measure seconds from the edit to the first text, first complete action, first control tick and confirmed turn. The arm was still moving on the old approach when each new action took over. We measured the turn from two consecutive steps toward the new object. [Timing, failures and controls](docs/bench/actions.md#evidence) · [All 24 executed commands](docs/bench/showcase/actions-evidence.json)

## What the model controls

The model sees an unmarked camera image, calibrated RGB-D measurements, the current robot state and the instruction. It chooses the coordinates, wrist orientation, gripper opening and sequence. Here is part of the **actual Fast-RUA-4B-SFT reply** after switching to milk.

```python
robot.goto((0.476,-0.238,0.105), speed=0.10)
robot.gripper('close')
robot.goto((0.476,-0.238,0.300), speed=0.15)
robot.goto((0.601,0.262,0.300), speed=0.15)
robot.goto((0.601,0.262,0.120), speed=0.10)
robot.gripper('open')
```

RoboTwin and RoboDojo use six numbers per action. On RoboTwin, Astra sent `MOVE -167.5 -37.2 24 19.3 0 10` to close its fingers. The first three numbers are millimetres, then come yaw in degrees, jaw opening in percent and duration in control ticks.

- **Stream as the robot moves.** A complete valid line can start before the reply ends. The model can ask for another image with `OBSERVE`. In the LIBERO clip, 7 of 10 commands began before their respective replies finished.
- **Change course during approach.** Each edit cancels older inference and clears pending moves. The active open-hand reach can continue until the replacement is ready. Once follow-up motion begins, edits lock for that grasp.
- **Check what actually happened.** The interpreter accepts a limited set of literal [Fast-RUA](https://github.com/roboterax/Fast-RUA) calls or numeric moves. It never executes model-generated Python. Generic pose conversion, reference speed limits, kinematics and simulator controls track the request. Named object poses stay in the scoring and audit path. There is no automatic grasp, retry or recovery.

## Models and environments

| Path | What we tested |
| --- | --- |
| LIBERO-Object · MuJoCo · Panda | Fast-RUA 4B passed **6/6** scenarios in a fixed suite, including reverse, no edit, rapid edits, recall and a second layout. All six replayed in fresh physics. In the reverse test, the new command took over after the first reach ended. |
| RoboTwin 2.0 · SAPIEN / PhysX | GPT-6.3 Astra lifted the selected cube in the original two-block scene. The single-block test replaces the upstream stacking objective. |
| RoboDojo · Isaac Sim 5.1 | GPT-6.3 Astra controlled the X5 in `general_pickup`, layout 0/3. The demo keeps the original car reward. The simulation ended on success after 195 ticks. |
| RoboDojo · independent MuJoCo port | Astra lifted the car 15.11 cm. The port has its own dynamics and scoring. |

These are custom interruption tests. The Isaac recording spans **7.8 seconds of simulation and 66.5 seconds on the host**. The results describe these runs only.

The local server supports six [Fast-RUA checkpoints](docs/bench/hf.md) (`4b`, `9b`, `27b-sft`, `27b-rl`, `27b-real`, `35b`) and five general vision checkpoints from Qwen, InternVL and SmolVLM. Loading weights, parsing an action and completing a task are measured separately. 9B initially chose the wrong carton. With the revised visual prompt it passed both directions, taking over at the end of each reach. All three 27B variants and 35B passed a first-action check. None of the five general models completed the RoboTwin test. [Model test matrix](docs/bench/actions.md#models)

## Run a demo

If you are already in this branch’s root directory, skip the first two lines.

```bash
git clone -b feat/streamrua-v03-model-actions https://github.com/yuhongwei22/StreamRUA.git
cd StreamRUA
./run.sh bench setup robotwin
./run.sh bench run robotwin --model astra --case switch --edit-seconds 8
./run.sh bench live robotwin --model astra --port 0 --expect B --edit-seconds 8
```

Use Linux, Bash and `uv`. Astra requires an authenticated Codex CLI with model access. Open the loopback URL printed by `live`, select green, then request red while the arm approaches. `--expect B` is only for scoring. [Installation and local simulation](docs/bench/actions.md) · [Native Isaac setup](docs/bench/native.md)

## Model server and API

For LIBERO, install the simulator and model runtime. Choose an idle supported GPU or use `--device cpu`. The server stays warm between turns.

```bash
./run.sh bench setup libero
./run.sh bench setup hf
./run.sh bench models download 4b
./run.sh bench serve --model 4b --device cpu --port 8000 --timeout 600
```

From another shell in the checkout, send the camera frames to that service.

```bash
export STREAMRUA_BASE_URL=http://127.0.0.1:8000/v1
./run.sh bench run libero --provider chat --model 4b --action-format rua --timeout 600
```

The Chat Completions subset accepts one image plus text and returns SSE or JSON. CPU inference can outlast the first reach. Use a supported idle GPU for the timing demo. [API examples and authentication](docs/bench/actions.md#api) · [External Chat and Responses providers](docs/bench/sse.md) · [Run the three recorded cases](experiments/bench/actions-showcase.json)

## Earlier demonstrations

The following recordings use earlier controllers. They remain available for comparison. [Five v0.2 skill demos](docs/bench/showcase/StreamRUA.html?raw=1) use a model-selected label and scripted robot skills.

### Four Fast-RUA 9B replicas, one arm

**Built on [Fast-RUA](https://github.com/roboterax/Fast-RUA).** Change your order while the arm is moving. Four local **Fast-RUA-9B-SFT** replicas share one simulated Panda arm in LIBERO / MuJoCo.

[![A Panda arm changes course mid-carry. Four Fast-RUA inputs and replies appear next to the camera view. The lower tracks show when control changes.](docs/media/camera-stream-en.webp)](docs/media/camera-stream-en.mp4)

[44 s · slow motion with sound](docs/media/camera-stream-en.mp4) · [39 s · real time](docs/media/camera-stream-real-en.mp4) · [Inspect the run](docs/data/camera/mixed/trace.json) · [简体中文](README.zh-CN.md)

**“Actually, put the first carton in the basket.”** The arm is holding milk. Two replicas are reviewing the milk order, a third is processing a spoken correction and the fourth gets this new text. All four model calls overlap for **35.7 ms** on the host clock.

| Turn | Input translated from Mandarin | What happened |
| --- | --- | --- |
| v1 | Text · Put the orange juice in the basket. | The arm picks up the juice. |
| v2 | [Speech](assets/relay/v2.wav) · Switch to milk. | It returns the juice and picks up the milk. |
| v3 | [Speech](assets/relay/v3.wav) · First put the carton back where it was. | Speech recognition was correct. The model misread the request as a milk delivery. The superseded, invalid plan was discarded at step 422 and controlled zero steps. |
| v4 | Text · Put the first carton in the basket after all. | The model resolves “first” to orange juice. At step 430, **851 ms** after the text arrived, the arm switches plans, returns the milk and delivers the juice. |

Both videos show one run. The audio is the same synthetic Mandarin speech streamed into the local recognizer. Only final transcripts reach Fast-RUA. Scripted text turns are silent. The real-time cut preserves the recognition and inference delays.

## Try the replay

From the repository root, run `./run.sh preview` with Bash and Python 3.10+. Open [the synchronized player](http://127.0.0.1:8080/?lang=en), select a decision and click a GPU block to inspect its image, prompt and reply. Playback needs no model weights or GPU.

## How control changes

[![Two replicas check the current goal while two handle incoming requests. The last valid action keeps control until its replacement is ready.](docs/method.svg)](docs/method.svg)

1. **Identify the goal.** Fast-RUA reads the conversation. Its [visual input](docs/data/camera/mixed/15.webp) combines a current RGB image and lettered crops from the first frame. The text includes the resolved instruction and a grip estimate. Two replicas also check the goal against new images.
2. **Stream the moves.** For v4 the model replies `G A` (juice to basket), then `BACK D, SEND G A` (return milk first). It writes one movement or gripper command per line while the arm follows its current reversible path.
3. **Hand over.** A correction updates only the pending request. The [20 Hz controller](streamrua/camera/control.py) checks the version, grip and first move before switching from the current pose and velocity. Late replies cannot take over.

**Fast-RUA receives RGB and text.** The program uses the simulated camera’s first depth map to locate regions and assigns shuffled letters. Depth and XY coordinates stay outside the prompt. For `MOVE D 270`, the model picks region D and height 270 mm. The controller supplies D’s XY and tracks the move using gripper pose, finger width and wrist force. [Tool instructions](streamrua/camera/policy.py) include examples and height ranges. Named object poses are read separately for [scoring](streamrua/camera/score.py).

## Run a new episode

Use Ubuntu 22.04 x86-64 and four idle RTX 4090s. Set the device IDs below to cards you can use. Setup downloads dependencies and one [9B checkpoint](experiments/models/9b.json) of about 19 GB. Inference runs locally without an API key.

<details>
<summary>System requirements and installation</summary>

The GPU launcher checks availability through `nvidia-smi`. With an NVIDIA driver in place, install the missing packages and make sure `uv` is on your PATH.

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-pip build-essential linux-libc-dev libllvm15 libgl1 libglib2.0-0 fonts-dejavu-core wget bzip2
python3 -m pip install --user uv==0.13.13
export PATH="$HOME/.local/bin:$PATH"
```

The installer builds separate simulation, inference and audio environments under `.local/`. To reuse an existing checkpoint, set `STREAMRUA_9B` to its directory and skip the download.

</details>

```bash
./run.sh setup sim
./run.sh setup model
./run.sh setup voice
python3 experiments/models/download.py 9b --download
export STREAMRUA_GPUS=0,1,2,3
./run.sh stream demo --voice
```

Set `RUN` to the **Camera run** path printed by the demo. Use `./run.sh score-camera "$RUN" --expect juice` to check the outcome in a separate simulation. With just the simulator installed, `./run.sh score-camera --public mixed` replays the bundled controls and checks every frame on CPU.

- **Text only** — `./run.sh stream demo` sends four text messages. You can skip voice setup.
- **Live control** — `./run.sh stream live --voice` prints a local browser URL. Type a request or hold the microphone button to speak Mandarin. Drop `--voice` to use text alone.
- **Direct actions** — `./run.sh stream live --fast` streams moves directly after visual selection, skipping the separate transfer plan. Add `--gpus 1` to use a single replica.

[Camera experiments](docs/CAMERA.md) · [Contributing](CONTRIBUTING.md) · [Third-party notices](THIRD_PARTY.md) · Interaction inspired by [OpenSky](https://github.com/saadkamal/opensky) and [Robodive](https://github.com/OpenDCAI/Robodive)
