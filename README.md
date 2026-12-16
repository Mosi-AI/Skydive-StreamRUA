# Skydive StreamRUA

**The arm is reaching for orange juice. You say “Switch to milk.”** It keeps moving while the model generates a new command, changes course and puts the milk in the basket.

[简体中文](README.zh-CN.md) · [Development branch](https://github.com/yuhongwei22/StreamRUA/tree/feat/streamrua-v03-model-actions) · [Run a demo](#run-a-demo) · [Model server and API](#model-server-and-api)

<p align="center">
<a href="docs/media/bench-libero-en.mp4?raw=1"><img width="232" alt="LIBERO · Fast-RUA 9B · Juice to milk · Play with sound" src="docs/media/bench-libero-en.webp"></a>
<a href="docs/media/bench-robotwin-en.mp4?raw=1"><img width="232" alt="RoboTwin · GPT-6.3 Astra · Green to red block · Play with sound" src="docs/media/bench-robotwin-en.webp"></a>
<a href="docs/media/bench-robodojo-en.mp4?raw=1"><img width="232" alt="RoboDojo · GPT-6.3 Astra · Shampoo to toy car · Play with sound" src="docs/media/bench-robodojo-en.webp"></a>
</p>

<p align="center"><b>Click a preview for sound</b> &nbsp;·&nbsp; <a href="docs/bench/showcase/StreamRUA-Sync.html?raw=1"><b>Download the synchronized replay</b></a> &nbsp;·&nbsp; <a href="docs/bench/showcase/actions-evidence.json">Model output and actions</a></p>

Follow the camera and captions on the left, the model’s inputs and streamed replies on the right, and the control handover below. The Mandarin speech you hear was synthesized with Kokoro and streamed to a local recognizer at its original speed. The model acts on the final transcript. Download the HTML to switch audio tracks and inspect individual images and joint commands offline.

| Film | Model | Edit → takeover step | Takeover | Turn | Result |
| --- | --- | ---: | ---: | ---: | --- |
| [LIBERO · MuJoCo](docs/media/bench-libero-en.mp4?raw=1) | Fast-RUA 9B | 37 → 94 | **2.95 s** | 3.08 s | Milk stable in basket for 18 ticks after release |
| [RoboTwin 2.0 · SAPIEN](docs/media/bench-robotwin-en.mp4?raw=1) | GPT-6.3 Astra | 23 → 67 | **4.38 s** | 4.51 s | Red block lifted 11.51 cm |
| [RoboDojo · Isaac Sim 5.1](docs/media/bench-robodojo-en.mp4?raw=1) | GPT-6.3 Astra | 18 → 39 | **6.47 s** | 7.28 s | Toy car lifted 10.01 cm, native success |

Times start when the new transcript is accepted. From the start of speech to the measured turn, the three runs took 4.335, 5.817 and 8.536 seconds. The guided films preserve every camera frame and vary playback speed outside the speech intervals. RoboDojo’s 6.88 seconds of simulated motion took 53.05 seconds on the host. These are selected custom trials on fixed scenes. The [complete voice trial log](docs/bench/showcase/voice-runs.json) includes both missed placements.

### Four spoken requests in one reach

[![Fast-RUA 9B receives three successive voice corrections. Click for the full film with sound.](docs/media/camera-stream-en.webp)](docs/media/camera-stream-en.mp4?raw=1)

[Guided · 21 s](docs/media/camera-stream-en.mp4?raw=1) · [Host speed · 26 s](docs/media/camera-stream-real-en.mp4?raw=1) · [4B · Juice to milk](docs/media/camera-4b-en.mp4?raw=1) · [9B · Milk to juice](docs/media/camera-9b-en.mp4?raw=1)

“Put the orange juice in the basket” → “Switch to milk” → “Switch to orange juice” → “Switch to milk.” Only the first and fourth instructions moved the arm. The two intermediate requests were cancelled before takeover. The fourth took control at step 131, before the gripper closed.

## What the model controls

The model sees unmarked RGB, depth measurements of visible regions, robot feedback and the instruction. It decides where to reach, how to orient the wrist, when to close the fingers and where to release. Here are five consecutive lines from Fast-RUA 9B’s second view of the revised task in the LIBERO film.

```python
robot.goto((0.476,-0.238,0.105), yaw=0, grip='open', speed=0.15)
robot.gripper('close')
robot.goto((0.476,-0.238,0.305), speed=0.15)
robot.goto((0.601,0.262,0.305), speed=0.15)
robot.gripper('open')
```

- **Stream while moving.** Complete, validated lines can run as the model writes the rest. Six of eight commands in the LIBERO film started before their replies finished. The model can also request another view.
- **Interrupt the approach.** Each revision cancels obsolete inference and clears pending commands. An open-hand reach may continue until the replacement is ready. Edits lock once follow-up manipulation starts.
- **Trace each motion.** LIBERO parses a restricted subset of [Fast-RUA](https://github.com/roboterax/Fast-RUA) motion calls. RoboTwin and RoboDojo parse `MOVE x y z yaw grip ticks`. The runtime validates, transforms coordinates, limits speed and drives the simulator through generic kinematics or pose control. Named object poses stay in scoring and audit. No automatic grasp completion or arbitrary Python execution.

## Models and environments

Fast-RUA 4B and 9B each completed both voice-switch directions on LIBERO with the `visual` prompt. Astra completed a custom single-block lift in the original RoboTwin scene and the original car reward in RoboDojo’s `general_pickup`. The independent MuJoCo port of RoboDojo has separate dynamics and scoring.

The local server lists six Fast-RUA checkpoints and five general vision checkpoints. Earlier tests verified a first action for three 27B variants and 35B. None of the five general models completed the earlier RoboTwin trial. [Model matrix](docs/bench/actions.md#models) · [Inference settings and recording commands](docs/bench/voice-settings.md)

## Run a demo

To watch locally, run `./run.sh preview` and open the [player](http://127.0.0.1:8080/?lang=en). New simulations use the development branch, Linux, Bash and `uv`. Astra needs an authenticated Codex CLI with model access.

```bash
git clone -b feat/streamrua-v03-model-actions https://github.com/yuhongwei22/StreamRUA.git
cd StreamRUA
./run.sh setup voice
./run.sh bench setup robotwin
./run.sh bench run robotwin --model astra --voice --trigger-mm 6 --edit-seconds 11 --timeout 150
```

To speak, open the local URL printed by the following command. Hold the microphone button and say “拿起绿色方块” (pick up the green block). Release to submit, then hold again during the approach and say “换成红色方块” (switch to the red block). `--expect B` specifies the scoring target only. Recordings and transcripts stay in the local episode directory.

```bash
./run.sh bench live robotwin --model astra --voice --expect B --edit-seconds 11 --timeout 150
```

## Model server and API

From the development branch, set `GPU` to an idle physical GPU index and start a persistent model server.

```bash
./run.sh setup voice
./run.sh bench setup libero
./run.sh bench setup hf
./run.sh bench models download 9b
./run.sh bench models check 9b
./run.sh bench serve --model 9b --device "${GPU:?}" --port 8000 --timeout 180
```

In another terminal in the same checkout, run the single correction and the three-correction demo.

```bash
export STREAMRUA_BASE_URL=http://127.0.0.1:8000/v1
./run.sh bench run libero --model 9b --provider chat --voice --trigger-mm 6 --timeout 150
./run.sh bench run libero --model 9b --provider chat --voice --case rapid --trigger-mm 5 --timeout 150
```

[Single-image Chat Completions API and authentication](docs/bench/actions.md#api) · [External APIs](docs/bench/sse.md) · [Native Isaac setup](docs/bench/native.md) · [Three-film configuration](experiments/bench/actions-showcase.json)

## Earlier demonstrations

[v0.2 scripted skills](docs/bench/showcase/StreamRUA.html?raw=1) · [v0.1 four-GPU film](docs/media/legacy-camera-stream-en.mp4?raw=1) · [Archive player](http://127.0.0.1:8080/history.html?lang=en) · [Earlier experiments](docs/reference.html)

The archive preserves the original control protocols and clocks. The current films use model-authored actions.
