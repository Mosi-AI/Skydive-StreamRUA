# Skydive StreamRUA

**[StreamRUA Bench · v0.2](docs/bench/README.md#quick-start-in-english)** runs a mid-motion change of target in LIBERO, RoboTwin 2.0 and RoboDojo. Choose GPT-6.3 Astra, a Fast-RUA checkpoint or a general vision model. Use a browser to change the instruction while the arm is approaching, or replay an experiment with the same controller.

[Five recorded runs in one offline HTML file](docs/bench/showcase/StreamRUA.html) · [Measured results](docs/bench/results.md) · [Model setup](docs/bench/hf.md) · [Native RoboDojo](docs/bench/native.md) · [中文](README.zh-CN.md)

Download the HTML and open it in a browser. The recordings cover all three native environments, the separate RoboDojo MuJoCo port and a local Fast-RUA-4B run. New simulations require the relevant environment and model. The model selects the visual target within a constrained action sequence. Scripted controllers execute movement and contact in physics. The scores measure custom tasks.

```bash
./run.sh bench setup robotwin
./run.sh bench run robotwin --model astra --case switch --trigger-mm 12 --staged
./run.sh bench live robotwin --model astra --port 0 --staged
```

## Earlier four-replica LIBERO demonstration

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
