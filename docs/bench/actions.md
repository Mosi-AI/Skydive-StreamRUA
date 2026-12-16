# StreamRUA v0.3 · Model-authored actions

[中文首页](../../README.zh-CN.md) · [English](../../README.md) · [Offline three-way replay](showcase/StreamRUA-Sync.html?raw=1) · [Recorded prompts, replies and actuation](showcase/actions-evidence.json)

## Run one simulation

Use a Linux x86-64 host, Bash, Python 3.10+, `uv` and the system packages in the relevant setup guide. A new simulation downloads the selected simulator and its assets. An offline replay needs none of them. Run commands at the root of this branch. No training or real hardware is involved.

| Scene | Install | Runtime and score |
| --- | --- | --- |
| [LIBERO](libero.md#cpu-setup-and-physical-tests) | `./run.sh bench setup libero` | OffScreenRenderEnv, MuJoCo and a Panda at 20 Hz. Carry the requested carton into the basket, release and withdraw. The other carton must stay on the table. |
| [RoboTwin 2.0](robotwin.md#cpu-installation-and-tests) | `./run.sh bench setup robotwin` | Original `stack_blocks_two` scene, left Panda, SAPIEN and CPU PhysX at 10 control Hz. Custom success requires at least 80 mm lift, bilateral impulses in the last five ticks and at most 5 mm displacement of the other block. |
| [Native RoboDojo](native.md) | `./run.sh bench setup robodojo --client-only` and a separate licensed RGB-D Isaac Sim worker | Original `general_pickup`, `arx_x5`, set 0 layout 3. PhysX and RTX head camera. 25 Hz simulated, 200 ticks. The car is the original layout target. A shampoo episode changes the evaluator target only at reset. |
| [RoboDojo port](robodojo.md#run-and-test) | `./run.sh bench setup robodojo` | Independent CPU MuJoCo task with X5 geometry and original scene assets. Different collision geometry, dynamics, renderer and score. |

`astra` uses an installed, authenticated `codex app-server` with access to `gpt-6.3-astra`. It opens a fresh thread per view, sends the image and prompt, and requests streamed text. The CLI disables shell tools, apps and agent delegation for those model turns. Use only images and text you can share with the selected provider.

```bash
./run.sh setup voice
./run.sh bench run robotwin --model astra --voice --trigger-mm 6 --edit-seconds 11 --timeout 150
./run.sh bench live robotwin --model astra --voice --port 0 --edit-seconds 11 --expect B --timeout 150
./run.sh bench run robodojo --backend mujoco --model astra --voice --trigger-mm 6 --edit-seconds 7 --timeout 150
# With the native RGB-D worker and STREAMRUA_ISAAC_SOCKET set
./run.sh bench run robodojo --backend isaac --model astra --voice --trigger-mm 6 --edit-seconds 4.8 --timeout 150
```

In `live --voice`, open the printed loopback URL. Hold the microphone button or focus it and hold Space. Release to submit. Say “拿起绿色方块”, then “换成红色方块” while approaching. The browser needs microphone permission and a secure context such as localhost. Buttons and free text work too. Without voice or `--port`, the terminal accepts edits. `--first` supplies initial text. `/stop` aborts. `--expect` is an independent final scoring label. Without it, live input is unscored.

### Speech and privacy

`run --voice` plays [synthesized Mandarin WAVs](../data/voice-v03/README.md) in real time. `live --voice` streams microphone PCM to the same local CPU recognizer. Provisional words update captions only. Final text enters the prompt with a shared task description. The recognizer supplies no pose, motion or target label to the controller. The model provider receives images and text. The ASR audio remains local, in `speech/` beside `speech.json`. Protect live recordings as private. Only validated public fixture episodes are eligible for speech export.

Run `python3 -m tools.replay_speech "$episode"` from the trusted checkout to reprocess the original packets and check every changed partial and final transcript. `./run.sh bench verify "$episode" --video` checks speech attribution, model replies and control steps independently of ASR execution. Live microphone recognition can vary. A virtual microphone test with Fast-RUA 9B completed milk → juice after two tests misheard the initial juice request. This browser test used prerecorded speech.

## How a turn runs

1. The simulator exposes an unmarked RGB frame, camera calibration and robot measurements. Depth supplies anonymous visible patches, with image coordinates and size estimates. Segmentation can merge surfaces, include the robot or miss occluded pixels. The model must associate the request with a patch. These runs use RGB-D assistance.
2. The first reply for each instruction must start with one high, open-hand reach. The model specifies its destination, timing or speed, orientation and gripper opening. A low or closed first command fails. No command is repaired or replaced. A new observation can start while the arm is still reaching.
3. The [session](../../streamrua/actions/session.py) buffers incomplete text. Complete commands are parsed as data, checked and queued for the current instruction version. A new request cancels obsolete generation and discards the remaining queue. Only an already executing first reach may keep moving. A finished reach waits for the next command. Waiting can pause simulated time, and elapsed host time keeps advancing.
4. The first command of a follow-up view locks further edits. The model can lower the arm, close the gripper, lift, carry and release, or request further views. It can make mistakes. All motion comes from the model. The current live interface supports edits during approach, including repeated edits, and stops accepting them during manipulation.
5. The interpreter computes frame transforms and relative poses, interpolates references, and uses generic inverse kinematics or operational-space control. The head-camera patches do not identify target objects. Named object poses are recorded for scoring and independent checks. Neither a task name nor an evaluator label selects a trajectory. Native termination can stop a command early.

### Fast-RUA and LIBERO

We checked the pinned upstream [evaluation script](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/examples/eval/eval_libero.sh), [tool prompt](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/harness/prompts/libero/03_api.md), [proxy](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/harness/src/rua_harness/benches/libero/proxy.py) and [execution layer](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/harness/src/rua_harness/benches/libero/control.py). The official evaluator uses the 3-D harness with Python tools and perception services. StreamRUA accepts a restricted literal motion syntax. It does not execute arbitrary Python cells or require SAM3. This is a separate streaming experiment.

| Accepted input | Interpretation |
| --- | --- |
| `robot.goto((x,y,z), pitch=90, yaw=0, roll=0, grip='open', speed=0.15)` | Grasp point between pads in arm-base metres. Degrees. Pitch 90 points down, yaw 0 closes along Y. Missing angles and grip retain the last requested values. |
| `robot.goto(by=(dx,dy,dz))` | Offset from measured pose. If `xyz` is also present, offset from that position. |
| `robot.arc(center, angle, axis='z', grip='open', speed=0.10)` | Rotate both the pad point and the hand about an axis through the stated centre. Use a nonzero angle up to 180° in either direction. The axis defaults to +Z. Signed axes or a direction vector are accepted. |
| `robot.gripper('close')`, `robot.gripper(0.5)` | Retain the last requested pose. Opening is 0 to 1, nominally 0 to 80 mm. Measured separation may differ from drive. |
| `robot.wait(n)` | Hold the measured pose and gripper drive for 1–400 whole physics control steps at 20 Hz. |
| `robot.look('agentview')`, `robot.look(cams='agentview')` or `OBSERVE` | Request another image. Follow-up views may request observation alone. |
| `END` | Finish after executing queued motions. An ordinary end of generation can close a complete literal call sequence. |

The first motion must be a single absolute, open-hand `goto` above the table. A follow-up can use a relative move, an arc, a wait or a gripper action. `goto` and `arc` accept an explicit `dry_run=False`. A feasibility-only request is rejected before actuation. There is no automatic homing, task-specific shortcut, object lookup, grasp completion or retry. A request for another image always uses the current agent view. Wrist-camera requests, segmentation APIs and arbitrary Python expressions are outside this interface.

The [arc implementation](../../streamrua/actions/rua_arc.py) checks the full geometric sweep and samples Panda joint feasibility before its first tick. Rejected arcs never move the arm. Scripted MuJoCo tests cover the arc and wait commands. The current 9B film uses linear moves and explicit gripper calls.

The default `--action-format auto` picks `rua` for registered Fast-RUA models on LIBERO. If a server renames a model, pass `--action-format rua --rua-frame arm` explicitly. The optional `table` frame changes the origin. The [calibration code](../../streamrua/actions/libero_frame.py) converts the pad point into the simulator frame. The [interpreter](../../streamrua/actions/rua.py) caps the Cartesian reference speed at 0.14 m/s. Closed-loop response can exceed the reference speed. LIBERO receives a seven-component OSC pose and gripper action per tick. Logs keep the model command, reference, actuator input and measured joints separately.

### Numeric actions on the other paths

The [RoboTwin](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/harness/prompts/robotwin/03_api.md) and [RoboDojo](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/harness/prompts/robodojo/03_api.md) upstream tool sets differ. The Astra demos use a smaller [numeric protocol](../../streamrua/actions/base.py). The tool points down, the model chooses yaw. `MOVE x y z yaw grip ticks` uses millimetres from the table frame, degrees about the vertical axis, opening in percent and 1–120 control ticks. `OBSERVE` requests another frame and `END` completes the sequence. A malformed or out-of-bounds command fails the attempt. Here is the complete final RoboTwin reply.

```text
MOVE -167.5 -37.2 24 19.3 100 14
MOVE -167.5 -37.2 24 19.3 0 10
MOVE -167.5 -37.2 145 19.3 0 18
MOVE -167.5 -37.2 145 19.3 0 8
END
```

## Models

[Model inventory and installation](hf.md) · [Recorded model checks](showcase/actions-models.json)

| Model | Inputs and output | What we verified |
| --- | --- | --- |
| GPT-6.3 Astra | Codex image and text stream → numeric `MOVE` or LIBERO tool calls | Completed voice edits on RoboTwin and both RoboDojo backends, and earlier text edits on all four paths. |
| Fast-RUA 4B SFT | Resident Chat Completions → LIBERO arm-base calls | Both directions of the new voice test passed with the visual prompt. Two standard-prompt voice trials misplaced the milk. The earlier six-case text plan passed. Also completed a separate browser-driven switch. A direct HF reverse trial with a longer edit window failed placement. |
| Fast-RUA 9B SFT | Resident Chat Completions → LIBERO arm-base calls | The revised visual prompt passed both directions. In the earlier text tests both reached the waypoint before takeover. Both new voice directions interrupted a moving arm. Earlier attempts include wrong targets, an empty grasp and insufficient final clearance. |
| Fast-RUA 27B SFT, RL and Real | Local CPU, one frozen LIBERO observation | All three emitted a valid open-hand `goto` above the requested carton and `OBSERVE`. No completed episode claimed. |
| Fast-RUA Qwen4 35B A3B SFT | Isolated CPU worker, same observation | The initial worker was stopped after driver handles were detected. The isolated retry passed the same first-turn check. |
| Qwen3.5 0.8B / 2B, Qwen3-VL 2B, InternVL3.5 2B, SmolVLM 500M | Local CPU on the frozen LIBERO input, separate numeric RoboTwin trials | Qwen3-VL produced a syntactically valid LIBERO call with a closed gripper. The other four failed parsing. None passed the first-turn check or the full RoboTwin trial. |

The four larger Fast-RUA checkpoints used the same real first camera image and prompt as the [earlier text-only 4B example](showcase/actions-text-evidence.json). Time from inference start to the first parsed line on CPU was 284 s for 27B SFT, 255 s for RL, 245 s for Real and 141 s for 35B. These checks establish that each checkpoint can load and produce a valid action. They do not measure real-time control. No CPU or GPU speed comparison is implied.

Fast-RUA 9B defaults to `--rua-prompt visual`. The 4B alias also defaults to visual for `--voice`. It adds the measured median RGB of **each** patch and the final hand-clearance criterion. No patch is identified or selected for the model. Set `--rua-prompt standard` for the earlier 4B text protocol. The recorded variants remain distinguishable in the environment metadata. A renamed external endpoint needs explicit prompt and action-format flags.

```bash
./run.sh bench setup hf
./run.sh bench models available
./run.sh bench models download 4b
./run.sh bench models check 4b
./run.sh bench setup libero
./run.sh bench run libero --model 4b --provider hf --device cpu --timeout 600
```

Use a physical index of an idle supported RTX 4090 in place of `cpu` for a model that fits. The launcher checks device visibility, existing activity, free memory and the chosen index. Large weights require substantial RAM or a separately provisioned inference server. A slower CPU can finish a valid task while missing the motion overlap needed to pass the streaming check.

## API

Start a single-model server in a trusted environment. By default it listens on loopback. Use `--port 0` for an automatically selected port. It prints the base URL and public model name once ready. Pass `--served-model-name` when serving a trusted local directory.

We exercised the local 4B server with the first LIBERO observation. An unauthenticated request to the protected endpoint was rejected. Both JSON and SSE delivered the same open-hand approach. The client and server stream **text**, the simulation runs on the bench client. A model response alone cannot actuate a robot.

```bash
./run.sh bench serve --model 9b --device "${GPU:?}" --port 8000 --timeout 180
```

Choose an idle GPU index for `GPU` and download 9B first with `./run.sh bench models download 9b`. From a second shell, send a real archived input using the standard-library client. This call prints text only. It never drives a simulator.

```bash
export STREAMRUA_BASE_URL=http://127.0.0.1:8000/v1
python3 - <<'PY'
import json, threading
from contextlib import closing
from pathlib import Path
from streamrua.bench.sse import SSE
record = json.loads(Path("docs/bench/showcase/actions-evidence.json").read_text())
prompt = record["examples"]["libero"]["observations"][0]["prompt"]
with closing(SSE("9b", api="chat", timeout=600)) as model:
    for delta in model.stream(prompt, Path("docs/media/bench-libero-input.png"), threading.Event()):
        print(delta, end="", flush=True)
PY
./run.sh bench run libero --model 9b --provider chat --voice --trigger-mm 6 --timeout 150
```

- `GET /health` returns a readiness response. `GET /v1/models` lists the resident model. `POST /v1/chat/completions` accepts one user message with one `text` part and one `image_url` part containing a PNG or JPEG data URL. The request body limit is 8 MiB and the text limit is 8,192 characters.
- `stream=true` returns server-sent events. `stream=false` returns a JSON completion. Use `n=1` and `temperature=0`. An optional `max_tokens` or `max_completion_tokens` must be between 1 and 512. Unsupported fields and remote image URLs are rejected. Requests share one generation slot and bounded connection capacity.
- For bearer authentication, set `STREAMRUA_SERVE_KEY` in the server process and `STREAMRUA_API_KEY` in the client through your secret manager. Non-loopback binding needs a key of at least 16 characters. The built-in server speaks HTTP. Use loopback or a trusted TLS reverse proxy. Stop with Ctrl+C.
- To call a different service, choose `--provider chat --model NAME` and set the service's HTTPS v1 base and key. `--provider responses` uses the official Responses endpoint and `OPENAI_API_KEY`. See [external providers](sse.md). Remote providers receive the prompt and image.

## Evidence

[Current input settings](voice-settings.md) · [Twelve voice runs, including failures](showcase/voice-runs.json) · [Film prompts and commands](showcase/actions-evidence.json)

The three main clips use `--voice`, seed 0 and a 6 mm speech trigger. Fast-RUA 9B switches at steps 37 → 94. Astra switches at 23 → 67 on RoboTwin and 18 → 39 on native RoboDojo. The extra [four-utterance clip](../media/camera-stream-en.mp4?raw=1) uses `--case rapid --trigger-mm 5`. Requests 2 and 3 were cancelled before execution. Request 4 took over at step 131. All these runs are custom interruptions.


Each suite creates a new directory. `--dry-run` prints the expanded commands. Each plan requires its named models and environments. The three-way voice plan needs a resident 9B server and a native Isaac worker on separate resources. The portable voice plan uses 4B and the independent MuJoCo port. Both also require the local recognizer and Astra access.

```bash
./run.sh bench suite experiments/bench/actions-showcase.json --dry-run
# With a resident 4B server
./run.sh bench suite experiments/bench/actions-libero.json
# After restarting the resident server with --model 9b
./run.sh bench suite experiments/bench/actions-libero-9b.json
# Astra controls
./run.sh bench suite experiments/bench/actions-controls.json
./run.sh bench suite experiments/bench/actions-isaac.json
# With a resident 4B server and local speech recognition
./run.sh bench suite experiments/bench/actions.json
```

### Earlier text controls

[Text trial ledger](showcase/actions-controls.json) · [Original text inputs and replies](showcase/actions-text-evidence.json)

| Frozen plan or rerun | Result | Scope and exceptions |
| --- | ---: | --- |
| [4B LIBERO](../../experiments/bench/actions-libero.json) | 6/6 | Switch, reverse, straight, rapid, recall, second layout. Four of five edited episodes took control while the previous reach was moving. Reverse reached its endpoint first. |
| [9B LIBERO](../../experiments/bench/actions-libero-9b.json) | 2/2 | The earlier visual prompt scored 1/2. In the revised pair the milk and orange juice cartons rose 20.34 and 20.39 cm. The edit and inference overlapped movement, then the arm waited for each new command. |
| [Astra controls](../../experiments/bench/actions-controls.json) | 13/14 | LIBERO, RoboTwin and the MuJoCo port. RoboTwin recall passed the physical check but lacked movement during the final inference. A separate retry at `--trigger-mm 4` passed. |
| [Native Isaac](../../experiments/bench/actions-isaac.json) | 3/5 | Reverse, straight and recall passed. One initial reply contained no motion. A development-time import failure interrupted rapid edits. Offline recovery is excluded. |
| Native Isaac retry | 2/2 | Separate switch and rapid runs with fresh physics replays. |
| General vision models on RoboTwin | 0/5 | One trial per model. All five ended on syntax or first-motion validation. |

Of the 63 development attempts in the ledger, 50 produced scored trajectories. All 50, including 11 task failures, were checked against a fresh simulation. The remaining 13 incomplete attempts are recorded separately. A passing replay means that the recorded outcome reproduced. The data include different prompts, versions and development retries. They should not be combined into a benchmark success rate.

The earlier text-only 4B rapid run received instructions 1, 2, 3 and 4. Only 1 and 4 controlled the robot. A separate browser test sent the two presets through the live page, edited at step 6 and took control at step 44. All 457 states and camera frames of that run reproduced exactly. Browser input for that test was automated.

Earlier 9B run `3_l3rroi` satisfied a weaker progress check while aiming at the wrong first location. The stricter waypoint check rejects it. The public ledger reports that corrected result. Original archives remain unchanged.

All scores here use custom scenarios and their controls. Reverse runs swap the order of requests. Straight runs send only one. Rapid runs issue four requests with two short gaps. Recall uses a third instruction asking for the initial request again. Seed 2 changes the layout for LIBERO and RoboTwin. The native RoboDojo scene is fixed. No generalization claim follows from these controls.

### Measurement definitions

For scripted edits, progress is the reduction in planar distance from the measured end effector to the model's first commanded point. The default threshold is 8 mm. `--edit-seconds` asks for extra time on the first reach. It never stretches a generated trajectory. In the voice films the trigger starts the input recording. Time zero for takeover is acceptance of the final transcript. The first audio sample has its own timestamp.

| Timestamp | Measured event |
| --- | --- |
| First text | First nonempty text delta received from that generation |
| First action | Last fragment needed for the first executable line, including any required line break |
| Control | Start of the first simulator tick owned by this instruction |
| Turn | Second consecutive approach tick reducing distance to the new object by over 0.1 mm and moving along the old-to-new direction |

The [audit](../../streamrua/actions/audit.py) reconstructs the prompt, raw fragments, command boundaries, cancellations, queue and owner for every step. It checks for movement during inference. A true `interrupted_motion` means that the old trajectory was unfinished and the previous tick moved the tool more than 0.01 mm. The first commanded approach of each active instruction is checked against both object centres **after** execution. The planar tolerance is 50 mm for LIBERO and RoboTwin, 130 mm for RoboDojo because the shampoo body origin is offset from the middle of its mesh. The requested object must also be the nearer one. For the showcased runs all initial and revised waypoints pass this check.

Per episode, `qNN/input.png` is the actual input, `input.json` includes the prompt, `output.txt` holds the received text, `parsed.json` holds individual rows and `events.jsonl` records timing. Cancelled and failed turns preserve received prefixes. `steps.jsonl` records actuator commands, joint feedback, poses, ownership and image hashes. The directory also includes `camera.mp4`, `source.tar.gz`, `hashes.json`, `summary.json`, and `reproduce.json` for new runs. Use the recorded argv in the same configured environment. Live edits need operator input. Retain `failure.log` when present. Raw recordings can include private user instructions and local paths.

```bash
./run.sh bench verify "$episode" --video
./run.sh bench replay libero "$episode"
./run.sh bench view "$episode" --single-file new-replay.html
```

Use the matching scene name for replay. A fresh simulation receives the logged model commands with no new inference. The selected LIBERO, RoboTwin and port runs reproduced all 345, 133 and 259 states and RGB frames respectively. Isaac reproduced 173 states within numerical tolerance. Each of the four RTX inputs differed by less than 0.54 intensity levels on average on a 0–255 scale. The car passed the threshold at step 172, when the native environment terminated. No additional holding period was tested.

[Interactive viewer](viewer.md) limits exports to reviewed scripted scenarios. The synchronized HTML includes the three selected speech recordings. The guided MP4s retain every source frame, interpolate only the overlay clock and keep speech at its original speed. The host-speed edition preserves the waiting periods. Both add 250 ms before speech and a brief final hold. [Film timing and hashes](../data/current-films.json) list presentation times separately from physical ticks.

## Historical skills

Use `--policy skills` to reproduce v0.2 label-based controllers. `--staged`, `--swap-labels` and `--no-review` belong to that policy. Old plans now specify it explicitly. [Historical results](results.md) and [the older gallery](showcase/StreamRUA.html) use those controllers. Their task passes and timing are separate from the numeric runs above.
