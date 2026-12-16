# Skydive StreamRUA

[简体中文](REFERENCE.zh-CN.md) · [Four-worker slow replay](docs/media/camera-decisions-en.mp4) · [39 s uncut](docs/media/camera-fleet-en.mp4) · [RGB-D guide](docs/CAMERA.md) · [49 s silent close-up](docs/media/decisions.mp4) · [14 s real time](docs/media/four-D02.mp4) · [Local guide](docs/guide.html) · [Measurements](docs/MEASUREMENTS.md) · [Run ledger](docs/data/attempts.md)

**Change a robot's instructions while it is moving.** The gripper has lifted orange juice. You ask for milk. Fast-RUA generates the return, release, second grasp and delivery as the arm moves. The same model can revise that plan again before the previous answer is finished.

[![The simulated arm returns orange juice and reaches for milk at recorded speed](docs/media/handoff.webp)](docs/media/streamrua.mp4)

**v0.1 local candidate** · One LIBERO table in MuJoCo, one Panda, two cartons. Fast-RUA-4B-SFT runs without training. The reference mode uses four independent RTX 4090 replicas. Mandarin text and optional local transcription share the same command path. [9B and 35B experiments](experiments/models/README.md) have separate results.

## Where do the targets come from?

| Route | What Fast-RUA does | What the system supplies |
| --- | --- | --- |
| [RGB-D experiment](docs/CAMERA.md) | Reads the dialogue and image, chooses an item and destination, writes movement and finger commands, checks the goal again on fresh images. | A calibrated camera, shuffled regions from the initial depth image, a load estimate and tool examples. The controller measures XY from depth and tracks each command. Object poses and contact predicates are used in a separate scoring run. |
| [v0.1 reference](docs/PROTOCOL.md) | Chooses the carton, writes Cartesian waypoints and gripper commands and reviews updated images. | Privileged crops, measured object positions, contact state, task templates and calibrated heights. |

Both use real MuJoCo trajectories, a 20 Hz control loop and unchanged model weights. All results are for this simulated table and custom goals. The ten reference demos use a fixed layout. Separate localization tests vary the reset. No robot hardware or full LIBERO suite was tested.

**What did the model actually see?** The [52-second silent replay](docs/media/camera-decisions-en.mp4) places the simulator on the left and each replica’s inputs and outputs on the right. The lower tracks distinguish the latest request from the arm’s current move. At 32.5 s GPU 7 has turned `BACK D, SEND G A` into the first move `MOVE D 270`. At 36.2 s control passes from blue v2 to green v4. Those two frames are about 2.4 ms apart on the control clock. The last transport plays at 4×.

**Four independent GPUs, one arm.** In the [four-turn recording](docs/media/camera-fleet-en.mp4) two Fast-RUA 9B workers are reviewing the milk order, a third is looking at the request to put it down, and the fourth has just heard “the first carton.” [At step 413](http://127.0.0.1:8080/camera.html?lang=en#relay/peak) all four generation calls overlap for 53.68 ms. Version 2 still controls the arm. [Version 4 takes over at step 428](http://127.0.0.1:8080/camera.html?lang=en#relay/19), 902 ms after receipt. Version 3 controls zero steps. The milk goes back and the juice ends in the basket. The [short cut](docs/media/camera-focus-en.mp4) holds nine frames for reading. [A second run](http://127.0.0.1:8080/camera.html?lang=en#parallel/peak) uses three 9B replicas for decisions and checks, plus a 4B replica to write motions.

**Two edits, half a second apart.** In the [uncut 9B recording](docs/media/camera-live-en.mp4) the user switches to milk, then asks to return the held carton. On one RTX 4090, generation of the milk program stopped after seven tokens. The final request took control 615 ms after receipt. [See the actual inputs](http://127.0.0.1:8080/camera.html?lang=en#rapid/4) and [30 single-GPU timing trials](http://127.0.0.1:8080/camera.html?lang=en#performance), including missed changes and a wrong visual check. This experiment is separate from the four-GPU measurements.

**Simulator-assisted baseline.** D01–D10 use object poses throughout. The simulator locates close-ups on every visual check. Code combines the model’s selected ID with a task template, measured positions and the contact state. All 268 generated MOVE waypoints (the `G` rows across 45 recorded programs) use XY pairs present in the prompt and one of six specified heights. Only 166 of those rows reached the controller. The rest were superseded or discarded. [Inspect the first milk request](http://127.0.0.1:8080/four.html?lang=en#D02/7).

## Watch first

From a local checkout with Bash and Python 3.10+, run

```bash
./run.sh preview
```

Open [the gallery](http://127.0.0.1:8080/reference.html?lang=en). Playback runs locally without weights, GPUs or a Python package install. The interactive demos follow the measured wall clock. The three-instruction comparison and six extra [layout checks](http://127.0.0.1:8080/reference.html?lang=en#layouts) use simulation time. The featured film cuts between episodes. The long takes each use one reset.

- [Step through the running calls](http://127.0.0.1:8080/handover.html?lang=en&pause=1#410). Select a timeline block for the computation in progress or a GPU for the last displayed input and output. Inspect full prompts, unmodified images and the seven controls sent to MuJoCo.
- [Reverse the first two orders](http://127.0.0.1:8080/choices.html?lang=en#original/7). Two identical final messages lead to two different cartons. Repeat with a different assignment of letters.
- [Compare one GPU and four](http://127.0.0.1:8080/camera.html?lang=en#performance). Separate dispatch, the first complete move and the actual handover. Inspect the cost of an extra planning call.
- [Select a GPU](http://127.0.0.1:8080/camera.html?lang=en#relay/peak) to inspect its camera frame, prompt, tokens and response. The large video follows the current arm. The smaller image belongs to the model call, which may refer to an earlier frame.
- [Follow the 9B camera run](http://127.0.0.1:8080/camera.html?lang=en#rapid/4) from [a second edit](http://127.0.0.1:8080/camera.html?lang=en#rapid/6) to [cutting the old generation](http://127.0.0.1:8080/camera.html?lang=en#rapid/7) and [step 169](http://127.0.0.1:8080/camera.html?lang=en#rapid/9). Compare [9B decisions with a 4B actor](http://127.0.0.1:8080/camera.html?lang=en#swap/3) on the simulation clock, or [model answers to identical images](http://127.0.0.1:8080/camera.html?lang=en#models).
- [Pause at the change of mind](http://127.0.0.1:8080/four.html?lang=en&pause=1#D02/cue/6). Step from the [generated goal](http://127.0.0.1:8080/four.html?lang=en#D02/cue/7) to [control step 42](http://127.0.0.1:8080/four.html?lang=en#D02/step/42). Select a worker to inspect its exact images and text, including [an inconclusive check](http://127.0.0.1:8080/four.html?lang=en#D05/42). The browser also shows the action space and all seven control values.
- [Watch the narrated handover](http://127.0.0.1:8080/inside.html?lang=en) with English subtitles. Inspect the [three RGB inputs](http://127.0.0.1:8080/inside.html?lang=en#b), [four workers](http://127.0.0.1:8080/inside.html?lang=en#c), [supplied coordinates](http://127.0.0.1:8080/inside.html?lang=en#e) and [first applied command](http://127.0.0.1:8080/inside.html?lang=en#g). The player follows the film or lets you pin an exact prompt. [Rebuild the film](tools/inside/README.md) on CPU.
- [Scrub six synchronized tracks](http://127.0.0.1:8080/inside.html?lang=en#time/D05/448543). Try **+1** at the first complete line. The program changes from v1 line 4 to v2 line 1 at the same waypoint. Or inspect the [discarded second answer](http://127.0.0.1:8080/inside.html?lang=en#time/D08/664311).
- Click the second request to pause at the correction. Switch between **Studio** and **Model view** at the same step. Studio renders the verified physics from a different angle with new lighting. Model view plays the recorded `agentview` camera. Each model call also gets two close-ups.
- [Follow the swap](http://127.0.0.1:8080/reference.html?lang=en#action/D05/2/1) from the three input images through the exact prompts and decoded lines. Jump to [opening the fingers](http://127.0.0.1:8080/reference.html?lang=en#step/D05/187) or [the next grasp](http://127.0.0.1:8080/reference.html?lang=en#step/D05/308).
- [Step through a turn](http://127.0.0.1:8080/reference.html?lang=en#action/D01/1/1/55). Select **Full precision**, focus the slider and press →. At step 56 the target changes, while the gripper still moves forward. [Inspect a release](http://127.0.0.1:8080/reference.html?lang=en#action/D05/2/1/187) to compare the model’s line, the seven inputs to `env.step` and the measured contacts.
- **[Same grip, three instructions](http://127.0.0.1:8080/reference.html?lang=en#branch/juice/141)**. Select **Play all** to compare delivery, return and a swap. Then start [with milk in hand](http://127.0.0.1:8080/reference.html?lang=en#branch/milk/143). All six runs use fresh predictions. The clips use simulation time. Expand the programs for CPU timings.
- [Compare two crop orders](http://127.0.0.1:8080/reference.html?lang=en#layout/2/reversed/6). The highlighted crop and the basket have measured XY coordinates. Check those numbers against lines 1 and 6 of the model output.
- [Compare 4B, 9B and 35B](experiments/models/README.md) in 12 fresh CPU simulations per model. Each model wrote its own program. All three placed the milk in the basket on all 12 attempts.
- [Step through a 9B handover](http://127.0.0.1:8080/gpu.html?lang=en#event9/D05/143) or [watch its MP4](docs/media/gpu-event9-D05.mp4). At step 143 the first waypoint takes over with just 13 of 124 motion tokens decoded.
- [Read the 35B request at step 146](http://127.0.0.1:8080/gpu.html?lang=en#event35/D05/146) or [watch its MP4](docs/media/gpu-event35-D05.mp4). This experiment splits one Qwen4 model across four GPUs. It completed D01, D05 and D08 once each.
- [Inspect one trial](http://127.0.0.1:8080/reference.html?lang=en#trial/D10/1) to compare four schedules. Each control mark uses a measured step start. [D08 trial 2](http://127.0.0.1:8080/reference.html?lang=en#trial/D08/2) includes a failed timing check.
- [Browse the ledger](http://127.0.0.1:8080/runs.html?lang=en) to see the failed attempts and the exact runs used for the videos.

For a remote machine, forward the gallery and live ports over SSH and open the same localhost URLs in your browser.

```bash
ssh -N -L 8080:127.0.0.1:8080 -L 8765:127.0.0.1:8765 user@host
```

## Who controls the arm?

**The model gets coordinates.** In the [second D05 request](http://127.0.0.1:8080/reference.html?lang=en#action/D05/2/1/187) the instruction asks to return the juice and put the milk in the basket. Fast-RUA sees a preview of each carton and chooses option `1`. The runtime converts the choice to a swap goal. It supplies the gripper position `[149, 30, 213]`, the original location of carton 2 `[150, 30]`, carton 1 `[-125, -239]` and the basket `[-1, 263]` in mm. The [system prompt](streamrua/program.py) asks the model to copy XY, specifies six heights and includes an example swap. This tests assisted motion generation. Independent 3D localization from pixels is outside the experiment.

In [D05](docs/media/D05.mp4), version 2 arrives after step 130. The old approved motion continues for nine more steps. Fast-RUA selects the other carton and begins writing the following program. The first complete waypoint takes control at step 140, **471 ms after receipt**. At that point the rest of the program is still being generated.

```text
G 150 30 286
G 150 30 98
O
G 150 30 300
G -125 -239 237
G -125 -239 100
C
G -125 -239 286
G -1 263 286
G -1 263 115
O
G -1 263 300
E
```

The first pass scores a small set of valid choices from the scene, two simulator-located crops, the current instruction and prior context. The second pass uses anonymous positions, the chosen goal, calibrated heights and four examples from a different layout. The same checkpoint writes each `G` move, `O` open, `C` close and `E` end. The [parser](streamrua/program.py) accepts only this language. The [controller](streamrua/arm.py) can reject a command, select tolerances and interpolate towards the exact waypoint. It never executes model-generated Python. Pause, resume and clarification have explicit control paths.

A fresh run of the original Transformers decoder reproduced **49/49 visual choices and 3,689/3,689 generated token positions** across 45 motion outputs from 19 recordings. The comparison includes discarded replies and retries. Each generation ends at the saved length so a cancelled output is compared only through its recorded prefix. [Inputs and outputs](docs/data/decisions.json) · [Token pairs](docs/data/stock.json) · [Earlier goal-only controller](docs/data/history/tools/README.md)

In the [offline input experiment](http://127.0.0.1:8080/reference.html?lang=en#probe), reversing the crops changed the model’s top digit in all three pairs while preserving the selected carton. Changing three XY measurements changed nine generated waypoints. Gripper calls and heights stayed fixed. This CPU FP32 test sent no commands to a simulator. [Raw outputs](docs/data/probes/attribution.json)

In [six new LIBERO layouts](http://127.0.0.1:8080/reference.html?lang=en#layouts), the same request to put the milk in the basket produced different pickup and delivery coordinates. We ran each seed twice, reversing both crops and their measurements. **All 12 trials lifted the milk and left it stable in the basket.** Each pair switched from choice 1 to 2 with identical controls and physics states. This separate CPU test generates the entire program first. Films use the 20 Hz simulation clock. [12 outputs](docs/data/layouts.json) · [Experiment](tools/layouts.py)

**Trace a control back to its tokens.** From the checkout, run `./run.sh trace D05 187` with Python 3.10+ and no extra dependencies. The third line from inference 29 is `O` followed by a newline, token IDs `[46, 198]`. The seventh control value is −1. Both pads still touch the carton. Compare step 201, or run `./run.sh trace` to audit all 19 recordings against the saved [stock decode](docs/data/stock.json). [What the check covers](docs/PROTOCOL.md).

## How the handover works

![Continuous observation, four Fast-RUA workers, validated motion and a single simulation owner](docs/architecture.svg)

| Mechanism | What actually runs |
| --- | --- |
| Continuous multimodal input | A camera snapshot per step. Moving frames feed background visual checks. In D05 the camera ran at 20.01 Hz, visual calls at 3.73 Hz and distinct reviews at 3.64 Hz. A conflicting grip check requests confirmation before contact. |
| Low-latency inference | Two prewarmed replicas review fresh frames and two serve edits. New edits take priority. The [worker pool](streamrua/pool.py) coalesces waiting frames. CUDA graphs accelerate selected vision, recurrent and decoding operations. |
| Streaming actions | The worker releases each complete, parsed line. A valid first waypoint can take control while decoding continues. A bare target selection or a partial coordinate cannot move the arm. |
| Prefix reuse | The motion decoder reuses 512 identical instruction tokens, attention KV, convolution state and recurrent state. It recomputes changing measurements and uses fresh images. On [nine matched prompts](docs/data/probes/motion-prefix.json), median time to a complete first waypoint fell from 270.7 to 215.7 ms. |

An ordinary edit updates the requested version and freezes the old program at the calls already available. Its reversible motion keeps going. At a control boundary the [gate](streamrua/runtime.py) checks freshness, ownership, geometry and grip. A [quintic join](streamrua/motion.py) starts from measured position, velocity and acceleration. Once it commits, subsequent steps belong to the new version. Escape has priority. If an irreversible boundary is reached without a usable replacement, the episode stops safely and counts as a failure. [Timing and limits](docs/MEASUREMENTS.md)

## Ten cases and three longer takes

Every link below opens a recorded MP4. Use the same ID with `./run.sh replay` for physical replay or `./run.sh` for new inference. The D10 video is one aligned comparison. The complete experiment uses `compare`.

| Case | Revision | What to check |
| --- | --- | --- |
| [D01](docs/media/D01.mp4) | Juice → milk | The old trajectory advances while the new model answer is pending. |
| [D02](docs/media/D02.mp4) | Juice → milk → juice | Two actual turns. Only juice reaches the basket. |
| [D03](docs/media/D03.mp4) | Pause and resume | A deliberate hold of 20 stable steps, then one grasp. |
| [D04](docs/media/D04.mp4) | Return held milk | Preserve grip until the original table position supports it. |
| [D05](docs/media/D05.mp4) | Swap while holding juice | Set juice down, release it and grasp milk. |
| [D06](docs/media/D06.mp4) | Ask before choosing | Wait for an answer without grasping either carton. |
| [D07](docs/media/D07.mp4) | Text → Mandarin voice | Only the final transcript becomes an instruction. |
| [D08](docs/media/D08.mp4) | Revise a pending edit | The harness delays delivery of v2. The arm goes from v1 directly to v3. |
| [D09](docs/media/D09.mp4) | Delay one response by 1 s | Continue along the approved path. The expired answer triggers a fresh inference. |
| [D10](docs/media/D10.mp4) | Four schedules | Align all four modes at receipt of the same change. |
| [story](docs/media/story.mp4) | The last breakfast order · 37.9 s | Eight inputs, a superseded edit, a question, pause, speech and two changes while holding milk. |
| [inspection](docs/media/inspection.mp4) | Double inspection · 27.1 s | Inspect both cartons, pause, resume and return both to the table. |
| [boomerang](docs/media/boomerang.mp4) | Boomerang order · 37.1 s | Swap twice while holding a carton. Juice wins after three grasps. |

The [case file](cases.json) drives external input triggers and scoring. Workers receive the current request, observation and context. Case identifiers, future instructions and expected results stay outside inference.

## Measurements

<!-- summary:start -->
Four RTX 4090s on one host. Each mode ran 20 D10 trials and 20 D08 trials. The table shows D10 in milliseconds and includes failures.

| Mode | Pass | Turn p50 | Turn p95 | Ready → commit p95 | Step gap p95 | Max gap | Review Hz p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial-1` | 20/20 | 623.0 | 674.7 | 9.1 | 478.7 | 528.1 | 0.00 |
| `event-1` | 20/20 | 654.7 | 702.2 | 48.0 | 50.8 | 52.4 | 0.00 |
| `stream-1` | 20/20 | 688.4 | 735.9 | 54.8 | 51.0 | 74.2 | 2.12 |
| `stream-4` | 20/20 | 652.6 | 700.3 | 33.8 | 50.8 | 58.3 | 3.69 |

Step gaps span the last step before receipt through five steps after the turn. Serial inference freezes the simulation, so turn latency alone misses a visible pause. Full-run gaps and browser presentation are measured separately.
<!-- summary:end -->

In the [local browser check](docs/MEASUREMENTS.md#what-the-browser-showed), the first turning frame appeared 856 ms after Enter and 947 ms after the virtual microphone button was released. These two observations include a 210 ms display buffer. [Inspect the three edits that arrived in 322 ms](http://127.0.0.1:8080/reference.html?lang=en#display/20261216-084838-live-stream-4-9mwe5mj7).

[Full methods and failure accounting](docs/MEASUREMENTS.md) · [Trial CSV](docs/data/trials.csv) · [Measured step clocks](docs/data/intervals.json.gz) · [All statistics](docs/data/results.json)

## Install and replay on CPU

The reference host runs Ubuntu 22.04 x86-64. Use Python 3, pip, wget, build-essential, linux-libc-dev, libllvm15, libgl1, libglib2.0-0 and fonts-dejavu-core. Install uv if needed and make sure its executable is on your PATH. The installer uses managed CPython 3.10.22, separate locked environments, pinned LIBERO sources and local Mesa libraries. It fetches dependencies on the first setup. No training dataset is required.

```bash
python3 -m pip install --user uv==0.13.13
export PATH="$HOME/.local/bin:$PATH"
./run.sh setup sim
./run.sh doctor
./run.sh test
./run.sh replay D05 --all-frames
./run.sh playback
./run.sh branches --verify docs/data/branches.json
./run.sh layouts --verify docs/data/layouts.json
./run.sh decisions --verify docs/data --case D05 --version 2 --step 130
python3 tools/check_release.py
```

The final command checks the complete four-GPU comparison and live text and voice measurements. It reports every missing qualification in `acceptance.problems` and exits nonzero if either check fails.

Replay rebuilds the physical simulation from the saved controls. It checks state and observation hashes, with every camera frame checked under `--all-frames`. Rendering can depend on the CPU and graphics stack. Keep failed checks and diagnose any difference with `doctor`. The [19 trace labels](docs/data/traces/manifest.json) include the late change `D01-late`, the uninterrupted `straight` run and the abrupt switch `cut`.

## Run Fast-RUA locally

Use a compatible NVIDIA driver and idle devices assigned to you. The launcher samples occupancy and binds workers to distinct device UUIDs. Set the allowed indices for your host. The four-card mode requires four RTX 4090s. For one idle card, use `--gpus 1` with doctor and `--mode stream-1` when running.

```bash
export STREAMRUA_GPUS=0,1,2,3
./run.sh setup model
./run.sh weights --download
./run.sh doctor --model --gpus 4
./run.sh D05 --mode stream-4
./run.sh live --mode stream-4
```

Open [the live console](http://127.0.0.1:8765/) after warmup. In the browser or terminal, send the first line. Once the gripper lifts the carton, send the second. For a second swap, send the third once milk is in the air.

```text
把橙汁放进篮子里。
把橙汁放回原处，改把牛奶放进篮子。
把牛奶放回原处，改把橙汁放进篮子。
```

Click the checkpoint name in the console to follow [individual calls and their sources](docs/PROTOCOL.md). The highlighted line follows the latest control step. The command in the bar follows the displayed frame. The panel shows both step numbers.

To change your mind during a return, choose **Keep milk** or **Keep juice** while the gripper still holds that carton. Hover over a suggestion to read the Mandarin text it sends. Fast-RUA interprets that text just like a typed edit. If asked to clarify, name the carton. [See the wording tests and misses](experiments/models/README.md#editing-an-instruction--换个说法).

Use Escape in the browser or `/pause` in the terminal. Send `请解除暂停，恢复之前的任务。` to resume. The server binds to loopback. A session ends after one episode. Set `--timeout 240` for more time. The default deadline is 120 s after warmup.

In **Settings → Show versions and display delay**, the console estimates frame age and shows how long it took from sending text or releasing the microphone to seeing the first frame of that version. The [timing details](docs/PROTOCOL.md#local-browser--本机浏览器) explain how the browser and server clocks relate.

The live camera targets a 210 ms buffer from each step start. For a quicker view on a lightly loaded CPU, try `./run.sh live --mode stream-4 --display-ms 175`. The optional 135 ms buffer brought median frame age down to 166–169 ms in two CPU playback tests. The longest frame gap was 99.8 ms. [Check both settings on your host](docs/MEASUREMENTS.md#live-camera-delay) before choosing the shorter buffer. This setting affects the display only.

- `./run.sh setup` installs both simulation and model environments. Add speech separately. Set `STREAMRUA_HOME` before installation to relocate the default `.local/`.
- The [model manifest](requirements/weights.json) fixes a 10,350,019,328-byte weight file and processor assets. Rerun the downloader to resume. With an existing checkpoint, set `STREAMRUA_WEIGHTS` to its directory and run `./run.sh weights`. Allow extra disk for partial downloads, models and raw videos.
- `./run.sh reproduce D05` uses one idle card to regenerate the published actions with the unaccelerated checkpoint. Omit the case to check all inputs. This differs from CPU physics replay.

### Optional speech

```bash
./run.sh setup voice
./run.sh doctor --voice
./run.sh D07
./run.sh live --voice
```

`doctor --voice` streams [the synthetic Mandarin sample](assets/zh-correction-01.wav) through a separate local Zipformer process. It checks partial captions, the final transcript and a second silent utterance. D07 and the long story play this sample at its original speed. It was selected for an intelligible transcript.

In the local console, hold the mic button or focus it and hold Space. Start speaking when you see **Listening** and release to submit. Typing and submitting a correction cancels a recording. Only the final transcript can request an action. The app defaults to text, discards live audio after processing and logs text and transcripts locally. The browser tests used a virtual microphone. A physical mic still needs a local check.

### Audit new runs

Each run creates a new directory under `runs/` or `STREAMRUA_RUNS`. Use the printed paths as `RUN` and `COMPARISON`. Keep raw directories private, including failures.

```bash
./run.sh inspect "$RUN"
./run.sh verify "$RUN" --physics --all-frames
./run.sh compare --trials 20
./run.sh report "$COMPARISON" "$COMPARISON/report"
python3 tools/check_pairs.py "$COMPARISON/report"
```

After an allocation timeout and process exit, run `./run.sh compare --resume "$COMPARISON"`. This checks the source, revision, GPUs and completed ledger, then appends only unstarted trials. Completed failures keep their original slots. Preserve a truncated mid-trial ledger and start a fresh comparison.

## Scope, credits and release status

The interaction takes inspiration from [OpenAI Skydive](https://openai.com/index/meet-skydive/) and [OpenSky](https://github.com/saadkamal/opensky). This independent project uses [Fast-RUA](https://github.com/roboterax/Fast-RUA), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [MuJoCo](https://github.com/google-deepmind/mujoco). It makes no claim of affiliation or access to private systems.

The local candidate awaits the owner's code license decision and media rights review. MIT is proposed for original code. No license is granted here. See [third-party notices](THIRD_PARTY.md), [citation metadata](CITATION.cff), [contributing](CONTRIBUTING.md) and [CPU CI](.github/workflows/ci.yml).
