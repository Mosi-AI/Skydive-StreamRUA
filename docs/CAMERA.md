# v0.1 archive · How Fast-RUA sees and controls this table

[简体中文](CAMERA.zh-CN.md) · [Project](../README.md) · [Four-GPU archive](http://127.0.0.1:8080/history.html?lang=en) · [Four GPUs at 1×](media/legacy-camera-stream-real-en.mp4) · [Text only](media/camera-fleet-en.mp4) · [One GPU](media/camera-live-en.mp4) · [Inputs and commands](http://127.0.0.1:8080/camera.html?lang=en#rapid/4) · [Timing](http://127.0.0.1:8080/camera.html?lang=en#performance)

This guide covers the v0.1 camera experiments. In the four-GPU replay, four local Fast-RUA-9B-SFT replicas select lettered regions. The controller looks up positions from the first depth frame. For the latest recordings, open the [current demo](http://127.0.0.1:8080/?lang=en).

## Who controls the arm in the archived four-GPU replay?

Run `./run.sh preview` and open the [four concurrent calls](http://127.0.0.1:8080/history.html?lang=en&at=peak). The top lane tracks the latest request. The bottom lane tracks the plan actually moving the arm. Select a block on any of the four GPU lanes to inspect its image, prompt and replies received so far.

In the [mixed speech and text run](data/camera/mixed/trace.json), the script typed the first and last messages. At 6.028 and 18.278 seconds it streamed two synthetic Mandarin test clips, [switch to milk](../assets/relay/v2.wav) and [put it back](../assets/relay/v3.wav), to a local speech recognizer at normal speed. The final text reached Fast-RUA about 130 and 152 ms after the respective clips ended. Partial captions never trigger a request.

| Point in the replay | What happened |
| --- | --- |
| [Third request](http://127.0.0.1:8080/history.html?lang=en&at=v3) | The transcript was correct. GPU 6 misunderstood the return as a delivery. A later text message superseded the request. The invalid plan `BACK D, SEND A A` was discarded at step 422 and controlled zero steps. |
| [Four concurrent calls](method.svg) | GPUs 4 and 5 checked v2 against separate images. GPU 6 read the image for v3 while GPU 7 read all four messages. The four host-side inference intervals overlapped by 35.668 ms. |
| [Visual choice](http://127.0.0.1:8080/history.html?lang=en&at=vision#io) | GPU 7 resolved “the first carton” to juice, then answered `G A` using the [RGB view at step 412 and lettered crops](data/camera/mixed/15.webp). The program located region D in XY using the initial depth map. |
| [First move](http://127.0.0.1:8080/history.html?lang=en&at=line) → [Handover](http://127.0.0.1:8080/history.html?lang=en&at=commit) | The first `MOVE D 270` arrived 846.864 ms after the fourth request. The controller applied it at step 430, 851.425 ms after that request. The arm had continued v2 for 17 more steps. |

The [44-second edit](media/legacy-camera-stream-en.mp4) and [real-time recording](media/legacy-camera-stream-real-en.mp4) retain all 766 camera images from the same run. The edit changes the viewing pace and keeps both audio intervals at normal speed. The [control log](data/camera/mixed/trace.json) records the measured times. The size of the overlap window and the handover latency can change on a new run. Only the newest valid action can take control.

After installing the simulation and voice environments, run these CPU checks from the repository root.

```bash
./run.sh score-camera --public mixed
(source tools/env.sh && python3 -B -m tools.check_mixed)
python3 -B tools/draw_method.py --check
./run.sh playback
```

## A separate experiment with four text messages

The silent `relay` recording below used text for every request. The model understood the third message correctly and the last message took control at step 428. This run has its own timing data.

### Read the handover one decision at a time

Run `./run.sh preview` and open the [interactive replay](http://127.0.0.1:8080/handover.html?lang=en&pause=1#410), or watch the [52-second silent film](media/camera-decisions-en.mp4). The left side shows the simulated camera. The right side shows the variable parts of each prompt and the returned text. The object names beside the lettered crops are a legend for viewers. The model gets shuffled image regions and no simulator-provided map of names to letters or target coordinates.

- Start at [the fourth message](http://127.0.0.1:8080/handover.html?lang=en&pause=1#410). GPU 7 reads all four messages as text. At [the visual decision](http://127.0.0.1:8080/handover.html?lang=en&pause=1#421), expand the full prompt to see how the new sentence enters the image call.
- Compare [arrival of the first line](http://127.0.0.1:8080/handover.html?lang=en&pause=1#line) with [the actual handover](http://127.0.0.1:8080/handover.html?lang=en&pause=1#428). The former repeats the camera at step 427 with an updated receipt time. The latter is the first control step of v4. Expand the applied action for all seven values sent to `env.step`.
- Drag the cursor along the timeline. The GPU tracks mark the calls in progress. The film keeps the last input and output visible for reading. Select a block for the current question or a GPU for its displayed pair. Motion output stops at the last line actually received by that instant.
- The [edit map](data/camera/pacing.json) retains every frame from steps 401 through 769. The edit slows down the changes of mind, holds 15 decisions for reading, then plays the last transport at 4×. Use the [real-time player](http://127.0.0.1:8080/camera.html?lang=en#relay/peak) and monotonic timestamps for latency.

## Four independent GPUs and one moving arm

[39 s, uncut](media/camera-fleet-en.mp4) · [18 s, nine reading holds](media/camera-focus-en.mp4) · [Inspect the live overlap](http://127.0.0.1:8080/camera.html?lang=en#relay/peak) · [Recording](data/camera/relay/trace.json) · [Worker clocks](data/camera/overlap.json)

The user asks for orange juice in the basket, switches to milk, asks to put the carton back, then says **还是把最开始要的那盒放进篮子里。** (“Actually, put the first carton in the basket.”) These messages enter at steps 12, 146, 406 and 409 in one reset. Four full BF16 copies of Fast-RUA-9B-SFT were resident on separate RTX 4090s. No extra model is loaded on an edit. Only one version can submit a control at a time.

At [step 413](http://127.0.0.1:8080/camera.html?lang=en#relay/peak), the arm is still following `MOVE A 275` from version 2. Click any GPU to inspect its input. One **request** can use several **model calls**. Text resolution, transfer planning and motion generation take text only. The visual call receives a combined RGB image and text. The short film displays the changing part of each prompt. The page includes the instructions, worked examples and token IDs.

| GPU | Work at that instant | Input | Returned result |
| --- | --- | --- | --- |
| 4 | Review v2 | [Step 404](data/camera/relay/12.webp), holding D, put milk into basket | `D A`, discarded |
| 5 | Review v2 | [Step 405](data/camera/relay/13.webp), same request on a newer frame | `D A`, discarded |
| 6 | Read v3 | [Step 406](data/camera/relay/14.webp), holding D, return the milk | `D D`, no control submitted |
| 7 | Resolve v4 | Four messages in Chinese, no image at this stage | `把橙汁放进篮子里。` (put the juice into the basket) |

The four host-side generation intervals, from prepared tensors to completion, overlap for **53.684903 ms**. This measures concurrent calls on distinct pinned devices. It cannot show individual kernel occupancy. The requests at 404 and 405 are deliberate adjacent probes. In this film obsolete calls finish naturally so the later rejections are visible. The comparison below uses cooperative cutoff.

| From receipt of v4 | Event |
| --- | --- |
| 0.13 ms | The scheduler routes v4 to GPU 7 while the other workers are busy. The language call can start while [frame 409](data/camera/relay/15.webp) is rendered. |
| 226 ms | The new self-contained instruction arrives. Its corresponding image is passed to the same worker. |
| 505 ms | Vision returns `G A`. G is the juice and A is the basket in this reset. |
| 704 ms | The transfer plan is `BACK D, SEND G A`. D is still held. |
| 900 ms | The first line arrives, `MOVE D 270`. D maps to (−123.8, −237.8) mm in the initial depth map. The model supplies 270 mm. |
| [902 ms](http://127.0.0.1:8080/camera.html?lang=en#relay/19) | The new path joins the measured arm motion. Eighteen v2 steps followed the last edit. Version 3 never controlled the arm. Only v4 controls follow step 427. |
| 1,002 ms | The late v3 result is discarded. |
| 2,218 ms | The rest of the motion response has arrived. The controller has already been running v4 for over a second. |
| 2,411 ms | A new [view from step 447](data/camera/relay/16.webp) confirms `G A`. This review checks the requested pair, not physical success. |

The [replay](../streamrua/camera/score.py) verified 757 control steps and 758 frames. The juice was released and supported in the basket. The milk was 1.38 mm from its initial position. All 17 completed, non-obsolete checks agreed with the current request. Two old reviews and the old v3 request were discarded.

A [mixed four-GPU run](http://127.0.0.1:8080/camera.html?lang=en#parallel/peak) used 9B for dialogue, vision and planning, 4B for motion lines, a 9B reviewer and a second 9B decision worker. The last edit arrived at step 416. The arm switched 1,031 ms later. Two of 55 checks disagreed after a release had begun. A later view cleared the conflict before the next close. Its peak was **two** concurrent calls. A [short burst](http://127.0.0.1:8080/camera.html?lang=en#burst/peak) reached **three**. Those two older traces start the clock before input preprocessing. The [overlap audit](../tools/camera_parallel.py) preserves the different definitions. A single 9B worker can overlap inference with control but can only run one model call at a time.

## One GPU, two edits half a second apart

A carton is already in the gripper. The user asks for milk, then changes the order again half a second later. What did the network actually see? Who decided to put the carton down?

Run `./run.sh preview` from the repository root. Open the [second correction](http://127.0.0.1:8080/camera.html?lang=en#rapid/6) with **Pause at decisions** enabled. Select **Full input**. The request panel shows the complete record, including responses that arrived later. The live part of the player only reveals decisions at the matching time. Each still is the lossless image supplied before model preprocessing. It can differ from the current video frame because the arm keeps moving during inference.

### Follow a request end to end

In [this session](data/camera/rapid/trace.json), the three messages are **把橙汁放进篮子里。** (put orange juice in the basket), **换成牛奶。** (switch to milk) and **先把手里的放回原处。** (put the one in your hand back first). All three are scripted at simulation steps. A live operator can send free text through the same queue.

| Time from first edit | Input or response | Who controls the arm |
| --- | --- | --- |
| Before the edit | Fast-RUA 9B chose `G A` using the [first picture](data/camera/rapid/1.webp). The hand subsequently closed at G. | Version 1, moving the juice towards the basket |
| [0 ms](http://127.0.0.1:8080/camera.html?lang=en#rapid/4) | The milk request and an image from step 146 enter the pipeline. | Version 1 |
| +400 ms | Vision answers `D A`, identifying milk and the basket. | Version 1 |
| [+500 ms](http://127.0.0.1:8080/camera.html?lang=en#rapid/6) | A third request supersedes version 2. Its image comes from step 156. | Version 1 |
| [+603 ms](http://127.0.0.1:8080/camera.html?lang=en#rapid/7) | Version 2 reaches a line break after seven tokens, `MOVE G 270`. The worker stops that generation. No line from version 2 reaches the robot. | Version 1 |
| +914 ms | The new visual reply is `G G`. Repeating the letter requests a return to its original place. | Version 1 |
| [+1,115 ms](http://127.0.0.1:8080/camera.html?lang=en#rapid/9) | The first accepted command is `MOVE G 278`. Remaining commands are still being generated. | Version 3 from step 169 |
| [+1,967 ms](http://127.0.0.1:8080/camera.html?lang=en#rapid/10) | The first review after takeover returns `G G` on another image. | Version 3 |

The last correction took **615 ms** to reach the first new control step. Version 1 continued for 12 steps during that interval. The replay verifies 275 actuator steps and 276 image frames, including the initial settled view. The orange juice ended 0.641 mm from its initial position. Times in the table round the logged clock to the nearest millisecond.

The last part of the visual prompt is shown below. The [full template](../streamrua/camera/policy.py) explains the letters, order of answers, correction rules and how to ask for clarification. The model receives **one combined RGB image** plus text. The image contains the latest selected view above the original region crops.

```text
Gripper: holding G.
Previous user request: 把橙汁放进篮子里。
Previous user request: 换成牛奶。
User: 先把手里的放回原处。
```

The visual call returned `G G`. The action call then received tool instructions, five worked examples with unrelated letters and this final line, `Holding G, goal G G:`. It generated the following program.

```text
MOVE G 278
MOVE G 95
OPEN
MOVE G 265
END
```

`G` names a measured location on this table. Its XY was **150.1, 30.4 mm**. The network chose the letter and Z height in millimetres. The first waypoint became (0.1501, 0.0304, 0.278) metres in the controller. Support measured at the wrist can end a loaded descent early. `OPEN` still requires an explicit model command. Expand the seven control values below the input panel to see the actual `env.step` call for the selected frame.

In the separate [D02 assisted recording](http://127.0.0.1:8080/four.html?lang=en&pause=1#D02/cue/6), `G 150 30 237` uses **G as a move opcode** followed by X, Y and Z in millimetres. D01–D10 receive measured object coordinates and contact information throughout. They have their own [protocol](PROTOCOL.md) and [four-mode study](MEASUREMENTS.md).

## The sensor boundary

| Source | Available during control | Purpose |
| --- | --- | --- |
| MuJoCo camera | 640 × 480 RGB at control steps, depth at initialization, camera pose and intrinsics | Observe motion and measure the table once |
| Simulator arm sensors | End-effector pose, finger positions and wrist force | Estimate velocity, acceleration, grip and support, then track the moves |
| [RGB-D processing](../streamrua/camera/sensors.py) | A shuffled list of every sufficiently large connected component above the table within fixed workspace and height limits | Generate the first-frame crops and derive XY from the visible top surface |
| Fast-RUA | User dialogue, gripper estimate, RGB view with lettered details, operating instructions and examples, earlier model outputs as applicable | Choose the item and destination, plan and generate commands, reread the task on fresh images |
| [Controller](../streamrua/camera/control.py) | Letter to XY mapping, measured arm state, program lines and version numbers | Check syntax and workspace, join trajectories, map to translation, rotation and gripper control |
| [Independent physics replay](../streamrua/camera/score.py) | Named object poses, contact predicates and the expected outcome | Score only after the episode |

The simulator supplies accurate calibration and synthetic depth. The model sees all candidate patches and learns the action format from examples, including typical grasp heights and how to return a held item before picking up another. It never receives a list of object coordinates, the answer key, instance masks, contact labels or a task success bit. The only name next to a patch in the input is its letter. Human-readable labels in the viewer are annotations.

The catalogue is static for an episode. The full RGB view is refreshed, but a moved object can leave its patch behind. Occlusion, two touching regions, a tilted object or a bad finger reading can defeat this approach. Hand state comes from the last close command and a measured finger gap between 5 and 75 mm. This is a constrained tool-using agent with a Cartesian controller. It does not output raw motor torques or learn grasp geometry from scratch. All results are for one simulated scene.

## What changes on a correction

- **Direct** passes up to four recent messages and hand state into the visual call. The visual reply goes into the action prompt. A review repeats the visual question with a newer image.
- **Resolved** turns the recent dialogue into a complete instruction. The visual answer goes directly to the motion prompt. Reviews repeat the text and visual calls on a new view.
- **Planned** uses a language call to turn a correction into one self-contained request. The visual call identifies the pair. Another call writes a short transfer plan such as `BACK G, SEND D A`. A model translates it to motion lines. A review repeats the resolution and vision calls. See the [resolved instruction](http://127.0.0.1:8080/camera.html?lang=en#online/4). There is no programmatic translation from drink names to addresses.
- **Checks** compare the latest visual answer with the active goal. Reviews do not establish grasp success or correct a wrong plan. A later agreement can clear a disagreement. A remaining conflict blocks a new gripper transition. An invalid plan or `Q` stops this experimental session. The assisted v0.1 console has its own clarification flow.
- **Handover** separates the requested version from the owner of the robot. A fresher edit supersedes a queued request or stops obsolete inference at the next checked response or complete line when `--preempt` is enabled. Accepted movement continues. The first replacement must be a valid `MOVE` from the observed hand state. A changed path joins the current position, velocity and acceleration. A pending edit cannot start an old finger action or continue a descent below the clearance boundary. Missing that boundary is recorded as a failure. Explicit pause is separate.
- **Runtime** uses resident workers, detached scene rendering in wall mode and line streaming. CUDA graphs can accelerate vision and decode. Exact fixed instruction prefixes are eligible for hybrid cache reuse within a worker. Dialogue, image tokens, dynamic hand state and answers are computed afresh. In the [4B](data/camera/predictions-4b.json) and [9B](data/camera/predictions-9b.json) CPU checks, optimized and stock greedy decoding reproduced 442 output tokens over 27 requests, with 2,304 prefix tokens reused. This test checks parity, separate from the GPU timing trials.

## What was measured

The [single-correction series](data/camera/series.json) and [double-correction series](data/camera/interruptions.json) use Fast-RUA-9B-SFT in BF16 on one warmed RTX 4090. The first edit arrives at step 146 during transport. The second, where present, arrives at step 156. Each trial resets the scene. The first study rotates through all six permutations of three methods. The second alternates the order of two methods. Every attempt is retained. Times start at text receipt for the **last** edit and end at the first step of the new version. With six observations nearest-rank p95 is the maximum.

| Strategy | Passed | Median | p95 |
| --- | ---: | ---: | ---: |
| Separate planning | 5/6 | 1,112 ms | 1,228 ms |
| Direct, capture when free | 6/6 | 875 ms | 971 ms |
| Direct, capture on receipt | 6/6 | 773 ms | 1,095 ms |
| Two edits, finish obsolete output | 0/6 | No switch | No switch |
| Two edits, cut obsolete output | 6/6 | 603 ms | 728 ms |

A failed planned trial switched but [disagreed on a visual check](http://127.0.0.1:8080/camera.html?lang=en#conflict/12). Its handover is included. The median improved with immediate capture, while its slowest observation was longer than deferred capture. Without interruption the final edit never took control before the [clearance limit](http://127.0.0.1:8080/camera.html?lang=en#bound/6). The longest control interval in the interrupted group was 134.971 ms. The 20 Hz target does not guarantee every deadline. These small studies do not estimate general task success.

The [location study](http://127.0.0.1:8080/camera.html?lang=en#points) compares direct normalized pixel predictions against a letter chosen from depth regions. Pixel distance and planar millimetres measure different quantities. The [visual questions](http://127.0.0.1:8080/camera.html?lang=en#models) separately measure the selected pair. They do not execute actions. Six held-object questions cover only two distinct views.

## Reverse the opening orders

The [paired player](http://127.0.0.1:8080/choices.html?lang=en#original/7) keeps both final messages identical. The user asks to return the carton, then to deliver “the first carton.” Reversing the opening orders changes which carton reaches the basket. Reassigning the letters changes the visual answer again. All four independent physics replays passed. The script controls the messages and their submission steps. The scoring target is read after the episode.

| First order | Letter seed 34 | Letter seed 97 |
| --- | --- | --- |
| Juice | [G A](data/camera/juicefirst/trace.json) | [C G](data/camera/juiceagain/trace.json) |
| Milk | [D A](data/camera/milkfirst/trace.json) | [D G](data/camera/milkagain/trace.json) |

## Last-edit timing on one host

[Inspect each trial](http://127.0.0.1:8080/camera.html?lang=en#performance) from receipt of message 4 to its first control step. The four-GPU batch ran first. Both groups used the same controller, scene and eight scheduled checks. The two input orders alternated over six blocks. With six observations per row, nearest-rank p95 is the maximum.

| Workers | Input order | Median | p95 | Passed |
| --- | --- | ---: | ---: | ---: |
| [One GPU](data/camera/scaling-1.json) | Image first | 1,070 ms | 1,153 ms | 6/6 |
| [Four GPUs](data/camera/scaling-4.json) | Image first | 1,017 ms | 1,087 ms | 6/6 |
| One GPU | Resolve during rendering | 916 ms | 980 ms | 6/6 |
| Four GPUs | Resolve during rendering | 840 ms | 926 ms | 6/6 |

On one GPU the fourth message replaced the third in the queue every time. With four GPUs both messages always reached separate replicas. Version 3 never controlled the arm. In a separate [pilot](data/camera/scaling-probe.json), periodic reviews conflicted with the mandatory check at step 405. Nine of twelve attempts failed the protocol. The matched trials used only the eight scheduled checks. The slow film uses different review timing and lets superseded calls finish to show the overlap.

In [12 more four-GPU trials](data/camera/scaling-route.json), text resolution overlapped rendering and obsolete calls could be cut. The extra transfer-planning call produced a median final handover of 925 ms and a maximum of 953 ms. Passing the visual answer directly to the same 9B replica’s motion prompt took 713 ms and 733 ms respectively. Both paths passed 6/6. The controller targets 50 ms intervals. Four intervals exceeded 100 ms in the first path and one in the second. These timings describe this dialogue on this simulated table.

### Keep the transfer plan with the 4B actor

In separate local browser runs, a virtual microphone played the same Mandarin correction, transcribed as “不对改拿牛奶”. A 4B actor working directly from the 9B visual answer carried the juice toward the milk. The wrist force check stopped the run. A new [stream check](../streamrua/camera/session.py) rejects a line that would carry the previous item to another location before returning it. It caught the same error at step 179 on a repeat. Both attempts count as failures. In the run where 9B wrote a separate plan, the 4B moves took over at step 178. Replay verified 544 controls and 545 frames. Milk reached the basket and juice ended 1.814 mm from its starting location. Browser input logs stay on the recording host. These examples cannot estimate a success rate.

### Decoder latency and agreement

GPUs default to `--engine stream`. The optional `--engine lookup` proposes continuations only during motion generation, using this request’s prompt and generated tokens. The same model verifies blocks of up to six tokens causally before emitting the corresponding lines. We replayed each completed motion prompt in both orders on one idle RTX 4090. Times below are medians.

| Prompt set | Calls per decoder | First line, stream / lookup | Total, stream / lookup | Prompts with identical outputs |
| --- | ---: | ---: | ---: | ---: |
| [4B](data/camera/lookup-4b.json) | 32 | 122 / 129 ms | 658 / 412 ms | 16/16 |
| [9B](data/camera/lookup-9b.json) | 48 | 171 / 163 ms | 1,020 / 556 ms | 24/24 |
| [9B, new dialogues](data/camera/lookup-dialogue.json) | 24 | 171 / 135 ms | 1,486 / 975 ms | 10/12 |

For one 4B prompt both BF16 paths differed from the older FP32 recording. In the new dialogues two 9B calls changed `MOVE C 98` to `MOVE C 96` under lookup, reproducibly in both orders. The full episodes still succeeded. The default remains single-token decoding. Faster completion of a whole response need not reduce first-line or handover latency.

### Rechecking a new image against the same dialogue

`--engine history` keeps at most one current text prefill per replica, including attention KV, convolution and recurrent state. It decodes the answer again and processes each image afresh. The session, version and unpadded input tokens must match exactly. A revision or another process can only benefit from the fixed prefix. Eager fallback, a generation error or invalid input invalidates the snapshot. See the [reuse boundary](../streamrua/camera/history.py).

The [replay and per-call records](data/camera/history.json) cover four new runs of the paired dialogues above. Of 36 text resolutions, 20 used no dynamic state and 16 reused a total of 1,928 input tokens including fixed text. Twelve hits led to a fresh image call. Four were cut after text resolution because another edit had arrived. Against the same 16 calls with identical input IDs in the earlier stream batch, median time to the first text token went from 51.167 to 7.183 ms. Median time to the complete sentence went from 196.204 to 149.026 ms. All resolution output IDs agreed across the two batches. These are text-only timings from separate runs. They cannot predict overall handover latency.

## Reproduce locally

Start with the [system requirements](../README.md). Use the project root and unique output paths. To check supplied records, no weights or GPU are needed.

```bash
./run.sh setup sim
./run.sh doctor
./run.sh test
./run.sh score-camera --public rapid
./run.sh score-camera --public conflict --expect-failure
./run.sh grounding verify --physics
./run.sh vision-pairs
./run.sh camera-report docs/data/camera/series.json
./run.sh camera-report docs/data/camera/interruptions.json
./run.sh scaling-report docs/data/camera/scaling-route.json
./run.sh camera-lookup docs/data/camera/lookup-dialogue.json
./run.sh camera-history docs/data/camera/history.json
./run.sh camera-decisions handover-film --lang en
```

Wall-clock examples use one **idle** RTX 4090. Set `STREAMRUA_GPUS` to devices you are authorized to use. The runtime samples utilization, memory and process ownership and checks again in the worker. The allocator skips occupied devices. Skip the optional 9B download for a 4B-only run.

```bash
./run.sh setup model
./run.sh weights --download
python3 experiments/models/download.py 9b --download
export STREAMRUA_GPUS=0,1,2,3
export STREAMRUA_FUSED_DELTA=on
./run.sh camera '把橙汁放进篮子里。' --turn 146 '换成牛奶。' \
  --turn 156 '先把手里的放回原处。' --vision 9b --actor 9b \
  --strategy direct --clock wall --gpus 1 --review-every 42 --preempt
./run.sh camera '把橙汁放进篮子里。' --turn 26 '换成牛奶。' \
  --vision 4b --actor 4b --strategy direct --clock wall --gpus 1 --review-every 36
```

Each command prints its new run directory. Use `./run.sh score-camera RUN_DIRECTORY --expect return` for the first example or `--expect milk` for the second. The scorer opens a new simulator, checks every step and input frame, recomputes controls and reads the object states there. The requested score is never passed to the executing policy.

For the live browser, open the loopback address printed after startup. Omit `--voice` and the voice install for text only. Push-to-talk uses an independent local Mandarin recognizer. Only the final transcript changes the request. A browser test used a virtual microphone playing a scripted audio excerpt at its original speed. No physical microphone was tested.

```bash
./run.sh setup voice
./run.sh camera --port 0 --voice --vision 9b --actor 9b --gpus 1 \
  --clock wall --strategy direct --review-every 36 --preempt
```

For a larger decision model and a smaller action writer, the following command runs two CPU workers. It can be slow and needs memory for both full FP32 models. Step-clock playback advances at 20 simulated steps per second and omits inference waits. The earlier [swap](http://127.0.0.1:8080/camera.html?lang=en#swap/3) uses the first resolver prompt. The [repeat](http://127.0.0.1:8080/camera.html?lang=en#repeat/3) includes the revised prompt after a [failed reference resolution](http://127.0.0.1:8080/camera.html?lang=en#ambiguous/3). The exact old prompts remain in the traces.

```bash
./run.sh camera '把橙汁放进篮子里。' --turn 146 '换成牛奶。' --check 167 \
  --vision 9b --actor 4b --strategy planned --gpus 0 --clock step
```

To reproduce the four-worker film conditions, use four idle GPUs. The first example keeps superseded generations running. A normal interactive session can use `--preempt` to free a worker earlier. `--early-text` starts the language call before the RGB image is ready. Vision still waits for the exact image requested for that edit.

```bash
STREAMRUA_FUSED_DELTA=on ./run.sh camera '把橙汁放进篮子里。' \
  --turn 146 '换成牛奶。' --turn 406 '先把手里的放回原处。' \
  --turn 409 '还是把最开始要的那盒放进篮子里。' \
  --gpus 4 --vision 9b --actor 9b --clock wall --strategy planned \
  --early-text --review-every 42 --check 404 --check 405 --budget 1100
./run.sh score-camera RUN_DIRECTORY --expect juice
./run.sh score-camera --public relay
./run.sh camera-parallel
./run.sh camera-fleet film-four --lang en
```

For the split run, use `--actor 4b --vision 9b --gpus 4`, move the final edit to 416, set `--review-every 6 --preempt` and omit `--early-text` and the two manual checks. With two idle cards, `--vision 9b --actor 4b --gpus 2 --clock wall` assigns one worker per model. The mixed recording on the step clock used CPU workers.

For the full one-GPU comparison and CPU verification, use fresh directory names. The aggregate reports require a complete six-block run.

```bash
./run.sh camera-series carry-batch
./run.sh camera-report carry-batch --output carry-results.json --workers 4
./run.sh camera-series interrupt-batch --study interrupt
./run.sh camera-report interrupt-batch --output interrupt-results.json --workers 4
./run.sh camera-predict 4b pred-4b --threads 6
./run.sh vision-pairs --rerun 9b --output answers-9b.jsonl
./run.sh camera-live film-en --lang en
```

Once both dense checkpoints and four idle, authorized GPUs are available, reproduce the comparisons in fresh directories. Run these batches sequentially. Use the same cards for the local dialogue batches. Both batches are replayed in the simulator.

```bash
./run.sh camera-scaling four-gpus --gpus 4
./run.sh camera-scaling one-gpu --gpus 1
./run.sh camera-scaling two-paths --gpus 4 --schedule route
./run.sh scaling-report four-gpus --output four.json --workers 4
./run.sh scaling-report one-gpu --output one.json --workers 4
./run.sh scaling-report two-paths --output paths.json --workers 4
./run.sh camera-dialogue orders
./run.sh camera-dialogue orders-history --engine history
./run.sh camera-history orders-history --reference orders --workers 4 --output reused.json
./run.sh camera-lookup motion-4b --run 4b
./run.sh camera-lookup motion-9b --run 9b
./run.sh camera-lookup motion-extra --run 9b --dialogue
```

Keep raw browser recordings and prompts private. The exporter accepts only scripted local episodes. The videos include simulator assets covered by [third-party notices](../THIRD_PARTY.md).
