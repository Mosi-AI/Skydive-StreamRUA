# What was measured

[Home](../README.md) · [简体中文](MEASUREMENTS.zh-CN.md) · [Four-mode tables](data/schedules.md) · [Individual attempts](data/attempts.md) · [Case specification](../cases.json)

This protocol covers the assisted v0.1 runs. The [RGB-D experiments](CAMERA.md) cover [four parallel 9B replicas](http://127.0.0.1:8080/camera.html?lang=en#relay/peak), [9B decisions with a 4B actor](http://127.0.0.1:8080/camera.html?lang=en#parallel/peak), visual questions and [one- versus four-GPU trials](http://127.0.0.1:8080/camera.html?lang=en#performance) with separate inputs and timing definitions.

## One fixed scene

The reference task uses LIBERO's `libero_object/pick_up_the_milk_and_place_it_in_the_basket.bddl` with seed 0. A single owner resets the world once, settles it for 12 steps and drives a simulated Panda through seven-dimensional OSC_POSE actions at a target 20 Hz. Frame zero is the reset. Active motion starts at step 13. The agent uses a 640 × 480 `agentview` image and two crops. Offscreen multisampling is disabled. The gallery's closer view is a second rendering of the verified states, never a policy input.

| Component | Reference |
| --- | --- |
| Hardware | Four distinct NVIDIA GeForce RTX 4090 cards, driver 535.179, Intel Xeon Platinum 8362, Ubuntu 22.04 x86-64 |
| Simulator | [LIBERO f78abd6](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c), robosuite 1.4.1, MuJoCo 3.2.7, CPU OSMesa |
| Policy | Fast-RUA-4B-SFT, BF16, PyTorch 2.7.1+cu128, Transformers 5.6.2, greedy generation, no training |
| Weights | SHA-256 `9df2b14eab3608b60ad6dbdf07471ec4c2b64304561edd988aeeeb713123aab2` |
| Recorded runtime | Git `bd7ab98ab99d806aafe2ebc2d1e57338c7bd2019`. [Fingerprint](../streamrua/episode.py) `c6d35c3c5ca7651ec69479d392976ce3af8cad3c3497262d0a6e805e35913b77` |

The fingerprint covers runtime sources, the console, requirements and cases. The gallery and analysis tools can evolve independently. Later code adds a FIFO for arrivals during a control step, a second device check before CUDA, and experimental model and kernel options. Measurements stay attached to the recorded revision. [Source of the measurements](data/results.json) · [Package locks](../requirements)

## What the model receives

1. Simulator geometry identifies two candidate cartons, their image boxes and their physical positions. The agent sees the scene, ordered crops and a Mandarin prompt with the current request, active task and grip context. It scores valid single-token choices. A top-two margin below 1.5 maps to clarification. The explicit pause key bypasses inference.
2. The selected goal and anonymized measured positions enter the same model as text. The [motion prompt](../streamrua/program.py) gives fixed heights for approach, grasp, transport, placement and retreat, plus four examples in a different workspace. Each actual XYZ and gripper operation is decoded by the model. The controller checks support, proximity, reach, contact and the visual decision. It chooses orientation, tolerances, speed bounds and closed-loop control. The four examples provide a strong prior on action order. This experiment does not isolate unassisted planning or vision-only pose estimation.
3. Every moving review uses a new observation step. Two workers alternate in four-card mode. In single-card streaming, reviews and instructions share one replica. Reviews cannot change the owner. A visual contradiction asks for more frequent checks and blocks an unconfirmed contact transition. A real review consumes model time even when it confirms the plan. [Checks and dispatch](../streamrua/runtime.py)
4. Text or a non-empty ASR final advances the requested version. A new revision freezes the older program at the already available lines. Requests waiting for inference are coalesced. A stale reply cannot add movement. The active program retains its reversible portion until a checked replacement takes ownership. During motion, an observation older than 1.5 seconds or 30 steps, or a changed grip or hold state, triggers a retry.

The motion cache preserves constant system tokens only. In a representative request it reuses 512 of 572 prompt tokens in blocks of 64. It restores convolution and recurrent state as well as attention keys and values. All current measurements and visual tokens are processed anew. The experimental text-first visual prefix is disabled in the reference runs.

### Fused DeltaNet on one RTX 4090

An optional Triton kernel combines parts of the recurrent prefill. Enable it with `STREAMRUA_FUSED_DELTA=on`. The first real input of each workspace is checked against the original output and recurrent state. The four-mode campaign below used the original implementation.

Both passes use the [same 49 requests](data/probes/fused-delta.json), including a superseded request. The two implementations alternate which runs first. The second pass reverses the order. All 49 visual choices, option scores, raw top tokens and 3,689 emitted motion tokens agreed with the recorded 4B outputs in each pass. Pass one records equality flags and timings. Pass two also retains RGB and prompt hashes, scores, IDs and graph counters.

| First request starts with | Original p50 / p95 (ms) | Fused p50 / p95 (ms) |
| --- | ---: | ---: |
| Original | 315.64 / 328.63 | 291.23 / 304.42 |
| Fused | 316.34 / 327.62 | 291.46 / 304.69 |

Each sample sums visual inference and motion decoding through the first complete waypoint for one of the 45 motion requests. Camera acquisition, queuing, checks, physics and display are excluded. To repeat, use the model interpreter after setup and two fresh output directories.

```bash
source tools/env.sh
"$STREAMRUA_MODEL_PY" -Bu tools/delta_probe.py "$STREAMRUA_RUNS/original-first"
"$STREAMRUA_MODEL_PY" -Bu tools/delta_probe.py "$STREAMRUA_RUNS/fused-first" --fused-first
```

### Verifying several tokens in one pass

The optional [lookup decoder](../streamrua/lookahead.py) proposes up to five tokens from a repeated suffix in the current request. Fast-RUA checks the block with a causal mask. Only the matching prefix and the model's next greedy prediction can reach the existing line parser. The decoder selects the corresponding convolution and recurrent state and masks rejected KV slots. A new request starts with fresh motion state.

We ran [two alternating orders](data/probes/lookup.json) with fused prefill on both paths, using one RTX 4090. Both decoders matched all 49 recorded visual choices and all 3,689 recorded motion tokens each time. The 45 motion requests include one truncated reference. Numbers below are milliseconds. Each column shows the median and p95.

| First run of each order | Vision + first line, greedy | Vision + first line, lookup | Motion through last recorded token, greedy | Motion through last recorded token, lookup |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 297.3 / 307.6 | 265.6 / 307.7 | 1,095.1 / 1,662.3 | 606.6 / 916.7 |
| Lookup | 293.5 / 314.0 | 267.0 / 308.7 | 1,097.1 / 1,664.0 | 609.2 / 918.5 |

The larger gain came after the first line. First-line p95 changed little. These figures exclude cameras, scheduling, control and display. The reference trials used single-token decoding. To opt into this specific 4B variant for a new simulation, prefix its command with `STREAMRUA_FUSED_DELTA=on STREAMRUA_LOOKUP=6`. The probes below compare both decoders and use new output directories.

```bash
source tools/env.sh
"$STREAMRUA_MODEL_PY" -Bu tools/delta_probe.py "$STREAMRUA_RUNS/greedy-first" --lookup 6
"$STREAMRUA_MODEL_PY" -Bu tools/delta_probe.py "$STREAMRUA_RUNS/lookup-first" --lookup 6 --reverse
```

## Read one handover

[The narrated film](http://127.0.0.1:8080/inside.html?lang=en#c) puts six tracks on the same clock. For a request's exact input, select it under the video. The visual and motion prompts are separate model calls. [Shot list and rebuild instructions](../tools/inside/README.md).

In [D01](data/traces/D01.json.gz), the request after step 45 changes juice to milk. Every entry below is a measured server time in milliseconds from receipt.

| Event | Time |
| --- | ---: |
| Queued / assigned | 0.056 / 0.755 |
| Snapshot rendered | 95.611 |
| Vision forward | 133.565 – 242.658 |
| Complete physical step 49 | 160.742 – 196.595 |
| Complete physical step 50 | 210.856 – 239.858 |
| First complete XYZ returned / received | 483.313 / 496.858 |
| Validation complete / first new control at step 56 | 511.012 / 511.968 |
| First measured turn, end of step 59 | 694.880 |

The old program supplied steps 46–55. The arm advanced 54.80 mm toward juice before the new action reached the gate and 64.27 mm in total before turning. No old step followed handover. The largest gap during this correction was 51.37 ms. A 145.94 ms gap at step 22 appears in the full run, before the edit. See the [per-command measurements](data/episodes.json).

In [D01-late](data/traces/D01-late.json.gz) the horizontal clearance was 17.68 mm at step 208. Measured speed was 27.30 mm/s versus 111.14 mm/s in default D01. The live-speed variant moved 12.02 mm toward the old carton before receipt and 13.07 mm in total. Step 218 took over and step 220 turned after 596.99 ms. **This variant has its own approach speed.** The automatic D10 schedule always uses default D01.

## Motion and physical outcomes

Position differences at the fixed simulation timestep give velocity, acceleration and jerk. The join starts at the measured state and tests 4–12 control cycles, preserving a moving endpoint when feasible. If the newly authorized waypoint is identical, the existing velocity profile can be retained. The boundary check reserves braking distance and a lookahead based on observed upper-tail response time. A late change may continue an already authorized vertical descent above the fingers. The system cannot invent that descent or cross an old close or release boundary.

[Aligned measurements](data/motion.json) use steps 45–64 with the same state and initial speed. Each row is a single diagnostic episode. Heading changes exclude speeds below 5 mm/s.

| Episode | Min speed mm/s | Peak speed mm/s | Peak acceleration m/s² | Peak jerk m/s³ | Largest heading change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continue straight | 103.50 | 111.14 | 0.032 | 0.128 | 0.74° |
| D01 smooth handover | 64.34 | 160.89 | 1.394 | 14.855 | 58.71° |
| Abrupt switch | 61.96 | 174.83 | 2.199 | 43.879 | 74.42° |

For D01 the four-cycle polynomial has zero recorded starting error in position, velocity and acceleration. This is a property of the polynomial. The measured arm still has finite jerk. The abrupt switch turned earlier at 546.08 ms and changed heading more sharply.

- **Stall** means two consecutive active travel steps below 5 mm/s, including pending reversible travel. Reached-pose settling, deliberate pause, clarification and grip dwell are separate. A missed ordinary revision at a boundary fails. The blocking serial control can have long wall gaps even with zero slow simulated steps.
- **Lift** requires two finger pads on the carton and elevation of at least 8 cm for five consecutive steps. Basket success requires the last ten steps in the basket without gripper contact.
- **Return** requires table support, no gripper contact over the final ten steps, horizontal error ≤ 30 mm, height error ≤ 10 mm, tilt ≤ 5° and drift below 1 mm. Untouched means no gripper contact and less than 3 mm displacement. In D05, the returned juice ended 0.36 mm from home horizontally. Milk rose 188.4 mm.
- **Task success** follows the latest valid request plus the case's timing and motion checks. The native LIBERO predicate only tests milk in the basket. D02, D04 and D08 pass with that predicate false. [Outcome code](../streamrua/audit.py)

## Timing protocol

[Per-mode quantiles, startup and frequency](data/schedules.md) · [All trial rows](data/trials.csv) · [Step-level data](data/intervals.json.gz)

Each of 20 rotations schedules D10 and D08 under each mode. D10 repeats default D01. D08 requests the original object while v2 is in flight. A receiver holds the real v2 response until v3 arrives. The model worker and simulation keep running. D08 evaluates the v1 → v3 handover and response overlap, with no expected direction change. The first revised state is matched across modes. Later v3 images can differ and their match counts are reported separately.

| Mode | Worker allocation and scheduling |
| --- | --- |
| serial-1 | One reference card. Deliberately block physics on a revised instruction. |
| event-1 | Same card. Overlap commands with motion, without visual reviews. |
| stream-1 | Same card. Combine foreground commands and background reviews on one replica. |
| stream-4 | Four replicas. The same reference card takes normal commands. A second foreground replica handles bursts, and two others review frames. |

The prefix digest binds pre-change state, actions, camera hashes, actual model inputs, both prompts and backend identity. A matched group needs all four modes. Use only matched rows for comparisons. Queue time is assignment minus enqueue time. The snapshot can become ready after assignment. First XYZ measures motion generation from the second pass start. It excludes vision. Total return includes both passes. The first control begins at `env.step`. The turn ends on the first step that approaches the new target by more than 1 mm horizontally while moving away from the old one.

D10 four-card criteria are p95 turn ≤ 800 ms, p95 first valid action return to commit ≤ 60 ms, p95 step gap ≤ 65 ms, maximum window gap ≤ 100 ms, at least 19/20 successes, zero stalls and zero version errors. Pool step starts from the last pre-change step through turn + 5. D08 uses the entire burst through handover + 5. Full-run gaps begin at the first active step. Percentiles use rank ceil(p × n). Missing turns enter the distribution as positive infinity. All failures stay in the denominator.

D09 delays one real response by an extra second. Steps 34–53 ran completely inside the delay, with 111.03 mm of progress toward juice. The first response expired, the retry took control at step 63, and step 66 turned at 2,133.07 ms. D09 is excluded from D10.

### Reading the 160 trials

All 80 D10 trials passed. On matched trials the four-card mode turned 13.4 ms earlier than one-card streaming at the median of the within-pair differences. The p95 difference went the other way at +47.7 ms. Serial inference had the lowest median time to turn, 623.0 ms. It also blocked control for up to 528.1 ms in the edit window. The four-card maximum was 58.3 ms.

D08 passed 79/80. In [round 2 on one streaming card](http://127.0.0.1:8080/reference.html?lang=en#trial/D08/2), the second forward pass finished before the third request reached the receiver. The final object was correct but the concurrency requirement failed. The original trial stays in the denominator. All 20 four-card D08 runs passed. The v2 inputs matched across modes, while the final v3 inputs did not. The [timing table](data/schedules.md) reports D08 separately.

### Replay of all four schedules

We replayed [all 160 episodes](data/paired-replay.json) on CPU from the original records. The verifier checked 43,723 physical steps, 43,883 camera states including resets, 41,803 active control steps and the inputs for 3,390 model calls at 3,370 distinct within-episode steps. All replays agreed with their original records. The timing failure in `02-D08-stream-1` remains a failure. A correct replay of a missed deadline cannot turn it into a pass.

The first command checks the portable report against the trial table and interval archive. For a fresh campaign retain the raw output directory as `COMPARISON` and first create its report as described below. The other commands replay and merge those raw records. Full logs stay with the experiment.

```bash
python3 -B tools/replay_series.py --verify docs/data/paired-replay.json
./run.sh replay_series --replay "$COMPARISON" --output "$COMPARISON/replayed.jsonl"
python3 -B tools/replay_series.py --merge "$COMPARISON/replayed.jsonl" --data "$COMPARISON/report" --output "$COMPARISON/verified.json"
```

## Audio and browser

D07 plays [a 4,141.06 ms synthetic utterance](../assets/zh-correction-01.wav) through a local streaming ASR process in 42 chunks. Partials change only captions. The confirmed transcript is “还是橙汁不对改拿牛奶放进篮子”. The recording measured 156.66 ms from audio end to final, 634.57 ms from final to physical turn and 791.22 ms from audio end to turn. Playback start to turn was 4,936.02 ms. Four of 62 related preparation attempts matched the selected text. This fixture demonstrates the path, with no estimate of speech recognition accuracy or real microphone quality.

The live browser test uses a separate real simulation over loopback. It requires every step from the last pre-edit sample through turn + 5 in order, with no missing callbacks and maximum gap ≤ 100 ms in image load, canvas draw and subsequent animation-frame callbacks. That callback is a presentation proxy. The browser measures key to frame on its own clock. Age is an estimate calibrated by the minimum round-trip midpoint. The default display buffer is 210 ms. Raw server and client clocks are never subtracted directly. [Browser driver](../tools/browser/live.mjs) · [Report code](../tools/browser-report.py)

In a separate local Chromium diagnostic we changed only the browser noise suppression setting and played the D07 file through a virtual microphone four times per setting. With suppression on, all four transcripts substituted “箭子” for “篮子”. With suppression off, all four matched. On 16 other synthetic utterances with varied speeds and silence, each setting matched 11 exactly. The console requests suppression off by default and offers an opt-in setting. This diagnostic sent no arm commands and tested neither a physical microphone nor environmental noise.

### What the browser showed

Each row links to a separate four-card simulation. Times are in ms. **Commit** and **Turn** start at server receipt of the last revision. **Visible** starts at the last Enter key or the release of the microphone button and ends at the callback after the first turning frame. It includes the display buffer. Gap and loss columns cover the edit window. These are individual observations on the same host. Network latency to a remote browser is outside this test.

<!-- browser:start -->
| Input | Buffer | Commit | Turn | Visible | Max load / draw / callback gaps | Frames / lost / missing callbacks | Window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Keyboard](data/browser/20261216-084518-live-stream-4-moupac6o.json) | 210 | 514.0 | 655.7 | 855.8 | 70.6 / 64.8 / 79.9 | 19 / 0 / 0 | Pass |
| [Virtual mic](data/browser/20261216-084628-live-stream-4-m4lfflpe.json) | 210 | 462.7 | 587.4 | 946.6 | 54.7 / 65.0 / 69.2 | 18 / 0 / 0 | Pass |
| [Edit after resume](data/browser/20261216-084733-live-stream-4-8v6p092c.json) | 210 | 467.0 | 614.2 | 829.9 | 57.2 / 63.4 / 75.6 | 18 / 0 / 0 | Pass |
| [Three edits](data/browser/20261216-084838-live-stream-4-9mwe5mj7.json) | 210 | 542.3 | 688.7 | 908.4 | 57.5 / 61.4 / 80.8 | 19 / 0 / 0 | Pass |
<!-- browser:end -->

In the first [voice run](http://127.0.0.1:8080/reference.html?lang=en#display/20261216-084628-live-stream-4-m4lfflpe), Chromium played synthetic speech through a virtual microphone. ASR returned ten partials and the expected final transcript. Release to visible transcript took 234.4 ms. Press to visible turn took 5,658.9 ms including the utterance. A physical microphone has yet to be tested. In the first [burst](http://127.0.0.1:8080/reference.html?lang=en#display/20261216-084838-live-stream-4-9mwe5mj7), three edits reached the server within 322.3 ms. Versions 2 and 3 were retired before motion generation. The controller handed off directly from v1 to v4.

## Live camera delay

This CPU diagnostic replays the saved seven-axis commands in MuJoCo at 20 Hz. The [driver](../tools/display_probe.py) compares each state and source RGB hash against the recording. [Chromium](../tools/browser/display.mjs) receives JPEGs through the live console. Frame age runs from control step start to the first animation callback after drawing. All times below are in milliseconds. The experiment covers D01, D05, D07 and D01-late, starting at step 13. Each uses a fresh browser and simulator. Buffer order alternates by episode.

| Target buffer | Received | Age p50 | Age p95 | Callback gap p95 | Longest gap | Gaps over 100 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 210 | 1,591 / 1,591 | 248.14 | 257.15 | 66.90 | 91.10 | 0 |
| 175 | 1,591 / 1,591 | 207.06 | 222.83 | 66.80 | 90.80 | 0 |

The paired run used eight lightly loaded physical CPU cores on one socket. In an earlier run with unrestricted scheduling, gaps above 100 ms increased from 7 to 13 at the shorter buffer. Leave the default at 210 on a busy host. Rendering, JPEG transfer and browser scheduling all affect the measured delay. These numbers describe fixed-control playback. There is no fresh inference, speech recognition or live handover in this test.

We repeated the CPU test twice using 175 and 135 ms on a different set of eight lightly loaded cores. Each row covers 1,591 of 1,591 frames and 1,587 within-episode gaps. The shorter buffer reduced median frame age by 45.07 ms in [run A](data/probes/display-135-1.json.gz) and 41.74 ms in [run B](data/probes/display-135-2.json.gz). One gap reached 99.8 ms. A late render or a busy browser can push the gap over 100 ms. Start with the default on an unfamiliar machine. To select the shorter buffer use `./run.sh live --display-ms 135`.

| Probe | Buffer | Frame age p50 / p95 / max | Callback gap p50 / p95 / max | Gaps over 100 |
| --- | ---: | ---: | ---: | ---: |
| A | 175 | 211.33 / 220.49 / 253.34 | 50.0 / 67.1 / 84.2 | 0 |
| A | 135 | 166.26 / 177.39 / 206.04 | 50.0 / 66.9 / 99.8 | 0 |
| B | 175 | 211.18 / 221.34 / 253.86 | 50.0 / 66.9 / 83.2 | 0 |
| B | 135 | 169.44 / 175.94 / 206.04 | 50.0 / 67.0 / 88.2 | 0 |

[A separate D01 run](data/probes/display-135-short.json.gz) had a 115.6 ms presentation gap at the 175 ms setting. Steps 19 and 20 began 50.01 ms apart. Rendering step 20 finished 236.59 ms after its start, and consecutive frames reached the server queue 114.42 ms apart. All 284 frames arrived. The 135 ms run had a maximum gap of 83.1 ms. The `longest_gap` field gives both step numbers and the timing at each stage. A shorter buffer leaves less margin for late renders.

Recompute the table from [relative frame times](data/probes/display.json.gz) with Python 3.10+. For a new run, install the simulator and the locked browser packages with Node 24. Choose a new output directory. Omit `--short` for all four pairs.

```bash
python3 -B tools/display_probe.py --verify docs/data/probes/display.json.gz
python3 -B tools/display_probe.py --low-latency --verify docs/data/probes/display-135-1.json.gz
python3 -B tools/display_probe.py --low-latency --verify docs/data/probes/display-135-2.json.gz
python3 -B tools/display_probe.py --short --low-latency --verify docs/data/probes/display-135-short.json.gz

./run.sh setup sim
npm ci --prefix tools/browser --ignore-scripts --no-audit --no-fund
./run.sh display_probe --short --output runs/camera-pair
./run.sh display_probe --short --low-latency --output runs/camera-shorter
```

## Same grip, three instructions

We tried three revisions at [step 130 with juice](http://127.0.0.1:8080/reference.html?lang=en#branch/juice/130) and at [step 132 with milk](http://127.0.0.1:8080/reference.html?lang=en#branch/milk/132). Every run starts a fresh scene and invokes Fast-RUA-4B-SFT to select a goal and generate motion. We match the full view, two crops, measured poses, held carton and previous instruction against D05 and D04. The model receives only the current inputs. The controller has no access to the group or expected outcome.

In this [CPU FP32 study](data/branches.json), simulation time stops for inference. After generation the old program runs for ten more steps. Within each group, control and state hashes match through the last step before handover. The second program takes over at step 141 or 143. The viewer plays from the revision at 20 Hz. Shorter clips hold their last frame after completion. Each action label follows its own video frame. Pause or step to align the clips exactly.

| Already holding | Request | First generated waypoint in mm | Observed result |
| --- | --- | --- | --- |
| Juice | Deliver | `G -1 263 286` | Juice in basket |
| Juice | Return | `G 149 30 286` | 1.11 mm from home in XY, milk untouched |
| Juice | Swap for milk | `G 150 30 286` | Juice back, milk in basket |
| Milk | Deliver | `G -1 263 286` | Milk in basket |
| Milk | Return | `G -125 -239 286` | 0.50 mm from home in XY, juice untouched |
| Milk | Swap for juice | `G -125 -239 286` | Milk back, juice in basket |

The juice carton started at X = 150 mm. At the revision its measured center was X = 149 mm. Fast-RUA wrote 149 on the return and 150 on the swap. Both are within the controller's tolerance. The request to deliver the milk reauthorized the exact waypoint in flight and preserved the velocity profile. The other five revisions used a join from measured position, velocity and acceleration. All six completed with zero detected motion stalls.

Run `./run.sh branches --verify docs/data/branches.json` to reconstruct 1,960 steps and 1,180 frames from the programs and verify the source lines, controls, states and clips. For fresh inference use `./run.sh branches --output runs/three-edits` with a new directory, followed by `./run.sh branches --gallery runs/three-edits`. These measurements are separate from live latency and the four-GPU comparison.

## Same instruction, fresh starts

The [layout experiment](../tools/layouts.py) keeps the same BDDL task and 12 settling steps. Only the LIBERO initialization seed changes, from 1 to 6. Two independent worlds per seed receive the same Mandarin request to put the milk in the basket. The second run reverses the two crops and their corresponding anonymous coordinates. The stock 4B checkpoint scores the new images and greedily generates a complete program in CPU FP32. It has access to calibrated heights and object positions. The interpreter checks each command and computes OSC_POSE from measured feedback.

All 12 trials achieved two-finger lift and stable release in the basket, left the juice untouched and satisfied the native milk predicate. Peak lifts ranged from 188.32 to 189.17 mm. Per-step controls, simulation states and encoded video bytes match within each pair, so each pair shares one MP4. The [records](data/layouts.json) retain both input hashes, choices, scores, all 1,026 generated tokens including EOS, and decoded commands. Replay rebuilds 3,070 physics steps including settling from the original commands. This checks small position changes in one scene. It provides no evidence about interactive latency.

We repeated all 12 trials using [Fast-RUA-9B-SFT](data/layouts9.json) in a separate process. These runs reproduced the same physical outcomes, motion tokens, controls and video hashes. With the same inputs, the runner-up in 4B's visual scores was the other carton each time. For 9B it was the option to ask. Different models have different score scales. The [gallery](http://127.0.0.1:8080/reference.html?lang=en#layouts) shows each input at its actual crop order, the selected option and the top-two gap. The 13 distinct PNGs comprise six scenes, six milk crops and one unchanged juice crop.

[Fast-RUA-Qwen4-35B-A3B-SFT](data/layouts35.json) used BF16 on CPU. In all 12 independent runs, the next-highest choice was to list the drinks. Its winning choice, all 1,026 motion tokens, all 3,070 simulated steps and all six video files matched the other two models. The visual and motion prompts follow Qwen4’s chat template and have separate hashes. Run `./run.sh layouts --verify docs/data/layouts35.json` to check the simulations without model weights.

Each process used six CPU threads. The [interactive comparison](http://127.0.0.1:8080/reference.html?lang=en#layout/2/reversed/6) lists the two intervals for the selected seed and crop order. Vision includes image preparation and selection. Generation measures the full greedy motion call, excluding tokenization of its prompt. These times exclude checkpoint loading and simulation. The first request is included, so with 12 runs the nearest-rank p95 is the maximum. Dtypes, software versions and host load differ across runs.

| CPU model | Type | Vision in s, p50 / p95 / max | Program in s, p50 / p95 / max |
| --- | --- | ---: | ---: |
| 4B | FP32 | 7.53 / 8.89 / 8.89 | 33.70 / 34.61 / 34.61 |
| 9B | FP32 | 12.72 / 14.71 / 14.71 | 58.84 / 63.33 / 63.33 |
| 35B | BF16 | 34.53 / 88.25 / 88.25 | 54.00 / 56.59 / 56.59 |

The first command requires only the simulation environment. The second reruns inference with the installed weights and model environment. Allow at least 24 GB of available host RAM. No GPU is used. The third exports the new records in the gallery format. To check 9B, run `./run.sh layouts --verify docs/data/layouts9.json`. The [model guide](../experiments/models/README.md) covers the separate weights.

```bash
./run.sh layouts --verify docs/data/layouts.json
./run.sh layouts --output runs/new-layouts
./run.sh layouts --gallery runs/new-layouts
```

## A late change with a carton in the gripper

In [eight fresh starts](data/probes/late.json), we asked for a change with either 18 or 8 mm left in a lift, or 20 or 12 mm left in a carry. Each start used the same scene and one reset. We ran the full 4B model on CPU in FP32 with the images, candidate order and measured grasp from that step. After generation, the [test](../tools/late.py) kept the second program back for ten physics steps. This isolates the handover from inference latency. These trials are outside D10.

| Request | Starts | Triggered | Completed | Returned carton, XY error |
| --- | ---: | ---: | ---: | ---: |
| D04 · Put milk back | 4 | 4 | 4 | 0.40–1.09 mm |
| D05 · Return juice and deliver milk | 4 | 3 | 3 | 0.52–0.99 mm |

The juice lift passed through the 8 mm trigger between control samples. That start counts as untriggered. All seven triggered changes kept the two-finger grip and used the active program until the switch. No trial had two consecutive active steps below 5 mm/s. D05's 12 mm carry trial had one sample at 3.84 mm/s at step 172. The previous controller would have applied its braking guard at all seven requests. The [three frames and controller rules](PROTOCOL.md) show how an already generated, checked continuation adds usable distance without permitting release.

Rebuild all 2,954 steps with `./run.sh late --verify docs/data/probes/late.json`. The replay checks the state and three image hashes at each of the 15 requests, the submitted commands and the physical outcomes. To repeat inference with the installed model use `./run.sh late --threads 6 --output runs/late-4b` with a new directory.

The [9B](../experiments/models/results/late9.json) and [35B](../experiments/models/results/late35.json) checkpoints also ran all eight starts independently on CPU. Each matched all 1,212 motion tokens and 2,954 physical steps, including the missed trigger. Each scored seven passes in eight starts. The prompt and score checks use the native template of each model.

## Check playback speed and speech

The first player offers two angles for D05, D07 and D08. **Model view** shows the recorded full camera feed, compressed for playback. Use the model output panel for the actual input PNGs. **Studio** uses [an orthographic camera](../tools/stage.py), a display surface, studio lighting and shadows. The offline renderer steps the original controls in MuJoCo and verifies each state before drawing. The [camera index](data/stage.js) binds the 1,100 displayed frames to trace digests, state hashes, video hashes and measured timestamps. Switching views seeks to the corresponding physical step.

`./run.sh playback` decodes all 36 MP4s. [All 15,453 frames](data/playback.json) match their clocks. The main recordings use 7,522 frames, [9B and 35B GPU runs](../experiments/models/README.md) add 1,001 and 1,012 respectively. All three use measured step times rounded to milliseconds. The layout and three-instruction studies use 1,541 and 1,180 frames at 50 ms per simulation step. The comparison grid uses the union of step times, holding the latest available frame through any wait. The short film switches runs only at chapter boundaries.

The [narrated film](../tools/inside/README.md) adds 3,197 frames on a separate editorial clock. It preserves all 467 frames of the opening D05 and labels slow motion. Its 48 kHz track has 62 voiced intervals. At 257.797 s the D07 quotation matches the original waveform with correlation 0.99988. The four other audio tracks use 16 kHz. In D07, the D07 close-up, story and the short film, cross-correlation peaked at the expected sample.

## What can be recomputed

| Evidence | Scope |
| --- | --- |
| [Standalone ledger](data/attempts.md) | Includes all three direct-control revisions, early setup failures, physical failures and pilots. Browser and matched trials are separate. |
| [Control traces](data/traces/manifest.json) · [selected episodes](data/selection.json) | 19 physical replays, including 3 long tasks and the additional modes. All selected episodes have one reset. |
| [Decisions](data/decisions.json) · [original decoder](data/stock.json) | Three explicit pause commands bypassed inference. The 49 model attempts include a retry. 46 became active. Replayed tokens cover the recorded length of each response. |
| [Input perturbations](data/probes/attribution.json) | CPU FP32. Three image-order pairs. D05 renumbers the held carton too. Five motion prompts reuse the same goal. Changing all three XY inputs changed exactly nine lines. Hypothetical measurements were never executed. |
| [Motion cache](data/probes/motion-prefix.json) · [vision graph](data/probes/visual-graph.json) | Nine cache pairs agree on 745 tokens. Vision logits matched in 92/92 checks over 71 distinct inputs. Median vision forward fell from 106.39 to 99.57 ms. These are isolated experiments. |
| [Image preprocessing](data/probes/image-processor.json) · [visual prefix](data/probes/visual-prefix.json) · [tiny model tests](data/probes/tiny-cache.json) | The alternate text-first visual layout changed three choices versus the original and worsened p95. It stays off. A longer tiny BF16 test also showed divergence. |
| [Film timing](data/film.json) · [media hashes](data/media-sha256.json) | 1,107 film frames follow the integer-millisecond timestamps, with zero additional PTS error. The comparison holds the most recent real sample at each source time. No invented frames. |
| [Historical controllers](data/history/tools/README.md) | The first baseline made eight neutral steps and lifted the wrist 35.095 mm. It fails the current rule. Later goal-only experiments are also kept outside the arm counts. |

### Checking the fingers and support surface

The [contact reader](../streamrua/physics.py) resolves the geometry IDs at reset and reads the current contact pairs once per control step. A grasp still requires contact with both finger pads on the same carton. LIBERO checks containment and its own success predicate. On 7,134 states across 19 recordings, both the indexed reader and robosuite's separate queries matched every recorded flag. We alternated which ran first on each state. The [paired timings](data/probes/contacts.json) for both cartons had p50 / p95 of 1.431 / 1.671 ms with separate queries and 0.049 / 0.064 ms with the indexed reader. These CPU timings exclude rendering, physics integration and model calls. The scheduling comparison used the earlier reader. Run `./run.sh contacts D05` for one episode or `./run.sh contacts --output runs/contacts.json` for all 19.

### Image transfer and verification

[Two CPU measurements](data/probes/transfer.json) rotate three schedules six times on the same 49 recorded requests. In each run, all 294 sets per schedule matched the original scene and both close-ups by SHA-256. Time starts at the parent process and includes the two pipes, tokenization, image preprocessing and both checksums. The test omits GPU transfer, model inference and robot motion.

| Checksum schedule | First run p50 / p95 / max (ms) | Second run p50 / p95 / max (ms) |
| --- | ---: | ---: |
| Sequential | 13.86 / 15.63 / 27.85 | 13.37 / 14.19 / 22.63 |
| Parent checks during processing | 9.51 / 11.47 / 21.97 | 8.98 / 9.91 / 12.36 |
| Both processes check concurrently | 7.91 / 9.59 / 42.41 | 7.46 / 8.14 / 11.02 |

The first run had a longer worst case with both checks in flight. The current worker hashes immutable RGB bytes while preparing model inputs. The parent hashes the source images during inference. A mismatch blocks the reply before any motion reaches the controller. The original scheduling comparison predates this change. To repeat one block after installing the model environment and processor, run `./run.sh transfer --output runs/checksums.json` with a new output filename.

### Reproduction

Use the [installation instructions](../README.md) first. From the checkout root, CPU-only checks are

```bash
./run.sh decisions --verify docs/data
./run.sh replay D01 --all-frames
./run.sh replay story --all-frames
python3 tools/check_pairs.py
python3 tools/tables.py --check
```

For fresh model runs use new output directories. Attribution uses the model environment and about 21 GB for FP32 parameters on CPU. Reproduction needs one free RTX 4090.

```bash
./run.sh attribution --threads 6 --output runs/changed-inputs
./run.sh reproduce --output runs/decoder-check
```

To repeat the original scheduling revision, create a worktree from the project root and point it at the previously installed runtime. Use absolute paths. Keep the comparison directory printed by the last command, then run `./run.sh report "$COMPARISON" "$COMPARISON/report"` from the current checkout.

```bash
export STREAMRUA_HOME="${STREAMRUA_HOME:-$PWD/.local}"
export STREAMRUA_RUNS="$PWD/runs"
export STREAMRUA_GPUS=0,1,2,3
git worktree add --detach ../streamrua-measured bd7ab98ab99d806aafe2ebc2d1e57338c7bd2019
../streamrua-measured/run.sh compare --policy arm --trials 20
```

For the local browser measurement start `./run.sh live --mode stream-4` and use a second terminal. For the virtual-mic run start a new episode with `--voice` and change `text` to `voice`. Set `RUN` to the corresponding new server directory.

```bash
npm ci --prefix tools/browser --ignore-scripts --no-audit --no-fund
node tools/browser/live.mjs http://127.0.0.1:8765/ browser-run text
./run.sh browser-report "$RUN" browser-run/metrics.json --portable browser-run/clocks.json
```

Use a new output directory for each episode. The optional `pause` run sends Escape and resumes before changing the target. The `burst` run sends three edits 125 ms apart plus browser input overhead. It checks that the first plan remains active until the fourth request takes control. The report lists requests that became obsolete before motion decoding. Timing and completion in these extra runs are separate from D08 and D10.
