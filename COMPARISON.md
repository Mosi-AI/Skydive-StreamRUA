# From spoken correction to physical control

[Project overview](README.en.md) · [简体中文](COMPARISON.zh-CN.md) · [Timing CSV](docs/data/timings.csv) · [Actions and source digests](docs/data/comparison.json)

A robot is carrying a red block toward one of two bins in RoboTwin 2.0. The speaker switches the destination in flight. We start at **the first audible packet of that correction** and stop at the first control step driven by the new request. Speech duration, recognition, model inference and the wait for actuation all count.

![Serial and streaming takeover times](docs/ui/comparison.en.svg)

## Two independent runs per layout

Both conditions used GPT-6.3 Astra with a persistent session. Each pair matched on initial simulation state, initial RGB-D observation, audio files, recognizer, transcript and direction. Actions before the correction can differ. The original study included a third condition with explicit history. This page reports its designated primary comparison.

- **Serial** uploads a fresh image on correction and waits for the full response before executing.
- **Streaming** can execute a complete validated command at the next control boundary. It can reuse a fully uploaded image up to 12 seconds old within that session. The model sees the image age and current encoders and can request a fresh observation. The prompt also encourages compact numeric formatting.

Both used the same request to carry slowly, a full-sentence correction and cancellation at final ASR. The simulation used 10 Hz control, 250 Hz PhysX and 640 × 480 RGB-D. An audible 40 ms packet contains at least one 10 ms window with RMS ≥ 412 in 16-bit PCM. Host clocks measure the start of the first non-hold control cycle for the new instruction. Turn confirmation is separate.

| Median from audible onset | Serial | Streaming |
| --- | ---: | ---: |
| ASR final | 2.108 s | 2.107 s |
| First complete MOVE | 5.999 s | 4.292 s |
| **Physical takeover** | **6.604 s** | **4.396 s** |
| Turn confirmed at 10 Hz | 6.903 s | 4.696 s |

## Every matched pair

Both passed 12/12 with zero stale starts. In every run, the gripper held the moving block at speech onset. At takeover, the previous move still had control steps remaining in 6/12 serial and 7/12 streaming runs. In others, it could have reached its commanded endpoint.

| Seed | Voice | New bin | Serial | Streaming | Reduction |
| ---: | :---: | :---: | ---: | ---: | ---: |
| 16 | ZH | Right | 7.250 s | 4.406 s | 39.24% |
| 17 | EN | Left | 4.923 s | 3.986 s | 19.02% |
| 18 | ZH | Left | 6.346 s | 4.885 s | 23.02% |
| 19 | EN | Right | 5.463 s | 3.788 s | 30.65% |
| 20 | ZH | Right | 7.396 s | 4.407 s | 40.42% |
| 21 | EN | Left | 6.041 s | 4.387 s | 27.37% |
| 22 | ZH | Left | 7.121 s | 5.696 s | 20.01% |
| 23 | EN | Right | 5.406 s | 4.114 s | 23.91% |
| 24 | ZH | Right | 6.862 s | 4.782 s | 30.31% |
| 25 | EN | Left | 6.250 s | 4.212 s | 32.62% |
| 26 | ZH | Left | 8.121 s | 5.208 s | 35.87% |
| 27 | EN | Right | 7.645 s | 4.104 s | 46.32% |

The reduction is **33.43%** using `100 × (1 − streaming median / serial median)`. Resampling 12 whole layout pairs with replacement 100,000 times using seed 20261217 gives a **26.03%–40.77%** percentile 95% interval. The median of individual reductions is 30.48%. Seven pairs reached 30%. All takeovers exceeded one second. Service load and stochastic generation can affect results.

## How much comes from streaming alone?

[Additional paired data](docs/data/other-pairs.json) uses the same ratio of medians. The conditions differ across studies, so their timings are reported separately.

| Study | Serial → Streaming | Reduction | Faster edits | Success among completed runs |
| --- | ---: | ---: | ---: | ---: |
| RoboTwin, same session policy and fresh images | 7.374 → 5.702 s | 22.68% | 7/8 | 8/8 each |
| RoboDojo, browser voice with two edits | 10.232 → 8.728 s | 14.69% | 15/16 | 7/8 each |

The supplementary RoboTwin study repeated four layouts twice. Both arms of that study suggested an 8–11 second lateral move in the prompt. The main study removed this suggestion. Two externally interrupted serial RoboDojo sessions were retried to obtain complete data. Counting interruptions, serial passed 5/8 first attempts and 7/10 total attempts. Streaming passed 7/8. The LIBERO selection has no comparable serial arm. These are custom interaction tests and carry no official benchmark score.

## Inspect the movement

Run `./run.sh verify` to recalculate the statistics. With `./run.sh preview 8127` running, open `http://127.0.0.1:8127/?lang=en#compare`. Select a seed and drag the time slider. The [trajectories](docs/data/movement.json) sample the last completed physics substep every 20 ms. Each run starts at its own block position at speech onset. Positive displacement points toward the new bin. These evaluation readings are collected offline.

The demonstration films are independent of these 12 pairs. Computing final-recognition-to-takeover time within each run gives medians of **4.408 s** for serial and **2.314 s** for streaming. [Motion and response in individual films](docs/v05/performance.md) · [Reproduction guide](docs/v05/setup.md)
