# Spoken corrections and motion continuity

[简体中文](performance.zh-CN.md) · [Home](../../README.en.md) · [Setup](setup.md)

## Serial vs streaming

A user changes the destination while the robot carries a red block. Each of 12 pairs matches the initial layout, model, first observation, audio and task direction. The clock starts at the first audible packet. Takeover occurs at the first active control tick owned by the new utterance.

![Matched serial and streaming stages](demos/performance.en.svg)

| Metric | Serial | Streaming |
| --- | ---: | ---: |
| Onset to ASR final | 2.108 s | 2.107 s |
| Onset to complete action | 5.999 s | 4.292 s |
| Onset to takeover | 6.604 s | 4.396 s |
| Onset to confirmed turn | 6.903 s | 4.696 s |
| ASR final to takeover | 4.408 s | 2.314 s |

Each row reports a median. For the final row, subtract ASR final time from takeover within each episode before taking the median. Both groups succeeded in 12/12 runs with zero stale starts. Median onset-to-takeover time fell by 33.43%, with a 95% paired bootstrap interval of 26.03% to 40.77%.

Serial waits for the full reply. Streaming can start at the first valid action and also permits recent image reuse and more compact numbers. The 33.43% reflects this complete configuration. A separate eight-pair study held session policy fixed and used fresh images on both sides, yielding 22.68%. [Methods and individual pairs](../../COMPARISON.md) · [Timing CSV](../data/timings.csv)

## Motion in individual demonstrations

Each row below describes a single, separate custom simulation. Different tasks, cameras, instructions and model behavior preclude inferring a speedup or official benchmark score from the films. All times are in seconds.

| Demo | Duration | Request time | Overlap | Moving during requests | Longest pause | Physics checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Orange juice came first](demos/juice/audit.json) | 63.27 | 34.04 | 23.24 | 68.3% | 4.12 | Pass |
| [Milk came first](demos/milk/audit.json) | 61.53 | 36.70 | 30.41 | 82.9% | 0.00 | Pass |
| [Change the destination](demos/redirect/audit.json) | 71.71 | 24.85 | 16.59 | 66.8% | 0.63 | Pass |
| [Two arms, two deliveries](demos/team/audit.json) | 192.36 | 73.49 | 50.07 | 68.1% | 11.78 | Pass |
| [Return the car, fetch shampoo](demos/car/audit.json) | 241.78 | 50.43 | 23.01 | 45.6% | 16.28 | Incomplete |
| [Return the bottle, fetch the car](demos/shampoo/audit.json) | 270.99 | 76.33 | 29.41 | 38.5% | 16.57 | Incomplete |

Open a task to inspect scoring, contact evidence and timing. The two-arm film retains a pause after a rejected collision check. The model moved one arm clear and planned again.

| Model output | Lookaheads | Actions | Accepted joins | Active ticks | Rejections | ASR final to control by utterance (s) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [juice](demos/juice/trace.json) | 2 | 30 | 20 | 960 | 0 | 3.34 / 3.77 / 3.46 |
| [milk](demos/milk/trace.json) | 3 | 30 | 19 | 1015 | 0 | 3.71 / 3.68 / 4.43 |
| [redirect](demos/redirect/trace.json) | 2 | 24 | 14 | 448 | 0 | 4.73 / 3.25 |
| [team](demos/team/trace.json) | 8 | 67 | 31 | 1235 | 1 | 3.16 / 3.74 / 4.23 |
| [car](demos/car/trace.json) | 3 | 35 | 17 | 716 | 0 | 4.08 / 4.16 / 8.12 |
| [shampoo](demos/shampoo/trace.json) | 2 | 43 | 23 | 736 | 0 | 7.78 / 8.45 / 6.56 |

- **Overlap** divides the duration of simultaneous motion and requests by the union of request intervals. Each spans worker start through completion or cancellation, including network waits. Pre-playback warmup is excluded.
- **Accepted joins** counts transitions approved by the scheduler. Later corrections can supersede them. The RoboDojo `controls` field reports how many were executed.
- **Motion** requires at least 3 mm/s in the larger of tool displacement and finger travel over adjacent host samples. For two arms take the maximum. Pure wrist rotation can be missed.
- **Longest pause** includes gaps of at least 0.5 s between motion spans after the first active control, including sensing, planning or contact. Zero means none reached the threshold.
- **Utterance delays** run from final recognition to the first active control tick for that utterance. The first is initial startup. A dash means no new command took over. First line, solver and turn times are separate.
- **Video** uses MuJoCo state playback, SAPIEN rigid transform playback or native Isaac Sim frames, sampled at 30 fps on the host clock. Presentation and model cameras are independent.

Inspect the separate [eight-turn breakfast feature](breakfast/guide.md) for key moments, raw output and 500 Hz physics checks.

## RoboDojo physics checks

Each direction ran once without a reset. At the start of the undo recording we measure lift and travel toward the user relative to the initial pose. After release we track the maximum return error. The second lift is the minimum over the last five control ticks. Distances are in millimeters.

| Run | Lift at undo ≥ 80 | Travel ≥ 40 | Max return error ≤ 25 | Second lift ≥ 80 |
| --- | ---: | ---: | ---: | ---: |
| [Car → shampoo](demos/car/audit.json) | 153.73 | 43.65 | 1.22 | **77.50** |
| [Shampoo → car](demos/shampoo/audit.json) | **45.41** | **17.98** | 2.03 | 221.72 |

**Bold values miss a threshold.** In both recordings the arm was moving with the first object at the undo request. It released the object after returning it and observed the table again. Bilateral contact was 100% across the required windows and other objects moved less than 0.001 mm.

The [scoring reference](../../streamrua/v04/dojo/score.py) is the bottle base. As the bottle rotates its center travels a different distance. The center rose 124.03 mm at the end of the Mandarin run and 108.31 mm at the English undo request. These [center measurements](../../streamrua/v05/dojo/showcase_audit.py) explain what the camera shows. All thresholds use the base. Click “Inspect the final grasp” or “Inspect the undo request” in the player to examine the commands and joint readings.

## Recompute offline

```bash
./run.sh verify
python3 -B -m tools.v05.paired --check
python3 -B -m tools.v05.paired
```

The [script](../../tools/v05/paired.py) reads [paired timings](../data/comparison.json) separately from the recorded motion traces to produce the [statistics](demos/comparison.json).
