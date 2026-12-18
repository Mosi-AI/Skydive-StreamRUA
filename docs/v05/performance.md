# Motion continuity and response to speech in v0.5

[简体中文](performance.zh-CN.md) · [Home](../../README.en.md) · [Setup](setup.md)

## One archived and one new run per row

The arrow runs from main at `7d99668` to v0.5. The PCM digest of every utterance matches across each pair. Times are in seconds. The table includes custom tasks with complete timing data.

| Task | Moving during requests | Longest pause | Takeover | Elapsed | Passed |
| --- | ---: | ---: | ---: | ---: | --- |
| [Orange juice came first](demos/juice/audit.json) | 16.1% → 68.3% | 9.49 → 4.12 | 7.16 → 3.62 | 59.97 → 63.23 | Yes → Yes |
| [Milk came first](demos/milk/audit.json) | 12.0% → 82.9% | 12.96 → 0.00 | 9.34 → 4.05 | 73.66 → 61.49 | Yes → Yes |
| [Change the destination](demos/redirect/audit.json) | 38.9% → 66.8% | 3.09 → 0.63 | 2.34 → 3.25 | 46.16 → 71.67 | Yes → Yes |
| [Two arms, two deliveries](demos/team/audit.json) | 24.6% → 68.1% | 18.61 → 11.78 | 3.25 → 3.74 | 171.71 → 192.32 | Yes → Yes |

Both RoboTwin runs retained GPT-6.3 Astra. Motion overlapping requests rose from 6.84 s to 16.59 s on redirect, which took another 25.52 s overall. The two-arm task includes a rejected path and a model-planned recovery. Both had shorter maximum pauses and slower takeover.

LIBERO switched from Fast-RUA 9B to GPT-6.3 Astra. The model, chosen speeds, block lengths, observation cadence and speech timing can all differ. Longer moves alone can raise overlap. A single example cannot isolate causal effects, estimate reliability or establish an official benchmark score.

## Commands and requests

Follow a task link for prompts, streamed deltas, image references and encoders. This table covers v0.5. Request time includes network latency.

| Task | Request s | Overlap s | Lookaheads | Actions started | Joins | Active ticks | Rejections | Run commit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [juice](demos/juice/trace.json) | 34.04 | 23.24 | 2 | 30 | 20 | 960 | 0 | `b53d429` |
| [milk](demos/milk/trace.json) | 36.70 | 30.41 | 3 | 30 | 19 | 1015 | 0 | `b53d429` |
| [redirect](demos/redirect/trace.json) | 24.85 | 16.59 | 2 | 24 | 14 | 448 | 0 | `28f03aa` |
| [team](demos/team/trace.json) | 73.49 | 50.07 | 8 | 67 | 31 | 1235 | 1 | `28f03aa` |

## Timing and event definitions

- **Motion during requests** divides the duration of the intersection of motion and request intervals by the duration of the union of requests. Requests span worker start through completion or cancellation, excluding prefill. Overlaps count once. These intervals do not measure internal computation or GPU load.
- **Motion** requires at least 3 mm/s in the larger of measured 3D tool travel and finger separation change across adjacent samples on the host clock. For two arms take the maximum. Pure wrist rotation can be missed. Unsampled gaps over 0.5 s before the next control starts receive no motion credit.
- **Longest pause** considers gaps of at least 0.5 s between motion spans after the first active control. Zero means none reached the threshold. Gaps can include observation, planning, contact or a requested pause. **Elapsed** runs from first audible packet to last control sample and can differ slightly from video duration.
- **Takeover** runs from final recognition to the start of the first active control tick owned by the new utterance. Use the median of edits 2 and 3 for LIBERO and edit 2 elsewhere. Missing controls stay missing. First action, first solver step and object reversal are separate events.
- **Video** uses MuJoCo state playback, SAPIEN rigid transform playback or native Isaac Sim frames, sampled at 30 fps on the host clock with the run’s original speech. The presentation camera is separate from the policy view.

## Read-only reproduction

```bash
./run.sh v05 verify
python3 -B -m tools.v05.paired --check
python3 -B -m tools.v05.paired
```

The [script](../../tools/v05/paired.py) reads the [archived traces](../data/episodes.json) and v0.5 ticks to produce the [full comparison](demos/comparison.json). The original two-arm public trace only contained the left hand. The [right-hand supplement](demos/previous-arm.json) comes from the same original recording, checked against time, left pose and command owner at every step.

The [eight-turn breakfast session](breakfast/notes.md) is separate. The [earlier 12-pair study](../../COMPARISON.md) starts at speech onset, so its numbers are not directly comparable to delays from ASR finalization.
