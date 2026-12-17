# From speech to physical motion

[中文](timing.zh-CN.md) · [Design and references](research.md) · [Inspect the recordings](../v05.html)

**The old programs stopped advancing within tens of milliseconds. New drives took several seconds.** These two custom recordings use one episode each, captured at `233e0fb`. They do not establish population success rates. Neither achieved subsecond physical takeover after final ASR. Later optimizations are reported separately.

## A correction on the original clock

GPT-6.3 Astra used low reasoning effort. Recorded synthetic Mandarin passed through CPU Zipformer at real time. The policy received the new request only after final recognition. All intervals below are in host monotonic milliseconds.

| Interval | [LIBERO](film/libero.mp4) | [RoboTwin](film/twin.mp4) |
| --- | ---: | ---: |
| First voiced packet → interruption of old drive | 7.317 | 58.188 |
| First voiced packet → ASR final, including speech | 2,927.001 | 2,338.360 |
| ASR final → request created | 219.383 | 546.986 |
| Request → first nonempty delta | 2,803.888 | 2,864.135 |
| ASR final → first complete line actually used | 3,168.177 | 3,867.240 |
| ASR final → first solver sample under a new drive | **3,217.665** | **3,918.009** |
| First voiced packet → first solver sample under a new drive | 6,144.667 | 6,256.369 |
| ASR final → first new carrying-hand drive | n/a | **9,744.585** |
| ASR final → sustained hand and object reversal | n/a | **9,913.457** |
| Obsolete control ticks begun after the interruption boundary | 0 | 0 |

- **[Moving grasp](evidence/libero-1-audit.json)**. Repeated observations informed new approach points. The tray carried the carton 214.39 mm after the edit. Its speed at first two-pad contact was 12.89 mm/s. Minimum final lift was 120.30 mm. The [event record](trace/libero.json) contains all seven commands.
- **[Midair exchange](evidence/twin-1-audit.json)**. All four pads were in contact for 977 physics steps, or 3.908 simulated seconds. Support remained continuous through 11,144 airborne samples. The empty hand moved first. The other hand began its transfer on the next reply. The minimum settled corner margin was 49.88 mm. At 35.2 s the model issued `OBSERVE Guess?`. The parser refused the line and the model recovered on a fresh view. See [Q06](trace/twin.json).

**RoboTwin has two verdicts on the same recording.** The [original check failed](evidence/twin-1-first-check.json). It interpreted vertical projections of normal impulses as all support, missing tangential friction in a lateral pinch. Reassessment kept the contact conditions and 20% gate. It cross-checked centre-of-mass momentum and a friction bound during exclusive support. It passed. The [method and limitations](twin.en.md#why-two-verdicts-exist) explain why individual tangential impulses remain unknown.

## Streaming within these takes

| Measurement | LIBERO | RoboTwin |
| --- | ---: | ---: |
| Median lead of first executed line over end of reply | 133.49 ms | 87.15 ms |
| Replies with a drive reaching physics before generation ended, among replies that drove a motion | 5 / 5 | 8 / 12 |
| Active control calls overlapping decision generation | 391.45 ms | 544.94 ms |
| Fraction of active control time | 14.33% | 2.43% |
| Fraction of generation time | 1.54% | 1.11% |
| Provider-reported cached / total input tokens on decision requests | 48,481 / 57,785 | 106,916 / 130,243 |

The overlap calculation intersects non-hold control call intervals with foreground inference intervals. It excludes warmup, idle waits and holds. Token receipts indicate cache use and cannot measure saved time on their own. Each take cancelled one incomplete observation prefill while retaining a valid completed context. The later runtime skips redundant prefill in this case and limits session reuse using both a 16-turn cap and a 24,576-token usage threshold. The recorded results predate that change.

The main cost comes before the first text arrives. In the handoff the policy also chose to move the arms on separate replies. The within-response leads above do not predict performance in a different serial run. [Earlier paired trials](../v04/validation.md) used other tasks.

## Paired diagnostics on the same inputs

**Lossless image encoding.** After both recordings were sealed, each original model query supplied one pair of encodes. Both the RGB8 digest buffer and the corresponding Pillow image were already available. The two paths warmed up once each and then alternated order. Decoding had to recover the exact dimensions, channels and every byte of RGB. Pillow 12.3.0 selects row filters. The new path vectorizes the horizontal difference for PNG Sub and compresses with the isal 1.8.0 Python binding. Both use compression level 1.

| Policy camera | Original median | New median | Total byte change | RGB identical |
| --- | ---: | ---: | ---: | ---: |
| [LIBERO](evidence/libero-1-png.json) | 51.844 ms | 5.191 ms | +6.93% | 8 / 8 |
| [RoboTwin](evidence/twin-1-png.json) | 24.871 ms | 2.404 ms | −7.05% | 15 / 15 |

This isolates encoding. It excludes capture, transmission and inference. Encoding already overlaps depth processing, so these time differences cannot be subtracted from the observed takeover. The player uses the original clocks. Clients without the optional accelerator use standard zlib.

**Surface extraction.** Every one of the 15 recorded RoboTwin observations went through each CPU path once, alternating which went first. OpenCV used one thread. The new path skips borders with no valid pixels, indexes the foreground, takes exact 8-bit histogram medians and caches the inverse calibration. Both paths had to reproduce the original sensor text byte for byte.

| RGB-D arrays to measured surface descriptions | Full plane | Cropped |
| --- | ---: | ---: |
| Median | 39.766 ms | 14.371 ms |
| P95 | 67.532 ms | 18.180 ms |
| Exact matches to the original input | 15 / 15 | 15 / 15 |

[Frame-by-frame results](evidence/twin-1-vision.json) give a **63.86%** lower median for this stage. Rendering, network, inference and physical control were excluded. No additional simulation was run.

**Local model.** One captured post-brake view (Q10) fed CPU-only prefix diagnostics with no execution channel. Each representation uses its own matched cold and hot request. Qwen3.5-0.8B used Q5_K_M with `llama.cpp` build `34100709e7d87e4131c0ba1a641a486540993a85`, six threads for the first two representations and eight for the last. Line times below start when a decision request is submitted.

| Input | Cold to numeric line | Warm to numeric line | Prefill cost / time available | Outcome |
| --- | ---: | ---: | ---: | --- |
| [Image and measurements](evidence/twin-1-vlm.json) | 5,850 ms | 817 ms | 5,624 / 1,881 ms | Late prefill, repeated an earlier action |
| [Measurements and history](evidence/twin-1-depth.json) | 3,692 ms | 830 ms | 2,051 / 1,947 ms | 1,049 ms after ASR, repeated the interrupted motion |
| [Previous command removed](evidence/twin-1-compact.json) | Invalid | Invalid | 1,502 / 1,876 ms | Text 289 ms after ASR, malformed arguments |

The first compact prefill produced unexpected content despite a zero generation budget. The diagnostic stopped. Local logs retain the error and server timings, but that first fragment was not saved. Subsequent warmup requests permit only termination. Decision generation remains unconstrained. A fast reply with the wrong intent cannot count as a successful takeover.

## Reproduce the checks

```bash
./run.sh v05 verify
./run.sh v05 audit libero "$V/runs/libero/attempt-1"
./run.sh v05 audit twin "$V/runs/twin/attempt-1"
source tools/v05/twin/env.sh
"$V05_SIM_PY" -B -m tools.v05.surface_profile "$V/runs/twin/attempt-1" "$VL/surfaces-new.json"
```

The first command needs only Python 3.10+ and the branch. The others need the raw recordings and corresponding isolated environments. Use a fresh output path. Frame spacing at 30 fps limits how precisely a viewer can see an event. Millisecond figures are computed directly from the recorded clocks.
