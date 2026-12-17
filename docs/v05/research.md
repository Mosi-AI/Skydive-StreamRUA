# Interrupting a robot in motion

[中文](research.zh-CN.md) · [LIBERO](libero.md) · [RoboTwin](twin.en.md) · [RoboDojo](dojo.md)

The speaker hears a correction, the recognizer confirms the words, and the simulator eventually receives a different drive. We measure the delay between these events separately. With two arms we also identify the arm still carrying the object.

## What informed the design

| Reference | Mechanism in the reference | Decision in this branch |
| --- | --- | --- |
| [PyRUA-Lean Duplex runtime](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/73a3a81967dc2407dc02afef97377eea4de26bf6/src/pyrualean/skydive/duplex_runtime.py) | Incremental execution, next-turn speculation and revocation | Associate each delta with a request, voice revision and observation step. Only validated whole lines can drive. A prefill has no execution channel. |
| [Duplex voice](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/73a3a81967dc2407dc02afef97377eea4de26bf6/src/pyrualean/skydive/voice.py) | Separate intent gating and full transcription | For these fixed tasks the audio thread cancels on the first voiced packet. The Zipformer final gates the decision. Background speech could trigger unwanted stops. |
| [Duplex configuration](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/73a3a81967dc2407dc02afef97377eea4de26bf6/src/pyrualean/skydive/config.py) | Window compaction, optional cross-turn prediction and configurable servo reflexes | Keep the original view and all heard speech. Limit conversation reuse using provider receipts. The model alone revises targets, chooses arms and retries. |
| [SkyRUA driver](https://github.com/HexaFuture/SkyRUA/blob/443300d35b1c6e346fa950000ffe33b187d93d93/skyrua/motion/driver.py) | Track both gripper setpoints independently from actual jaw gaps | Preserve applied setpoints on an unselected Panda. No inferred release, retry or continuation to an interrupted endpoint. |
| [SkyRUA board](https://github.com/HexaFuture/SkyRUA/tree/443300d35b1c6e346fa950000ffe33b187d93d93/skyrua/board) and [RGB-D geometry](https://github.com/HexaFuture/SkyRUA/blob/443300d35b1c6e346fa950000ffe33b187d93d93/skyrua/vision/rgbd.py) | Separate episode and execution services. RGB-D deprojection belongs to its real-camera path | Each custom simulator supplies its own camera measurements. Spectator frames, ground-truth bodies and contact data stay on the evidence side of the interface. |

The reference projects have their own presets and supported devices. All work here was in simulation.

## One interruption, end to end

1. The [audio thread](../../streamrua/v05/hearing.py) streams PCM at the original rate and logs receipt times and partial transcripts. A voiced packet signals cancellation. The physics owner drops pending references at the next available control boundary. A solver interval already underway can finish.
2. A [single physics writer](../../streamrua/v05/session.py) continues advancing the scene. The adapter holds its measured pose or applied registers according to the low-level protocol. Residual movement is possible after the old program stops advancing.
3. The [camera cache](../../streamrua/v05/evidence.py) pins the initial observation and deduplicates reads in the same control step. New steps refresh depth and encoders. Reusing encoded PNGs requires identical RGB pixels and resolution. Queues apply backpressure when the archive cannot keep up.
4. Two [inference lanes](../../streamrua/v05/model.py) separate decisions from observation prefill. A cancelled session loses its authority. An eligible completed predecessor can be resumed. Image transmission is skipped only if the preceding view on that lane has the same RGB digest.
5. The decision request receives the new words only after final recognition. If context is lost, [explicit memory](../../streamrua/v05/protocol.py) restores the first view, speech so far, commands that actually began, errors and current measurements.
6. A complete line goes through syntax, range and environment-specific IK checks. Motion can begin at the next boundary while further output arrives. A rejection goes back to the model for a fresh decision.
7. The [offline auditor](../../streamrua/v05/audit.py) runs ASR again on the archived audio, reconstructs deltas and ties each drive to a raw line and its first native physics sample. Task-specific audits read rigid-body and contact evidence separately.

## What cancellation guarantees

After the first LIBERO and RoboTwin runs, the audio thread gained a direct notification that wakes the decoder's blocked queue. Only the original request thread writes the interrupt. Cancellation during image encoding can skip the request entirely. A request still waiting for its turn ID has to receive it before the worker can write the interrupt. A bounded writer handles both inputs and raw replies. Any failed write invalidates the run.

The new `cancel_signal` and `interrupt_written` clocks delimit a local notification and a completed local write. They cannot measure provider acknowledgement, physical braking or takeover. The review leaves missing samples empty. The former 50 ms wait was the timeout of one read, so it cannot be reported as a measured saving.

## Reading the comparisons

The [Duplex RT-Bench report](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/73a3a81967dc2407dc02afef97377eea4de26bf6/docs/PYRUA_DUPLEX.md#rt-bench) reports a mean 0.567 s from redirect to next tool call, with 2.303 s in its paired baseline. It reports 13/15 moving-target successes at displacements of 5.70–5.85 cm. The recordings here use final ASR to actual solver drive and a separate measured reversal clock. The tasks, inputs, denominators, models and timing boundaries differ. These data cannot establish superiority over Duplex.

Within a single recording we can compare when a line arrived, when a drive reached physics and when the reply finished. We can also run two sensor algorithms on the same captured inputs. Neither comparison establishes a population success rate or the speed of a separate serial system. The historical paired trials remain in the [v0.4 validation](../v04/validation.md).
