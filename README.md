<div align="center">

# 🪂 Skydive StreamRUA · v0.4

**Change your mind while the robot is moving.** It can recall the first request, redirect a grasp or undo a pickup.

[简体中文](README.zh-CN.md) · [▶ Watch the film](docs/media/trailer.mp4?raw=true) · [Six demos](#six-demos) · [Serial vs streaming](#serial-vs-streaming) · [Run locally](#run-locally)

<a href="docs/media/trailer.mp4?raw=true"><img src="docs/media/trailer.webp" width="820" alt="Three simulated robots responding to spoken corrections. Open the 44-second film with sound."></a>

**[▶ 44 seconds · Sound on](docs/media/trailer.mp4?raw=true)**　 Mandarin audio · English captions · Speed changes marked on screen

</div>

## What changes mid-motion?

- 🎙️ **Interrupt by voice.** Speech recognition runs during motion. A new request retires queued actions from the old one.
- 🧠 **Keep the conversation.** The model can refer back to earlier speech and observations, even when the new request omits the object’s name.
- ⚡ **Act on a complete command.** Start a validated model action while the rest of the response is still arriving. Keep the gripper under control during a handoff.
- 🔎 **Inspect the evidence.** Match what was said to the model’s output, the executed commands and the simulator’s measurements.

## Six demos

Open either preview for the **full 1× recording with sound**. Each pair shows a different test. These are six selected successes in physics simulation. The timing study below uses separate runs.

### 01　LIBERO · Continuous Conversation

*Fast-RUA 9B · SAM3 · MuJoCo* 　Both runs end with **the same audio** asking for “the first one.” Only the earlier conversation resolves the reference.

| Orange juice → Milk → **Orange juice** | Milk → Orange juice → **Milk** |
| :---: | :---: |
| [![Orange juice returns as the goal](docs/media/juice.webp)](docs/media/juice.mp4?raw=true) | [![Milk returns as the goal](docs/media/milk.webp)](docs/media/milk.mp4?raw=true) |
| [▶ 01:03 · 中文](docs/media/juice.mp4?raw=true) · [Trace](docs/data/juice.json) | [▶ 01:16 · 中文](docs/media/milk.mp4?raw=true) · [Trace](docs/data/milk.json) |

### 02　RoboTwin · Change the Destination

*GPT-6.3 Astra · SAPIEN / PhysX* 　The red block is already airborne. One run redirects the same grasp. In the other, a second arm then moves the green block.

| One arm · Left → **Right** | Two arms · Right → **Left**, then green |
| :---: | :---: |
| [![The red block changes direction while held](docs/media/redirect.webp)](docs/media/redirect.mp4?raw=true) | [![Two arms split the red and green transfers](docs/media/team.webp)](docs/media/team.mp4?raw=true) |
| [▶ 00:47 · 中文](docs/media/redirect.mp4?raw=true) · [Trace](docs/data/redirect.json) | [▶ 02:52 · English](docs/media/team.mp4?raw=true) · [Trace](docs/data/team.json) |

### 03　RoboDojo · Undo and Replan

*GPT-6.3 Astra · Isaac Sim 5.1* 　Return the first item, release, look again and lift the other item without resetting the scene. The numbers show maximum return error after replacement.

| Toy car → **Shampoo** · 0.385 mm | Shampoo → **Toy car** · 0.774 mm |
| :---: | :---: |
| [![Put the toy car back and lift the shampoo](docs/media/car.webp)](docs/media/car.mp4?raw=true) | [![Put the shampoo back and lift the toy car](docs/media/shampoo.webp)](docs/media/shampoo.mp4?raw=true) |
| [▶ 02:16 · 中文](docs/media/car.mp4?raw=true) · [Trace](docs/data/car.json) | [▶ 02:12 · English](docs/media/shampoo.mp4?raw=true) · [Trace](docs/data/shampoo.json) |

## Serial vs streaming

[![RoboTwin median takeover time drops from 6.604 s to 4.396 s across 12 matched layouts](docs/ui/comparison.en.svg)](COMPARISON.md)

**2.208 seconds saved** between the first audible packet of a correction and the first control step for the new request. Both systems passed **12/12** tasks. Streaming was faster in every pair. Both used the same model, initial scene and recorded speech within each pair.

The **33.43%** reduction includes changes to frame reuse and prompt formatting. A separate eight-pair study with the same session policy measured **22.68%**. No configuration reached subsecond takeover in these studies.

[Read the comparison](COMPARISON.md) · [24 timing rows](docs/data/timings.csv) · [Measured block motion](docs/data/movement.json)

## Run locally

The bilingual player needs Python 3.10+ and a browser. Align two videos at the spoken correction, follow individual model commands or scrub the serial and streaming trajectories on a shared clock.

```bash
git clone --depth 1 --single-branch --branch showcase/v04-demos https://github.com/yuhongwei22/StreamRUA.git
cd StreamRUA
./run.sh verify
./run.sh preview 8127
```

Open `http://127.0.0.1:8127/` on the same machine. GitHub may download MP4 files when you open a cover. The local player includes translated subtitle tracks.

[Model and simulation setup](RUNTIME.md) · [Film edit map](docs/data/cut.json) · [Media verification](docs/data/verification.json) · [Verification and limitations](docs/v04/validation.md) · [Third-party notices](THIRD_PARTY.md)

This compact edition of [Skydive StreamRUA](https://github.com/Mosi-AI/Skydive-StreamRUA) includes the simulation runtime and seven films. The scenarios are custom interaction tests. Speech in the films is prerecorded and passed through ASR. The full experiment archive, checkpoints and simulator assets stay outside this branch.
