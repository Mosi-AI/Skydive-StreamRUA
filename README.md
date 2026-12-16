# Skydive StreamRUA

**Built on [Fast-RUA](https://github.com/roboterax/Fast-RUA).** Four local **Fast-RUA-9B-SFT** replicas control one simulated Panda arm in LIBERO / MuJoCo. Change your mind while it moves. The arm follows its current reversible path until the latest valid action is ready.

[![Four Fast-RUA replicas process two overlapping corrections while the simulated arm holds milk. The bottom tracks show when control changes.](docs/media/camera-decisions-en.webp)](docs/media/camera-decisions-en.mp4)

[Four GPUs in parallel · 52 s with decision holds](docs/media/camera-decisions-en.mp4) · [Full episode · 39 s at real speed](docs/media/camera-fleet-en.mp4) · [简体中文](README.zh-CN.md)

“Put it back.” Three steps later, “Actually, put the one I asked for first in the basket.” Two replicas check the milk request while a third plans the return. The fourth reads the conversation, resolves “the first” to orange juice, then picks out the juice and basket in the image.

**[902 ms after the last message](docs/data/camera/relay/trace.json), the new action takes control.** The arm continued on its previous path for 18 steps, then returned the milk and delivered the juice. The decision cut pauses for reading and shows the final transport at 4×.

## Inspect a decision

Run `./run.sh preview` with Python 3.10+ and open [the synchronized replay](http://127.0.0.1:8080/handover.html?lang=en&pause=1#410). Drag the bottom timeline or select **Next**. Click a GPU block to see the exact prompt, image and output available at that instant. Playback needs no weights or GPU.

## Run locally

Use Ubuntu 22.04 x86-64, Python 3, uv, wget, build-essential, linux-libc-dev, libllvm15, libgl1, libglib2.0-0 and fonts-dejavu-core. Choose four idle RTX 4090s you can use. Setup downloads dependencies and [the checkpoint](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT). Inference runs locally without an API key.

```bash
./run.sh setup sim
./run.sh setup model
python3 experiments/models/download.py 9b --download
export STREAMRUA_GPUS=0,1,2,3
./run.sh stream demo
```

The demo scripts four messages. To type in Mandarin, run `./run.sh stream live --fast` and open the printed URL. Try `把橙汁放进篮子里。` then `换成牛奶。` while the arm moves. The default route writes an explicit plan. `--fast` streams moves directly after visual selection. For local speech recognition, run `./run.sh setup voice` once, then `./run.sh stream live --fast --voice`.

## What the model sees

The system uses calibrated depth to locate regions in the first frame and assigns shuffled letters. Fast-RUA receives RGB views, lettered crops, dialogue, a grip estimate and tool examples. It selects the item and destination, writes motion and gripper commands, and rechecks the goal on fresh images. The [20 Hz controller](streamrua/camera/control.py) maps letters to XY, validates each handover and tracks the motion. Named object poses are read only during [independent scoring](streamrua/camera/score.py).

[Model and camera](docs/CAMERA.md) · Interaction inspired by [OpenSky](https://github.com/saadkamal/opensky) and [Robodive](https://github.com/OpenDCAI/Robodive) · [Third-party notices](THIRD_PARTY.md)
