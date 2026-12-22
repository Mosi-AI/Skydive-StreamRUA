"""Check all v0.5 input recordings without a simulator or ASR installation."""

import json

from streamrua.actions.speech import read_pcm
from streamrua.bench.recorder import hashfile
from streamrua.v05 import SCENES
from streamrua.v05.catalog import DEMOS, check_audio
from streamrua.v05.ledger import SOUNDS
from streamrua.v05.libero.breakfast import COUNT
from tools.v05.doctor import check_voice


def main():
    for scene in SCENES:
        print(scene, check_voice(scene), "samples")
    for key in DEMOS:
        check_audio(key)

    manifest = json.loads((SOUNDS / "manifest.json").read_text())["files"]
    expected = {clip for task in DEMOS.values() for clip in task.clips}
    if expected != {SOUNDS / name for name in manifest}:
        raise ValueError("Task recordings differ from the speech manifest")
    breakfast = SOUNDS / "breakfast"
    clips = json.loads((breakfast / "sources.json").read_text())["clips"]
    if len(clips) != COUNT:
        raise ValueError("Unexpected breakfast turn count")
    for i, clip in enumerate(clips, 1):
        manifest[f"breakfast/{i}.wav"] = clip
    for name, info in manifest.items():
        path = SOUNDS / name
        if hashfile(path) != info["sha256"] or len(read_pcm(path)) != 2 * info["samples"]:
            raise ValueError(f"Recording mismatch for {name}")
    print(f"{len(DEMOS)} tasks and {COUNT} breakfast turns verified")


if __name__ == "__main__":
    main()
