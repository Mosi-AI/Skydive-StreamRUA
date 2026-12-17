"""Export real observation tensors and the exact compressed images sent to the model."""

from __future__ import annotations

from pathlib import Path

from ...bench.recorder import hashes, hashfile
from .audit import read, rows
from .evidence import prepare_output, replay, require, verify
from .observations import images
from .services import save


def export_images(root, target):
    entries = []
    for event in rows(root, "events.jsonl"):
        if event["kind"] != "dispatch":
            continue
        query = read(root / f"q{event['seq']:03}" / "input.json")
        pictures = []
        for item, raw, extension in images(query):
            path = target / f"{item['sha256']}.{extension}"
            if not path.exists():
                with path.open("xb") as handle:
                    handle.write(raw)
            pictures.append({"file": path.name, **item})
        entries.append(
            {
                **{
                    k: query.get(k)
                    for k in ("seq", "version", "step", "dispatch", "phase")
                },
                "images": pictures,
            }
        )
    save(target / "inputs.json", entries)
    return sum(len(q["images"]) for q in entries)


def export(root, target):
    import numpy as np
    from PIL import Image

    root = Path(root).resolve()
    lineage = verify(root)
    target = prepare_output(target)
    views = []

    def capture(index, expected, sensors):
        files = {}
        for name, image in sensors["images"].items():
            require(name in {"agentview", "wrist"}, "Unexpected camera name")
            base = f"{index:03d}-{expected['step']:05d}-{name}"
            rgb, depth = base + ".png", base + ".npy"
            with (target / rgb).open("xb") as handle:
                Image.fromarray(image).save(handle, format="PNG")
            with (target / depth).open("xb") as handle:
                np.save(handle, sensors["depth"][name], allow_pickle=False)
            files[name] = {"rgb": rgb, "depth": depth}
        views.append({**expected, "files": files})

    result = replay(root, observe=capture)
    save(target / "sensors.json", views)
    count = export_images(root, target)
    info = {
        "source": root.name,
        "source_sha256": hashfile(root / "hashes.json"),
        "query_images": count,
        **lineage,
        **result,
    }
    save(target / "camera.json", info)
    hashes(target)
    return info
