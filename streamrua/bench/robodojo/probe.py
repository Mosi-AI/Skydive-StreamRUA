"""Independent visual attribution probe. Never advances or scores a simulation."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import Future
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from ..audit import read, require, rows, verify
from ..client import Client
from ..protocol import Program, prompt
from ..recorder import hashes, hashfile, new_dir, save, snapshot
from .isaac import REQUEST, NativePickup, annotate


def ask(client, seq, text, image, info, timeout):
    future = Future()
    future.set_result(str(image))
    program = Program(info)
    raw = []
    client.submit(seq, text, future)
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            for event in client.poll():
                require(event["id"] == seq, "Unexpected probe ID")
                raw.append(event)
                require(
                    event["event"] != "fault" and not event.get("cancelled"),
                    "Model failed in probe",
                )
                final = event["event"] == "finish"
                list(program.feed(event.get("text", ""), final=final))
                if final:
                    return program.label
            time.sleep(0.002)
        raise TimeoutError("Visual probe deadline exceeded")
    finally:
        save(image.parent / "events.json", raw)


def run_probe(episode: Path, out: Path, provider: str, model: str, timeout: float):
    config = read(episode / "config.json")
    require(
        config["scene"] == "robodojo" and config.get("backend") == "isaac",
        "Supply a native RoboDojo recording",
    )
    verify(episode)
    env = SimpleNamespace(**read(episode / "environment.json"))
    initial = rows(episode / "steps.jsonl")[0]
    with Image.open(episode / "initial.png") as im:
        raw = im.convert("RGB")
    digest = hashlib.sha256(raw.tobytes()).hexdigest()
    require(digest == initial["rgb"] and raw.size == (640, 480), "Initial RGB mismatch")
    require(
        env.prompt in (NativePickup.prompt, NativePickup.original_prompt),
        "Unexpected camera prompt",
    )
    labels = {k: initial["state"]["objects"][k]["name"].split("_", 1)[0] for k in "AB"}
    require(set(labels.values()) == set(REQUEST), "Expected shampoo and car")
    with Image.open(episode / "q01" / "input.png") as first:
        require(
            annotate(raw, labels).tobytes() == first.convert("RGB").tobytes(),
            "Cannot reproduce label overlay",
        )
    folder = new_dir(out, "probe-robodojo")
    print("Probe", folder, flush=True)
    answers = []
    save(
        folder / "config.json",
        {
            "kind": "frozen_image_probe",
            "source": episode.name,
            "raw_rgb": digest,
            "provider": provider,
            "model": model,
            "physics_episode": False,
            "benchmark_score": False,
        },
    )
    raw.save(folder / "initial.png")
    snapshot(folder, "robodojo")
    error = None
    try:
        with closing(Client(provider, model, "cpu", folder, timeout)) as client:
            save(folder / "model.json", client.meta)
            # A fresh request for each cell. Neither the expected label nor prior answers
            # are passed to the model.
            for seq, (exchange, kind) in enumerate(
                ((False, "shampoo"), (True, "shampoo"), (True, "car"), (False, "car")),
                1,
            ):
                letters = (
                    dict(zip("AB", reversed(list(labels.values()))))
                    if exchange
                    else labels
                )
                d = folder / f"q{seq:02d}"
                d.mkdir()
                image = d / "input.png"
                annotate(raw, letters).save(image)
                question = prompt(env, [{"text": REQUEST[kind], "started": []}])
                save(
                    d / "input.json",
                    {"prompt": question, "image_sha256": hashfile(image)},
                )
                choice = ask(client, seq, question, image, env.info, timeout)
                expected = next(k for k, v in letters.items() if v == kind)
                answers.append(
                    {
                        "seq": seq,
                        "object": kind,
                        "swap_labels": exchange,
                        "expected": expected,
                        "selected": choice,
                        "matched": choice == expected,
                    }
                )
                print(
                    kind,
                    "labels exchanged" if exchange else "original labels",
                    choice,
                    flush=True,
                )
    except Exception as exc:  # noqa: BLE001 - preserve partial probe responses
        error = f"{type(exc).__name__}: {exc}"
    result = {
        "passed": error is None
        and len(answers) == 4
        and all(a["matched"] for a in answers),
        "error": error,
        "model": model,
        "provider": provider,
        "physics_episode": False,
        "benchmark_score": False,
        "fixed_rgb": digest,
        "source": episode.name,
        "results": answers,
    }
    save(folder / "summary.json", result)
    hashes(folder)
    return result
