"""Read-only verification of a four-question frozen RoboDojo image probe."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from ..audit import integrity, read, require, rows, verify
from ..recorder import hashfile
from . import probe
from .control import RECIPE
from .isaac import REQUEST, NativePickup, annotate
from .kinematics import OBJECTS

# Reconstruct the design independently of the reported answers and their order.
_QUESTIONS = (("shampoo", False), ("shampoo", True), ("car", True), ("car", False))
_INFO = {"labels": ["A", "B"], "commands": RECIPE}


def _rgb(path):
    with Image.open(path) as image:
        require(
            image.format == "PNG"
            and image.size == (640, 480)
            and image.mode == "RGB"
            and image.n_frames == 1,
            f"Expected one 640x480 RGB PNG for {path.name}",
        )
        return image.copy()


def _question(camera_prompt, kind):
    env = SimpleNamespace(prompt=camera_prompt, info=_INFO)
    return probe.prompt(env, [{"text": REQUEST[kind], "started": []}])


def _check_source(episode, digest, camera_prompt, labels, overlay):
    # A probe can be exported separately. When the original recording accompanies
    # it, also bind the reconstructed intervention to the native reset evidence.
    require(not episode.is_symlink(), "Unexpected probe source symlink")
    if not episode.exists():
        return
    verify(episode)
    cfg = read(episode / "config.json")
    require(
        cfg["scene"] == "robodojo" and cfg["backend"] == "isaac",
        "Expected a native RoboDojo probe source",
    )
    env = read(episode / "environment.json")
    initial = rows(episode / "steps.jsonl")[0]
    objects = initial["state"]["objects"]
    require(
        initial["rgb"]
        == digest
        == hashlib.sha256(_rgb(episode / "initial.png").tobytes()).hexdigest(),
        "Probe differs from source RGB",
    )
    require(
        env["prompt"] == camera_prompt
        and all(env["info"][key] == value for key, value in _INFO.items())
        and all(objects[k]["name"].split("_", 1)[0] == v for k, v in labels.items())
        and _rgb(episode / "q01/input.png").tobytes() == overlay,
        "Probe differs from source prompt or labels",
    )


def _choice(events, seq, provider, previous, threads, turns):
    """Replay the probe parser without calling ask(), which submits and saves a request."""
    require(isinstance(events, list) and len(events) >= 3, "Incomplete probe stream")
    program = probe.Program(_INFO)
    sent = received = previous
    for i, event in enumerate(events):
        final = i == len(events) - 1
        kind = "begin" if i == 0 else "finish" if final else "delta"
        fields = {"event", "id", "at", "received"}
        if final:
            fields.update(("cancelled", "turn"))
        elif i:
            fields.add("text")
        require(
            event.keys() == fields
            and event["event"] == kind
            and type(event["id"]) is int
            and event["id"] == seq,
            f"Invalid probe event or request ID at q{seq:02d} event {i}",
        )
        at, arrival = event["at"], event["received"]
        require(
            type(at) is int
            and type(arrival) is int
            and sent <= at <= arrival
            and received <= arrival,
            f"Invalid probe clocks at q{seq:02d} event {i}",
        )
        sent, received = at, arrival
        text = event.get("text", "")
        if kind == "delta":
            require(isinstance(text, str) and text, "Empty or invalid probe delta")
        list(program.feed(text, final=final))

    finish = events[-1]
    turn = finish["turn"]
    require(
        finish["cancelled"] is False and turn["status"] == "completed",
        "Unfinished probe turn",
    )
    if provider != "hf":
        require(
            type(turn["deltas"]) is int and turn["deltas"] == len(events) - 2,
            "Probe delta count mismatch",
        )
    if provider == "codex":
        for field, seen in (("thread", threads), ("id", turns)):
            value = turn[field]
            require(
                isinstance(value, str) and value.strip() and value not in seen,
                "Repeated or missing probe turn",
            )
            seen.add(value)
    elif provider in ("chat", "responses"):
        require(
            turn["http_status"] == 200 and turn["chars"] == len(program.text),
            "Probe response metadata",
        )
    return program.label, received


def _assess(folder):
    cfg = read(folder / "config.json")
    meta = read(folder / "model.json")
    require(
        cfg["kind"] == "frozen_image_probe"
        and cfg["physics_episode"] is False
        and cfg["benchmark_score"] is False,
        "Expected a frozen image probe",
    )
    source = cfg["source"]
    require(
        isinstance(source, str)
        and source not in ("", ".", "..")
        and Path(source).name == source,
        "Invalid probe source name",
    )
    provider, model = cfg["provider"], cfg["model"]
    require(
        provider in ("codex", "hf", "chat", "responses")
        and meta["provider"] == provider
        and isinstance(model, str)
        and model.strip()
        and meta["requested_model" if provider == "hf" else "model"] == model
        and (provider != "codex" or meta["server_model"] == model),
        "Probe model or provider mismatch",
    )
    require(
        {p.name for p in folder.glob("q*")} == {f"q{i:02d}" for i in range(1, 5)},
        "Expected exactly four probe questions",
    )
    raw = _rgb(folder / "initial.png")
    digest = hashlib.sha256(raw.tobytes()).hexdigest()
    require(cfg["raw_rgb"] == digest, "Fixed probe RGB mismatch")

    # The initial order can be reversed by the source seed or by swap_labels.
    # Identify it from actual pixels before reading any reported selections.
    layouts = [
        dict(zip("AB", order, strict=True)) for order in (OBJECTS, OBJECTS[::-1])
    ]
    overlays = [annotate(raw, labels).tobytes() for labels in layouts]
    first = _rgb(folder / "q01/input.png").tobytes()
    require(overlays.count(first) == 1, "Cannot reconstruct original probe markers")
    original = overlays.index(first)
    question = read(folder / "q01/input.json")["prompt"]
    prompts = (NativePickup.prompt, NativePickup.original_prompt)
    camera = next(
        (p for p in prompts if _question(p, _QUESTIONS[0][0]) == question), None
    )
    require(camera is not None, "Probe prompt mismatch at q01")
    _check_source(
        folder.absolute().parent / source, digest, camera, layouts[original], first
    )

    answers = []
    images = {}
    threads, turns = set(), set()
    previous = 0
    for seq, (kind, swap) in enumerate(_QUESTIONS, 1):
        cell = folder / f"q{seq:02d}"
        doc = read(cell / "input.json")
        require(
            doc.keys() == {"prompt", "image_sha256"}
            and doc["prompt"] == _question(camera, kind),
            f"Probe prompt mismatch at {cell.name}",
        )
        image = cell / "input.png"
        sha = hashfile(image)
        require(
            doc["image_sha256"] == sha == images.setdefault(swap, sha),
            f"Probe image hash at {cell.name}",
        )
        index = 1 - original if swap else original
        require(
            _rgb(image).tobytes() == overlays[index],
            f"Probe markers differ at {cell.name}",
        )
        expected = next(k for k, v in layouts[index].items() if v == kind)
        selected, previous = _choice(
            read(cell / "events.json"), seq, provider, previous, threads, turns
        )
        answers.append(
            {
                "seq": seq,
                "object": kind,
                "swap_labels": swap,
                "expected": expected,
                "selected": selected,
                "matched": selected == expected,
            }
        )
    return {
        "passed": all(a["matched"] for a in answers),
        "error": None,
        "model": model,
        "provider": provider,
        "physics_episode": False,
        "benchmark_score": False,
        "fixed_rgb": digest,
        "source": source,
        "results": answers,
    }


def verify_probe(folder: Path) -> dict:
    """Reconstruct all four answers or raise ValueError for inconsistent evidence.

    A valid wrong choice yields passed=False. An exported probe stands alone.
    If present, its sibling source recording must also verify and agree on the reset.
    """
    try:
        integrity(folder)
        result = _assess(folder)
        # JSON comparison distinguishes flags from 0/1 and integer IDs from floats.
        require(
            json.dumps(result, sort_keys=True)
            == json.dumps(read(folder / "summary.json"), sort_keys=True),
            "Derived probe result changed",
        )
        return result
    except (
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OSError,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError(f"Invalid probe evidence: {exc}") from exc
