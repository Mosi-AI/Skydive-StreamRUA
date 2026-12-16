"""Reconcile captured speech, incremental ASR, request ownership and the audio clock."""

from __future__ import annotations

import hashlib
import re

from ..bench.audit import read, require
from ..bench.recorder import hashfile
from .speech import CLIPS, RATE, SOURCES, fixture, read_pcm


def validate_speech(root, cfg, requests):
    log = read(root / "speech.json")
    meta = log["recognizer"]
    require(
        type(log["schema"]) is int
        and log["schema"] == 1
        and meta["ready"] is True
        and meta["rate"] == RATE
        and meta["provider"] == "cpu"
        and meta["decoding"] == "greedy_search"
        and all(isinstance(meta[k], str) and meta[k] for k in ("model", "sherpa")),
        "Invalid ASR metadata",
    )
    require(
        set(meta["files"])
        == {"encoder.int8.onnx", "joiner.int8.onnx", "decoder.onnx", "tokens.txt"}
        and all(re.fullmatch("[0-9a-f]{64}", v) for v in meta["files"].values()),
        "Invalid ASR model inventory",
    )
    live = cfg["case"] == "live"
    spoken = [(v, r) for v, r in requests.items() if r["source"] in SOURCES]
    records = log["utterances"]
    require(
        len(records) == len(spoken) and (live or len(requests) == len(spoken)),
        "Missing or unexpected speech input",
    )
    manifest = {} if live else read(CLIPS / "fixtures.json")
    last = 0
    for (v, r), rec in zip(spoken, records, strict=True):
        require(
            r["source"] == ("microphone" if live else "voice_fixture")
            and type(v) is int
            and v > 0
            and type(r.get("version", v)) is int
            and r.get("version", v) == v
            and type(rec["version"]) is int
            and rec["version"] == v
            and rec.get("cancelled", False) is False
            and r.get("cancelled", False) is False
            and isinstance(rec["text"], str)
            and rec["text"]
            and rec["text"] == r["text"]
            and rec["file"] == f"speech/{v:02d}.wav",
            "Invalid speech attribution",
        )
        path = root / rec["file"]
        require(
            not path.is_symlink()
            and not path.parent.is_symlink()
            and rec["sha256"] == hashfile(path),
            "Modified speech WAV",
        )
        pcm = read_pcm(path)
        require(
            hashlib.sha256(pcm).hexdigest() == rec["pcm_sha256"], "Incorrect speech PCM"
        )
        start, end, final = rec["start"], rec["end"], rec["final"]
        require(
            all(type(t) is int for t in (start, end, final, r["queued"], r["received"]))
            and last <= start <= end <= final == r["queued"] <= r["received"],
            "Invalid speech timestamps",
        )
        last = final
        t = start
        samples = 0
        for c in rec["chunks"]:
            require(
                type(c["samples"]) is int
                and 0 < c["samples"] <= RATE
                and type(c["at"]) is int
                and t <= c["at"] <= end,
                "Invalid speech chunk",
            )
            t = c["at"]
            samples += c["samples"]
            if not live:
                require(
                    t >= start + samples * 1_000_000_000 // RATE,
                    "Fixture audio sent faster than real time",
                )
        require(samples * 2 == len(pcm), "Incomplete speech packets")
        t = start
        for i, p in enumerate(rec["parts"]):
            require(
                type(p["at"]) is int
                and i < len(rec["chunks"])
                and rec["chunks"][i]["at"] <= p["at"]
                and t <= p["at"] <= final
                and isinstance(p["text"], str)
                and p["text"],
                "Invalid ASR partial",
            )
            t = p["at"]
        if live:
            require(rec["clip"] is None, "Microphone uses a fixture")
        else:
            clip = fixture(cfg, r["expected"], v)
            original = CLIPS / (clip + ".wav")
            require(
                rec["clip"] == clip
                and manifest[clip]["sha256"] == hashfile(original)
                and read_pcm(original) == pcm
                and manifest[clip]["text"] == rec["text"],
                "Speech fixture or ASR result changed",
            )
