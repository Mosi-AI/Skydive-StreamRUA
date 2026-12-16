"""Replay committed speech on local CPU. Run from the trusted checkout.

python -m tools.replay_speech EPISODE [EPISODE ...]
Results identify arguments by position. Audio, transcripts and paths stay private.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import stat
import wave
from contextlib import closing, contextmanager
from pathlib import Path

from streamrua.actions.speech import CLIPS, RATE, SOURCES, Recognizer


class Mismatch(ValueError):
    """Only fixed, non-sensitive diagnostics may be returned by the CLI."""


def check(ok, reason):
    if not ok:
        raise Mismatch(reason)


@contextmanager
def directory(name, parent=None):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def read(parent, name, limit):
    # Only fixed components and locally counted request numbers reach openat.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as f:
        info = os.fstat(f.fileno())
        check(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit, "file")
        data = f.read(limit + 1)
        check(len(data) == info.st_size, "file")
        return data


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate key")
    return obj


def requests(data):
    spoken = []
    version = 0
    for line in data.splitlines():
        event = json.loads(line, object_pairs_hook=unique)
        if event["kind"] != "request":
            continue
        version += 1
        check(
            type(event["version"]) is int and event["version"] == version,
            "request order",
        )
        if event["source"] in SOURCES:
            spoken.append((version, event))
    check(spoken, "no speech requests")
    if any(event["source"] == "voice_fixture" for _, event in spoken):
        check(
            len(spoken) == version
            and all(event["source"] == "voice_fixture" for _, event in spoken),
            "fixture requests",
        )
    return spoken


def recording(folder, version, rec, manifest):
    name = f"{version:02d}.wav"
    check(rec["file"] == "speech/" + name, "WAV name")
    wav = read(folder, name, 60 * RATE + 4096)
    digest = hashlib.sha256(wav).hexdigest()
    check(rec["sha256"] == digest, "WAV digest")
    if manifest is None:
        check(rec["clip"] is None, "microphone attribution")
    else:
        # The clip is a dictionary key only. Never open a path from the ledger.
        entry = manifest.get(rec["clip"])
        check(
            entry and entry["sha256"] == digest and entry["text"] == rec["text"],
            "original fixture",
        )
    with wave.open(io.BytesIO(wav), "rb") as f:
        check(
            (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, RATE)
            and 0 < f.getnframes() <= 30 * RATE,
            "WAV format",
        )
        pcm = f.readframes(f.getnframes())
        check(len(pcm) == 2 * f.getnframes(), "WAV length")
    check(hashlib.sha256(pcm).hexdigest() == rec["pcm_sha256"], "PCM digest")
    return pcm


def recognize(asr, rec, pcm):
    chunks, parts = rec["chunks"], rec["parts"]
    check(isinstance(chunks, list) and 0 < len(chunks) <= 1500, "chunk count")
    check(isinstance(parts, list) and len(parts) <= len(chunks), "partial count")
    start, end, final = rec["start"], rec["end"], rec["final"]
    sent = changed = start
    offset = index = 0
    subtitle = ""
    for chunk in chunks:
        n, at = chunk["samples"], chunk["at"]
        check(type(n) is int and 0 < n <= RATE, "chunk samples")
        check(type(at) is int and sent <= at <= end, "chunk clock")
        sent = at
        stop = offset + n * 2
        check(stop <= len(pcm), "chunk overflow")
        if rec["clip"] is not None:
            check(at >= start + (stop // 2) * 1_000_000_000 // RATE, "fixture clock")
        text = asr.accept(pcm[offset:stop])
        offset = stop
        # Speech._run logs only changed, nonempty subtitles, not every packet.
        if text and text != subtitle:
            check(index < len(parts) and parts[index]["text"] == text, "partial")
            t = parts[index]["at"]
            check(type(t) is int and max(changed, at) <= t <= final, "partial clock")
            subtitle, changed, index = text, t, index + 1
    check(offset == len(pcm), "incomplete chunks")
    check(index == len(parts), "extra partial")
    check(asr.accept(b"") == rec["text"], "final transcript")


def replay(root):
    """Check one episode with a fresh, locally configured recognizer."""
    with directory(Path(root)) as base, directory("speech", base) as folder:
        log = json.loads(read(base, "speech.json", 16 << 20), object_pairs_hook=unique)
        check(type(log["schema"]) is int and log["schema"] == 1, "speech schema")
        spoken = requests(read(base, "events.jsonl", 64 << 20))
        records = log["utterances"]
        check(
            isinstance(records, list) and len(records) == len(spoken), "request count"
        )
        manifest = None
        if spoken[0][1]["source"] == "voice_fixture":
            manifest = json.loads((CLIPS / "fixtures.json").read_bytes())
        counts = {"utterances": 0, "chunks": 0, "partials": 0, "samples": 0}
        last = 0
        with closing(Recognizer()) as asr:
            # JSON comparison distinguishes true from 1 and a float from an integer.
            check(
                json.dumps(asr.meta, sort_keys=True)
                == json.dumps(log["recognizer"], sort_keys=True),
                "recognizer metadata",
            )
            for (v, event), rec in zip(spoken, records, strict=True):
                check(
                    type(rec["version"]) is int and rec["version"] == v,
                    "speech version",
                )
                check(
                    isinstance(rec["text"], str)
                    and rec["text"]
                    and rec["text"] == event["text"],
                    "request transcript",
                )
                start, end, final = rec["start"], rec["end"], rec["final"]
                queued, received = event["queued"], event["received"]
                check(
                    all(type(t) is int for t in (start, end, final, queued, received))
                    and last <= start <= end <= final == queued <= received,
                    "request clock",
                )
                last = final
                pcm = recording(folder, v, rec, manifest)
                recognize(asr, rec, pcm)
                counts["utterances"] += 1
                counts["chunks"] += len(rec["chunks"])
                counts["partials"] += len(rec["parts"])
                counts["samples"] += len(pcm) // 2
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="+", metavar="EPISODE")
    results = []
    for index, root in enumerate(parser.parse_args(argv).episodes, 1):
        try:
            result = dict(episode=index, ok=True, **replay(root))
        except Mismatch as exc:
            result = {"episode": index, "ok": False, "error": str(exc)}
        except Exception:  # noqa: BLE001 - keep local paths and speech out of the public report
            # Paths and recognizer output can appear in arbitrary exception messages.
            result = {
                "episode": index,
                "ok": False,
                "error": "invalid archive or local ASR unavailable",
            }
        results.append(result)
    ok = all(row["ok"] for row in results)
    print(json.dumps({"ok": ok, "episodes": results}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
