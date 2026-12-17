"""Run every published clip through the actual PCM clock and streaming recognizer."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from streamrua.actions.speech import RATE, read_pcm
from streamrua.bench.recorder import hashes, hashfile, new_dir, save
from streamrua.v04.voice import AUDIO, Voice


def normalized(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def check(out, lang):
    root = new_dir(out, "asr-" + lang)
    print(root, flush=True)
    with Voice(root, lang) as session:
        for clip in sorted((AUDIO / lang).glob("*.wav")):
            session.play(clip.stem)
            while not session.poll():
                time.sleep(0.002)
            print(clip.stem, session.records[-1]["text"], flush=True)
    # Ground-truth text is read only after the recognizer has exited.
    reference = json.loads((AUDIO / "manifest.json").read_text())["files"]
    results = []
    for row in session.records:
        key = f"{lang}/{row['clip']}.wav"
        expected = reference[key]
        pcm = read_pcm(root / row["file"])
        duration = len(pcm) / (2 * RATE)
        results.append(
            {
                "file": key,
                "identical_pcm": pcm == read_pcm(AUDIO / key)
                and hashfile(AUDIO / key) == expected["sha256"],
                "text": row["text"],
                "match": normalized(row["text"]) == normalized(expected["text"]),
                "first_partial_ms": (row["parts"][0]["at"] - row["start"]) / 1e6
                if row["parts"]
                else None,
                "duration_ms": duration * 1000,
                "asr_ms": (row["final"] - row["start"]) / 1e6,
                "flush_ms": (row["final"] - row["end"]) / 1e6,
                "paced": row["end"] - row["start"] >= round(1e9 * duration),
            }
        )
    passed = {
        r["file"] for r in results if r["identical_pcm"] and r["match"] and r["paced"]
    }
    ok = bool(passed) and passed == {k for k in reference if k.startswith(lang + "/")}
    save(root / "summary.json", {"passed": ok, "clips": results})
    hashes(root)
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lang", choices=("en", "zh", "both"), default="both")
    p.add_argument(
        "--out", type=Path, default=Path(os.getenv("STREAMRUA_RUNS", "runs")) / "v04"
    )
    args = p.parse_args()
    languages = ["zh", "en"] if args.lang == "both" else [args.lang]
    results = [check(args.out, lang) for lang in languages]
    return int(not all(results))


if __name__ == "__main__":
    raise SystemExit(main())
