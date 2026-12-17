"""Measure recorded host times, engine throughput and simulated trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from streamrua.v04.audit import inspect
from streamrua.v04.metrics import measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", nargs="+", type=Path)
    p.add_argument(
        "--asr", action="store_true", help="Re-decode each recorded waveform"
    )
    args = p.parse_args()
    failed = False
    for root in args.episodes:
        try:
            proof = inspect(root, reprocess=args.asr)
            report = measure(root)
            report["evidence"] = proof
        except Exception as exc:  # noqa: BLE001 - preserve other results in a series
            report = {"id": root.name, "error": f"{type(exc).__name__}: {exc}"}
            failed = True
        print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
