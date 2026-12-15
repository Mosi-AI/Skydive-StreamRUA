"""Run a real simulator episode under an explicit experimental checkpoint profile."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tarfile
import traceback

from streamrua.audit import evaluate, print_summary
from streamrua.devices import allocate
from streamrua.episode import episode
from streamrua.display import DISPLAY_CHOICES, DISPLAY_MS
from streamrua.evidence import now, save
from streamrua.experiment import archive, new_run
from streamrua.pool import ROOT, Replicas, Worker
from streamrua.replay import verify
from streamrua.runtime import MODES
from streamrua.scenarios import CASES, LONG_TAKES

from .download import check, default_dir
from .identity import Profile


class ModelWorker(Worker):
    timeout = 600

    def __init__(self, key, binding, folder, python):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=binding,
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            PYTHONPATH=str(ROOT),
            HF_HUB_OFFLINE="1",
            TIKTOKEN_CACHE_DIR=str(Path(os.environ["STREAMRUA_HOME"]) / "tiktoken"),
        )
        self.launch(
            [str(python), "-Bu", "-m", "experiments.models.worker", key, str(folder)],
            env,
        )


class ModelReplicas(Replicas):
    def __init__(self, profile, mode, folder, python):
        self.profile, self.policy = profile, "arm"
        count = profile.count(mode)
        self.start_ns = now()
        if not Path(python).is_file():
            raise FileNotFoundError(f"Missing model interpreter at {python}")
        check(folder, profile.key)
        self.sha256 = profile.sha256
        self.check_ms = (now() - self.start_ns) / 1e6
        self.cards, self.samples = allocate(count * profile.shards)
        self.workers, self.meta = [], []
        try:
            for i in range(count):
                self.workers.append(
                    ModelWorker(profile.key, self.binding(i), folder, python)
                )
        except BaseException:
            self.close()
            raise

    def binding(self, index):
        return self.profile.binding(self.cards, index)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=("9b", "35b"))
    p.add_argument("cases", nargs="*")
    p.add_argument("--mode", choices=MODES, default="event-1")
    p.add_argument("--folder", type=Path)
    p.add_argument("--python", type=Path)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--display-ms", type=int, choices=DISPLAY_CHOICES, default=DISPLAY_MS
    )
    p.add_argument("--voice", action="store_true")
    p.add_argument("--verify", type=Path)
    p.add_argument("--all-frames", action="store_true")
    args = p.parse_args()
    profile = Profile(args.key)
    if args.verify:
        if args.cases:
            p.error("Verify a recording or start new episodes")
        result = verify(
            args.verify, physics=True, full=args.all_frames, profile=profile
        )
        print(json.dumps(result))
        return 0 if result["case_pass"] else 1
    cases = args.cases or ["D01"]
    if any(
        c not in {*CASES, *LONG_TAKES, "live", "straight", "D01-late"} or c == "D10"
        for c in cases
    ):
        p.error(
            "Use D01–D09, a long take, straight, D01-late or live. D10 is reserved for 4B."
        )
    profile.count(args.mode)
    python = args.python or (
        Path(os.environ["STREAMRUA_MODEL_PY"])
        if args.key == "9b"
        else Path(os.environ["STREAMRUA_HOME"]) / "q4/bin/python"
    )
    folder = (args.folder or default_dir(args.key)).resolve()
    batch = new_run(f"experimental-{args.key}-{args.mode}")
    print("Experimental batch", batch, flush=True)
    archive(batch)
    with tarfile.open(batch / "adapter.tar.gz", "x:gz") as archive_file:
        for f in profile.source():
            archive_file.add(
                Path(__file__).parent / f,
                arcname="experiments/models/" + f,
                recursive=False,
            )
    save(
        batch / "spec.json",
        dict(
            checkpoint=profile.name,
            replicas=profile.count(args.mode),
            shards=profile.shards,
            weights=profile.weights,
            mode=args.mode,
            cases=cases,
            adapter=profile.source(),
        ),
    )
    try:
        pool = ModelReplicas(profile, args.mode, folder, python)
    except BaseException:
        (batch / "error.log").write_text(traceback.format_exc())
        raise
    ok = True
    try:
        for i, case in enumerate(cases, 1):
            out = batch / f"{i:02}-{case}"
            out.mkdir()
            print("Recording", out, flush=True)
            try:
                episode(
                    out,
                    case,
                    args.mode,
                    replicas=pool,
                    policy="arm",
                    timeout=args.timeout,
                    port=args.port if case == "live" else None,
                    voice_enabled=args.voice,
                    display_ms=args.display_ms,
                )
                summary = evaluate(out, profile=profile)
                save(out / "summary.json", summary)
                print_summary(summary)
                ok &= summary["case_pass"]
            except Exception:
                (out / "error.log").write_text(traceback.format_exc())
                traceback.print_exc()
                ok = False
                if not pool.meta or any(w.p.poll() is not None for w in pool.workers):
                    break
    finally:
        exits = pool.close()
        save(batch / "released.json", dict(codes=exits))
        print("Worker exits", exits, flush=True)
    return 0 if ok and all(x == 0 for x in exits) else 1


if __name__ == "__main__":
    sys.exit(main())
