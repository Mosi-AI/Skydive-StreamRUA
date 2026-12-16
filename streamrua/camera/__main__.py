"""Run the camera-only interface in the single simulated scene."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path
import shutil
import tempfile

from ..physics import SETTLE
from ..evidence import save, now
from .plant import Plant
from .pool import Workers
from .session import Inbox, Session
from .recording import Views, Log
from ..evidence import pixels_sha


def options(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("message", nargs="?", help="Initial request in natural language")
    p.add_argument(
        "--turn",
        nargs=2,
        metavar=("AFTER_STEP", "MESSAGE"),
        action="append",
        default=[],
    )
    p.add_argument(
        "--check",
        type=int,
        action="append",
        default=[],
        help="Ask for a fresh visual check after this step",
    )
    p.add_argument(
        "--review-every", type=int, default=0, help="Periodic visual checks, in steps"
    )
    p.add_argument("--port", type=int, help="Accept loopback requests from the browser")
    p.add_argument(
        "--voice", action="store_true", help="Local push-to-talk on the web console"
    )
    p.add_argument(
        "--voice-demo",
        action="store_true",
        help="Stream the two bundled WAVs to the local ASR during control.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--shuffle",
        type=int,
        default=34,
        help="Independent seed for the visual address permutation",
    )
    p.add_argument(
        "--gpus",
        type=int,
        choices=(0, 1, 2, 3, 4, 6, 8),
        default=0,
        help="0 uses a CPU model process",
    )
    p.add_argument(
        "--vision",
        choices=("4b", "9b"),
        default="4b",
        help="Model for intent, visual decisions and reviews",
    )
    p.add_argument(
        "--actor",
        choices=("4b", "9b"),
        default="4b",
        help="Model writing MOVE / OPEN / CLOSE",
    )
    p.add_argument(
        "--strategy",
        choices=("direct", "resolved", "planned"),
        default="planned",
        help="Read the dialogue directly, resolve it first, or also request a separate transfer plan",
    )
    p.add_argument(
        "--early-text",
        action="store_true",
        help="Resolve a revision while preparing the corresponding camera exposure",
    )
    p.add_argument(
        "--preempt",
        action="store_true",
        help="Stop obsolete decoding after a decision or a complete action line",
    )
    p.add_argument(
        "--engine",
        choices=("stock", "stream", "lookup", "history"),
        help="Stock greedy, streaming with fixed prefixes, optional motion lookup, or exact dialogue prefill reuse on repeated checks",
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--clock", choices=("step", "wall"), default="step")
    p.add_argument(
        "--parallel-camera",
        action="store_true",
        help="Render detached scenes on the step clock too",
    )
    p.add_argument(
        "--capture",
        choices=("arrival", "free"),
        default="arrival",
        help="Prepare the revision image immediately or once a worker becomes free",
    )
    p.add_argument("--budget", type=int, default=800)
    p.add_argument(
        "--root", type=Path, default=Path(os.environ.get("STREAMRUA_RUNS", "runs"))
    )
    p.add_argument("--idle", type=int, default=900)
    q = p.parse_args(args)
    if q.port is None and not q.message:
        p.error("Specify the first instruction or use --port")
    if q.port is not None and not 0 <= q.port <= 65535:
        p.error("Invalid port")
    if q.voice_demo and (q.port is not None or q.clock != "wall" or not q.message):
        p.error("--voice-demo needs a CLI request on the wall clock without a browser")
    if q.voice and q.port is None:
        p.error("--voice requires --port")
    if q.clock == "wall" and (not q.gpus or (q.vision != q.actor and q.gpus < 2)):
        p.error("Use a GPU for wall-clock control")
    if (
        not 1 <= q.threads <= 32
        or not SETTLE < q.budget <= 10000
        or not 1 <= q.idle <= 3600
    ):
        p.error("Invalid budget, idle timeout or thread count")
    try:
        q.turn = [(int(i), s) for i, s in q.turn]
    except ValueError:
        p.error("Invalid turn step")
    if (
        q.turn != sorted(q.turn, key=lambda t: t[0])
        or any(i <= SETTLE or i >= q.budget for i, _ in q.turn)
        or q.review_every < 0
        or any(i <= SETTLE or i >= q.budget for i in q.check)
    ):
        p.error("Provide increasing step numbers after settling and within the run")
    if q.gpus >= 2 and q.clock == "wall" and not q.review_every:
        q.review_every = 6
    q.parallel_camera = q.parallel_camera or q.clock == "wall"
    q.engine = q.engine or ("stream" if q.gpus else "stock")
    if q.early_text and q.strategy == "direct":
        p.error("--early-text requires --strategy resolved or planned")
    if q.preempt and q.engine == "stock":
        p.error("--preempt requires --engine stream, history or lookup")
    return q


def launch(q, workers):
    q.root.mkdir(parents=True, exist_ok=True)
    dest = Path(
        tempfile.mkdtemp(
            prefix=datetime.now().strftime("%Y%m%d-%H%M%S-camera-"), dir=q.root
        )
    )
    print("Camera run", dest, flush=True)
    src = dest / "source"
    src.mkdir()
    hashes = {}
    for f in sorted(Path(__file__).parent.glob("*.py")):
        hashes[f.name] = sha256(f.read_bytes()).hexdigest()
        shutil.copyfile(f, src / f.name)
    run = dict(
        seed=q.seed,
        shuffle=q.shuffle,
        clock=q.clock,
        replicas=workers.meta,
        strategy=q.strategy,
        preempt=q.preempt,
        review_every=q.review_every,
        check=q.check,
        budget=q.budget,
        source=hashes,
        resolver=2,
        early_text=q.early_text,
        parallel_camera=q.parallel_camera,
        capture=q.capture,
        started_ns=now(),
        browser=q.port is not None,
        voice=q.voice or q.voice_demo,
    )
    save(dest / "config.json", run)
    with ExitStack() as stack:
        log = stack.enter_context(closing(Log(dest)))
        box = Inbox(log, q.clock)
        try:
            plant = stack.enter_context(closing(Plant(q.seed)))
            agent = Session(
                plant,
                workers,
                box,
                q.shuffle,
                q.strategy,
                q.capture,
                q.preempt,
                q.early_text,
            )
            playback = None
            if q.voice_demo:
                from ..voice import Voice
                from .mixed import inputs

                playback = inputs(stack.enter_context(closing(Voice(box))))
            if q.port is not None:
                from ..live import Server
                from ..voice import Voice

                voice = stack.enter_context(closing(Voice(box))) if q.voice else None
                agent.web = stack.enter_context(
                    closing(Server(box, q.port, voice, camera=True))
                )
            if q.parallel_camera:
                agent.views = stack.enter_context(
                    closing(Views(plant, pixels_sha(agent.pic)))
                )
            if q.message:
                box.submit(q.message, "cli")
            count = agent.run(
                q.turn, q.check, q.budget, q.review_every, q.idle, playback=playback
            )
            log.event("finished", steps=count)
            save(
                dest / "outcome.json",
                dict(
                    execution_complete=True,
                    steps=count,
                    scored=False,
                    finished_ns=now(),
                ),
            )
            print("Execution complete. Score separately by replay.", flush=True)
        except BaseException as exc:
            with box.lock:
                box.state.update(phase="failed", error=str(exc)[:240])
            log.event("failed", error=repr(exc))
            save(
                dest / "outcome.json",
                dict(
                    execution_complete=False,
                    error=repr(exc),
                    scored=False,
                    finished_ns=now(),
                ),
            )
            raise
        finally:
            with box.lock:
                box.closed = True
    return dest


def main():
    q = options()
    if q.gpus:
        os.environ.setdefault("STREAMRUA_GPUS", "0,1,2,3")
    with closing(
        Workers(q.gpus, q.threads, q.vision, q.actor, q.engine, q.strategy)
    ) as pool:
        launch(q, pool)


if __name__ == "__main__":
    main()
