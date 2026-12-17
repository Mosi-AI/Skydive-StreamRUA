"""Reserve one run atomically before constructing any simulation or policy.

All attempts, including abandoned attempts, consume a slot. There is deliberately
no bulk runner, override, cleanup command or mechanism to release a spent ticket.
"""

from __future__ import annotations

import fcntl
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from ..bench.recorder import hashfile, save
from . import SCENES, TURNS

BASE = Path(__file__).resolve().parents[2]
SOUNDS = BASE / "docs/v05/voice"
CAP = 3


def sources(scene):
    paths = [
        BASE / "run.sh",
        BASE / "tools/v05.sh",
        *(BASE / "streamrua").rglob("*.py"),
        *(BASE / "tools/v05").rglob("*.py"),
        *(BASE / "tools/v05").rglob("*.sh"),
        *(SOUNDS / scene / f"{i}.wav" for i in range(1, TURNS[scene] + 1)),
    ]
    return {str(p.relative_to(BASE)): hashfile(p) for p in sorted(paths) if p.is_file()}


def revision():
    if not (BASE / ".git").exists():
        return {"commit": None, "branch": None}
    git = ["git", "--no-optional-locks", "-C", str(BASE)]
    return {
        "commit": subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True
        ).strip(),
        "branch": subprocess.check_output(
            [*git, "branch", "--show-current"], text=True
        ).strip(),
    }


def register(root: Path, scene: str):
    if scene not in SCENES:
        raise ValueError("Select one registered environment")
    base = root / scene
    if base.is_symlink():
        raise ValueError("Linked run registry")
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    for number in range(1, CAP + 1):
        folder = base / f"attempt-{number}"
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return number, folder
    raise RuntimeError(
        f"{scene} has spent all {CAP} independent runs. Ask the owner before another."
    )


@contextmanager
def attempt(root, scene, settings):
    """Serialize admission on this registry, even for simultaneous invocations."""
    base = Path(root).resolve()
    base.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (base / ".live").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        number, folder = register(base, scene)
        ticket = {
            "scene": scene,
            "attempt": number,
            "cap": CAP,
            "started_utc_ns": time.time_ns(),
            "python": platform.python_version(),
            "pid": os.getpid(),
            **revision(),
            "settings": settings,
            "sources": sources(scene),
        }
        save(folder / "ticket.json", ticket)
        print(f"{scene}  {number}/{CAP}  {folder}", flush=True)
        try:
            yield folder
        except BaseException as err:
            save(
                folder / "failed.json",
                {
                    "utc_ns": time.time_ns(),
                    "error": type(err).__name__,
                    "detail": str(err)[:700],
                },
            )
            raise
        finally:
            index = {
                str(p.relative_to(folder)): hashfile(p)
                for p in sorted(folder.rglob("*"))
                if p.is_file() and not p.is_symlink()
            }
            save(folder / "receipts.json", index)
