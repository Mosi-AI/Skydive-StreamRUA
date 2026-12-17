"""Reserve one run atomically before constructing any simulation or policy.

All attempts, including abandoned attempts, consume a slot. There is deliberately
no bulk runner, cleanup command or mechanism to release a spent ticket.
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


def limit(root: Path, scene: str) -> int:
    """One owner-authorized LIBERO continuation tied to its sealed predecessor."""
    if scene == "libero":
        approval = root / scene / "flow-4.approved"
        prior = root / scene / "attempt-3" / "receipts.json"
        if (
            approval.is_file()
            and not approval.is_symlink()
            and prior.is_file()
            and approval.read_text().strip() == hashfile(prior)
        ):
            return CAP + 1
    return CAP


def sources(scene, *, task=None):
    paths = [
        BASE / "run.sh",
        BASE / "tools/v05.sh",
        *(BASE / "streamrua").rglob("*.py"),
        *(BASE / "tools").rglob("*.py"),
        *(BASE / "tools").rglob("*.sh"),
        *(SOUNDS / scene / f"{i}.wav" for i in range(1, TURNS[scene] + 1)),
    ]
    if task == "breakfast":
        from .libero.breakfast import COUNT

        paths.extend(SOUNDS / task / f"{i}.wav" for i in range(1, COUNT + 1))
        paths.extend(
            (SOUNDS / task / "sources.json", BASE / "tools/v05/libero/breakfast.json")
        )
    elif task:
        from .catalog import DEMOS

        paths.extend(DEMOS[task].clips)
        paths.append(BASE / f"docs/data/{task}.json")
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


def register(root: Path, scene: str, *, flow=False):
    if scene not in SCENES:
        raise ValueError("Select one registered environment")
    base = root / scene
    if base.is_symlink():
        raise ValueError("Linked run registry")
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    cap = limit(root, scene) if flow else CAP
    for number in range(1, cap + 1):
        folder = base / f"attempt-{number}"
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return number, folder
    raise RuntimeError(
        f"{scene} has spent all {cap} independent runs. Ask the owner before another."
    )


@contextmanager
def attempt(root, scene, settings):
    """Serialize admission on this registry, even for simultaneous invocations."""
    base = Path(root).resolve()
    base.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (base / ".live").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if settings.get("showcase") is True:
            from .catalog import DEMOS

            task = settings["task"]
            if task not in DEMOS or DEMOS[task].scene != scene:
                raise ValueError("Unknown demonstration or environment")
            parent = base / "showcase"
            if parent.is_symlink():
                raise ValueError("Linked run registry")
            parent.mkdir(exist_ok=True, mode=0o700)
            number = cap = 1
            folder = parent / task
            try:
                folder.mkdir(mode=0o700)
            except FileExistsError as error:
                raise RuntimeError(
                    f"{task} already spent its single attempt"
                ) from error
        else:
            number, folder = register(base, scene, flow=settings.get("flow") is True)
            cap = max(CAP, number)
        ticket = {
            "scene": scene,
            "attempt": number,
            "cap": cap,
            "started_utc_ns": time.time_ns(),
            "python": platform.python_version(),
            "pid": os.getpid(),
            **revision(),
            "settings": settings,
            "sources": sources(scene, task=settings.get("task")),
        }
        save(folder / "ticket.json", ticket)
        print(f"{scene}  {number}/{cap}  {folder}", flush=True)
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
