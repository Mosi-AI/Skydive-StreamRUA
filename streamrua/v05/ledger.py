"""Reserve one run atomically before constructing any simulation or policy.

All attempts, including abandoned attempts, consume a slot. There is deliberately
no bulk runner, cleanup command or mechanism to release a spent ticket.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import platform
import subprocess
import time
import zipfile
from contextlib import contextmanager
from itertools import count
from pathlib import Path

from ..bench.recorder import hashfile, save
from . import SCENES, TURNS
from .libero.handoff import KEY as HANDOFF
from .libero.handoff import USER_FILES

BASE = Path(__file__).resolve().parents[2]
SOUNDS = BASE / "assets/speech"
CAP = 3


# Each continuation binds a sealed predecessor. After the original four
# trials a plain hash is insufficient to authorize uncapped model usage.
HANDOFF_LINKS = {2: "retry_of", 3: "validation_of", 4: "revalidation_of"}


def handoff_link(number):
    return HANDOFF_LINKS.get(number, "continuation_of")


def handoff_limit(parent: Path) -> int:
    prior = parent / HANDOFF
    cap = 1
    for number in count(2):
        marker = parent / f"{HANDOFF}-{number}.approved"
        receipts = prior / "receipts.json"
        required = [marker, receipts]
        if number in (2, 4):
            required.append(prior / "failed.json")
        if prior.is_symlink() or not all(
            p.is_file() and not p.is_symlink() for p in required
        ):
            break
        digest = hashfile(receipts)
        expected = digest if number <= 4 else f"handoff-{number} uncapped {digest}"
        if marker.read_text().strip() != expected:
            break
        cap = number
        prior = parent / f"{HANDOFF}-{number}"
    return cap


def handoff_predecessor(parent, number):
    from .audit import load, verify_files

    folder = parent / HANDOFF
    digest = None
    for n in range(1, number):
        verify_files(folder)
        prior = load(folder / "ticket.json")
        if not (
            prior["scene"] == "libero"
            and prior["attempt"] == prior["cap"] == n
            and prior["settings"]["task"] == HANDOFF
            and (n == 1 or prior["settings"].get(handoff_link(n)) == digest)
            and (n <= 4 or prior["settings"].get("uncapped") is True)
        ):
            raise ValueError("Mismatched handoff predecessor")
        digest = hashfile(folder / "receipts.json")
        folder = parent / f"{HANDOFF}-{n + 1}"
    return folder, digest


def _handoff_slot(parent, number, settings):
    if (number > 4) != (settings.get("uncapped") is True):
        raise ValueError(
            "Uncapped handoff requires an explicitly authorized continuation"
        )
    if number >= 3 and not (
        settings.get("supervision_version") in (2, 3)
        and settings.get("monitor") == settings.get("jev") == "active"
    ):
        raise ValueError("Expected handoff closed-loop validation")
    if number >= 4 and not (
        settings["supervision_version"] == 3 and settings.get("semantic") == "active"
    ):
        raise ValueError("Expected continuous semantic validation")
    folder, digest = handoff_predecessor(parent, number)
    if number > 1:
        settings = {**settings, handoff_link(number): digest}
    return folder, settings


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
        SOUNDS / "credits.json",
        *(BASE / "streamrua").rglob("*.py"),
        *(BASE / "tools").rglob("*.py"),
        *(BASE / "tools").rglob("*.sh"),
        *(BASE / "tools").rglob("*.cpp"),
        *(BASE / "requirements").rglob("*.txt"),
        *(SOUNDS / scene / f"{i}.wav" for i in range(1, TURNS[scene] + 1)),
    ]
    if task == "breakfast":
        from .libero.breakfast import COUNT

        paths.extend(SOUNDS / task / f"{i}.wav" for i in range(1, COUNT + 1))
        paths.extend(
            (SOUNDS / task / "sources.json", BASE / "tools/v05/libero/breakfast.json")
        )
    elif task == HANDOFF:
        paths.append(SOUNDS / "manifest.json")
        paths.extend(SOUNDS / name for name in USER_FILES)
    elif task:
        from .catalog import DEMOS

        paths.append(SOUNDS / "manifest.json")
        paths.extend(DEMOS[task].clips)
        paths.append(BASE / f"assets/tasks/{task}.json")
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


def _study_slot(base, scene, settings):
    """New cross-platform protocol, separate from all historical admissions."""
    from .release.cases import CASES

    case = settings["study_case"]
    if (
        case not in CASES or CASES[case].platform != scene
        or any(k in settings for k in ("task", "showcase", "flow"))
    ):
        raise ValueError("Expected one registered cross-platform case")
    parent = base / "release" / case
    if parent.parent.is_symlink() or parent.is_symlink():
        raise ValueError("Linked study registry")
    parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    for number in count(1):
        folder = parent / f"attempt-{number:03}"
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return number, folder


def _snapshot(folder, files):
    """Save just the receipt-listed inputs locally before a release device opens."""
    with zipfile.ZipFile(folder / "sources.zip", "x") as archive:
        for name, digest in sorted(files.items()):
            path = BASE / name
            if path.is_symlink() or path.resolve(strict=True) != path or not path.is_relative_to(BASE):
                raise ValueError(f"Unsafe source path: {name}")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Source changed during registration: {name}")
            entry = zipfile.ZipInfo(name)
            entry.external_attr = (0o100755 if path.stat().st_mode & 0o111 else 0o100644) << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)


@contextmanager
def attempt(root, scene, settings):
    """Serialize admission on this registry, even for simultaneous invocations."""
    base = Path(root).resolve()
    base.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (base / ".live").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if "study_case" in settings:
            number, folder = _study_slot(base, scene, settings)
            cap = None
        elif settings.get("showcase") is True:
            from .catalog import DEMOS

            task = settings["task"]
            if task == HANDOFF:
                valid = scene == "libero"
            else:
                valid = task in DEMOS and DEMOS[task].scene == scene
            if not valid:
                raise ValueError("Unknown demonstration or environment")
            parent = base / "showcase"
            if parent.is_symlink():
                raise ValueError("Linked run registry")
            parent.mkdir(exist_ok=True, mode=0o700)
            number = cap = 1
            folder = parent / task
            if task == HANDOFF:
                number = cap = handoff_limit(parent)
                folder, settings = _handoff_slot(parent, number, settings)
            try:
                folder.mkdir(mode=0o700)
            except FileExistsError as error:
                if task == HANDOFF and number >= 3:
                    raise RuntimeError(
                        "handoff already spent its closed-loop validation"
                    ) from error
                if task == HANDOFF and number == 2:
                    raise RuntimeError(
                        "handoff already spent its authorized retry"
                    ) from error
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
        print(f"{scene}  {number}/{cap if cap is not None else '∞'}  {folder}", flush=True)
        try:
            if "study_case" in settings:
                _snapshot(folder, ticket["sources"])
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
