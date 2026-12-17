"""Serve exactly one Isaac Sim connection on an already isolated GPU.

Start with python -m tools.v05.dojo.worker --run ... in the prepared Kit
environment. For the car or shampoo demo, add --gallery for the fixed 1080p
side view. The first client disconnect closes this worker. No automatic
restart or second reset. An unused listener also has a finite idle timeout.
"""

from __future__ import annotations

import argparse
import os
import socket
from pathlib import Path

from streamrua.v05.dojo.socket import seal
from streamrua.v05.dojo.view import GALLERY_NAME, NAME, SIZE, register


def serve(listener, path, app, root, timeout, *, view=NAME):
    from tools.v04_dojo_server import FILM_VIEWS, Rendering, _physics_workers, episode

    options = Rendering(
        size=SIZE,
        view=view,
        fabric=True,
        fast_reads=True,
        timed_substeps=True,
        # Prior matched ticks did not show a reproducible gain from wrapping
        # take_action in torch.inference_mode. Keep native execution.
        physics_inference=False,
    )
    listener.listen(1)
    listener.settimeout(timeout)
    with register(FILM_VIEWS, view), _physics_workers(2):
        marker, identity = seal(path)
        with marker.open("x", encoding="ascii") as out:
            out.write(identity)
        try:
            print("READY RoboDojo v5", options, flush=True)
            client, _ = listener.accept()
            with client:
                client.settimeout(timeout)
                try:
                    episode(client, app, root, options)
                except EOFError:
                    # Closing the one protocol connection ends the one scene.
                    print("RoboDojo client disconnected", flush=True)
        finally:
            marker.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", required=True, action="store_true")
    for name in (
        "socket",
        "repo-root",
        "experience",
        "portable-root",
        "material-cache",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--idle-seconds", type=int, default=600)
    parser.add_argument(
        "--gallery",
        action="store_true",
        help="Fixed side view for demo car and shampoo. The head camera is unchanged.",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.idle_seconds <= 3600:
        parser.error("Idle timeout must be between 1 and 3600 seconds")
    from tools import bench_native_frame as native
    from tools.bench_isaac_server import offline

    os.umask(0o077)
    path = args.socket.absolute()
    directory = path.parent.stat()
    if directory.st_uid != os.getuid() or directory.st_mode & 0o077:
        parser.error("Use a new private socket directory with mode 0700")
    root = args.repo_root.resolve(strict=True)
    experience = args.experience.resolve(strict=True)
    kit = args.portable_root.resolve(strict=True)
    cache = args.material_cache.resolve(strict=True)
    os.chdir(path.parent)
    native.check_checkout(root)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        try:
            native.require_idle_gpu()
            from isaacsim import SimulationApp

            SimulationApp.DEFAULT_LAUNCHER_CONFIG["limit_cpu_threads"] = 8
            launcher = native.launch(root, experience, kit)
            try:
                _layer = offline(root, cache)
                serve(
                    listener,
                    path,
                    launcher.app,
                    root,
                    args.idle_seconds,
                    view=GALLERY_NAME if args.gallery else NAME,
                )
            finally:
                path.unlink(missing_ok=True)
                launcher.app.close()
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
