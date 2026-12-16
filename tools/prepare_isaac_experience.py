"""Create or check a separate RoboDojo Isaac Lab 2.3.2 experience, offline.

No simulator imports, extension installs, license changes or GPU access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

TEMPLATE_SHA256 = "c1bd3ad4796249923b3d82994abcb40c779a9bf9bae55647348a115d30b0d9a2"
IMPORTER = "isaacsim.asset.importer.urdf"
REQUESTED = "2.4.31"
SUPPORTED = ("2.4.30", REQUESTED)
PIN = b'"isaacsim.asset.importer.urdf" = {version = "2.4.31", exact = true}'
RELATIVE_SOURCE = b'"${app}/../source"'


def installed_version(isaacsim):
    # Kit permits repeated sections in .kit files. Parse only the extension
    # metadata with a TOML reader. The experience itself must keep its bytes.
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib  # Optional on Python 3.10, also used by pytest.

    config = isaacsim / "exts" / IMPORTER / "config" / "extension.toml"
    if not config.is_file():
        raise ValueError("Missing the Isaac Sim URDF importer extension metadata")
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    package = data.get("package")
    version = package.get("version") if isinstance(package, dict) else None
    if version not in SUPPORTED:
        raise ValueError(
            "Expected URDF importer 2.4.30 or 2.4.31 in the Isaac Sim 5.1 wheel"
        )
    return version


def render(template, version, source):
    folder = str(source)
    if (
        not PurePosixPath(folder).is_absolute()
        or ".." in PurePosixPath(folder).parts
        or any(c.isspace() or not c.isprintable() or c in ':$"\\' for c in folder)
    ):
        raise ValueError(
            "Use an absolute Kit extension folder without whitespace, colons or substitutions"
        )
    if version not in SUPPORTED:
        raise ValueError("Unsupported importer version")
    if template.count(PIN) != 1 or template.count(RELATIVE_SOURCE) != 1:
        raise ValueError(
            "Expected a single exact URDF pin and one Isaac Lab source entry"
        )
    new_pin = PIN.replace(REQUESTED.encode("ascii"), version.encode("ascii"))
    value = json.dumps(folder, ensure_ascii=False).encode("utf-8")
    return template.replace(PIN, new_pin).replace(RELATIVE_SOURCE, value)


def prepare(repo, isaacsim, output, *, runtime_source=None, check=False):
    repo = repo.resolve(strict=True)
    isaacsim = isaacsim.resolve(strict=True)
    lab = (repo / "third_party/IsaacLab").resolve(strict=True)
    source = lab / "source"
    if not (source / "isaaclab/config/extension.toml").is_file():
        raise ValueError(
            "Missing the Isaac Lab source extension. Check the pinned submodules"
        )
    original = lab / "apps/isaaclab.python.kit"
    if not original.is_file():
        raise ValueError("Missing the Isaac Lab experience template")
    template = original.read_bytes()
    if hashlib.sha256(template).hexdigest() != TEMPLATE_SHA256:
        raise ValueError(
            "Unexpected Isaac Lab template. Use the pinned checkout without local edits"
        )
    version = installed_version(isaacsim)
    contents = render(
        template, version, source if runtime_source is None else runtime_source
    )
    target = output.parent.resolve() / output.name
    if target.suffix != ".kit" or target.is_symlink():
        raise ValueError(
            "Choose a separate .kit file without a symlink at the destination"
        )
    if (
        any(target.is_relative_to(tree) for tree in (repo, lab, isaacsim))
        or "site-packages" in target.parts
    ):
        raise ValueError(
            "Keep the generated experience outside source checkouts and installed packages"
        )
    if check:
        if not target.is_file() or target.read_bytes() != contents:
            raise ValueError(
                "The specified experience does not match the expected copy"
            )
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(contents)
    return {
        "operation": "verified" if check else "created",
        "template_sha256": TEMPLATE_SHA256,
        "experience_sha256": hashlib.sha256(contents).hexdigest(),
        "urdf_requested": REQUESTED,
        "urdf_installed": version,
        "urdf_pin_changed": version != REQUESTED,
        "exact": True,
        "source_folder": "absolute",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--repo-root", type=Path, required=True, help="Pinned RoboDojo checkout"
    )
    parser.add_argument(
        "--isaacsim",
        type=Path,
        required=True,
        help="Installed isaacsim package directory",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New external .kit file"
    )
    parser.add_argument(
        "--runtime-source",
        help="Absolute Isaac Lab source path as seen by Kit, if remapped",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the existing output without writing",
    )
    args = parser.parse_args(argv)
    try:
        report = prepare(
            args.repo_root,
            args.isaacsim,
            args.output,
            runtime_source=args.runtime_source,
            check=args.check,
        )
    except FileExistsError:
        parser.error("Output already exists. Use --check or choose a new file")
    except OSError as exc:
        parser.error(
            f"Cannot access the specified source, installation or output ({exc.strerror})"
        )
    except ModuleNotFoundError:
        parser.error("Use Python 3.11 or install tomli on Python 3.10")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
