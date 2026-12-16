"""Static, offline checks for a single-GPU Linux Isaac Sim 5.1 environment.

Run from *inside* the intended device namespace. This never loads a driver,
imports Isaac Sim, accepts a license, starts a job or samples GPU activity.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

SYSTEM_LIBS = (Path("/usr/lib/x86_64-linux-gnu"), Path("/lib/x86_64-linux-gnu"))
GLX = "libGLX_nvidia.so.0"
EGL = "libEGL_nvidia.so.0"
# Include libraries loaded at run time even when they are absent from the
# Vulkan loader's DT_NEEDED list.
KIT_LIBS = ("libvulkan.so.1", "libEGL.so.1", "libGL.so.1", "libGLU.so.1", "libXt.so.6")
VENDORS = (GLX, EGL, "libcuda.so.1", "libnvidia-ml.so.1", "libnvoptix.so.1")
# Public NVIDIA Linux x86-64 no-compat32 archive. Pin whole files, including
# actively resolved compute libraries. A filename alone cannot identify a build.
R535_179 = {
    "libcuda.so.1": "72292ce965b2b270281a7493ce04bdf087d524a174412c97bbd4e0924d9713ec",
    "libnvidia-ml.so.1": "f4873c468d49ef71ca1fab84ef11abe8af158b318f297c3b7872bf7e2b5c4bf2",
    GLX: "36a14e62478565a32e4d3990f8500204374db5d8e6f7c9cd27e79d7e181bef83",
    EGL: "c8b81a9191f86ab6b626762df3148155fba22e2f0ef7764e72f362c4eff58175",
    "libnvidia-glcore.so.535.179": "70ce507da9cd1f96084be750e9c584883bfb5f3ed55e25f0ab1c43a1b5e66b73",
    "libnvidia-eglcore.so.535.179": "99ac249f44b4652d39978acfa76ad6206a6f6a46ec3e4157b676c575a32204f5",
    "libnvidia-glsi.so.535.179": "c96b5ceb22a6ac2947e506fafa6ce8185e777d33bde52ef047b440759876dd37",
    "libnvidia-tls.so.535.179": "d154c028025d349a784de71841bc43bf66466af3585d54570d4c58df6afe05b8",
    "libnvidia-rtcore.so.535.179": "707e7802ed1c0c20657e227e0d29ef82d57269667c6e63f823b17b99c0081dd6",
    "libnvidia-glvkspirv.so.535.179": "e88a8740688f1ea137e2011ce5d25d604cf880ec7f08d72d534bc700ee912d4a",
    "libnvoptix.so.1": "87f5135f71ccd888e1b1d5c850be73ed651397ffaf66cc9dd6afb392f29c74d3",
    "libnvidia-ngx.so.1": "196c6cbd6647201de25f47b68c9149e9aa2d03319348c31c725836fcbe7a7728",
    "libnvidia-api.so.1": "e8a2423d30c4bc95510ac287b2442f2833d3599eceb7ed20f1a7c38e145a8548",
    "nvoptix.bin": "4d503305011ff2abfc9f00b389286471c6bad7f1c08692373ef85129d30fbdf9",
}


def kernel_version():
    for path in (
        Path("/sys/module/nvidia/version"),
        Path("/proc/driver/nvidia/version"),
    ):
        try:
            raw = path.read_text(encoding="ascii")
        except (OSError, UnicodeError):
            continue
        match = re.search(r"(?:^|Kernel Module\s+)(\d{3}\.\d+(?:\.\d+)?)\s", raw + "\n")
        if match:
            return match[1]
    return None


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def read_icd(path, library=GLX):
    """Check the supported SONAME-only GLVND manifest profile."""
    if not path.is_file() or path.stat().st_size > 65536:
        return False
    data = json.loads(path.read_text("utf-8"))
    icd = data.get("ICD") if isinstance(data, dict) else None
    if not isinstance(icd, dict) or icd.get("library_path") != library:
        return False
    if data.get("file_format_version") not in ("1.0.0", "1.0.1"):
        return False
    if library == EGL:
        return True
    api = icd.get("api_version")
    return isinstance(api, str) and re.fullmatch(r"\d+\.\d+\.\d+", api) is not None


def manifest_ok(path, library):
    try:
        return read_icd(path, library)
    except (ValueError, OSError, RecursionError):
        return False


def rtx_blocked(path, version):
    """Read Kit's version-1 Linux RTX deny ranges. The upper endpoint is exclusive."""
    if not path.is_file() or path.stat().st_size > 1024 * 1024 or not version:
        raise ValueError("missing driver version or rules")
    text = re.sub(r"(?m)^[ \t]*//.*$", "", path.read_text("utf-8"))
    data = json.loads(text)
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("unknown driver rules format")
    rules = data["rtx"]["linux-x86_64"]
    if not isinstance(rules, list):
        raise ValueError("invalid RTX driver rules")  # noqa: TRY004 - malformed external configuration

    def bound(values):
        parts = tuple(values[k] for k in ("major", "minor", "patch", "build"))
        if any(type(n) is not int or n < 0 for n in parts):
            raise ValueError("invalid driver version")
        return parts

    parts = tuple(int(n) for n in version.split("."))
    current = parts + (0,) * (4 - len(parts))
    for rule in rules:
        if type(rule["blocked"]) is not bool:
            raise ValueError("invalid blocked flag")
        if rule["blocked"]:
            start = bound(rule["min"]) if "min" in rule else (0, 0, 0, 0)
            end = bound(rule["max"])
            if start >= end:
                raise ValueError("empty driver range")
            if start <= current < end:
                return True
    return False


def dynamic(path, name):
    # ldd can execute code from the target. Read ELF metadata as data.
    result = subprocess.run(
        ["/usr/bin/readelf", "-h", "-d", "-W", "--", str(path)],
        env={"LC_ALL": "C"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    soname = re.search(r"\(SONAME\).*?\[(.*?)\]", result.stdout)
    if (
        "ELF64" not in result.stdout
        or "X86-64" not in result.stdout
        or not soname
        or soname[1] != name
    ):
        raise ValueError("expected x86-64 shared library with matching SONAME")
    return re.findall(r"\(NEEDED\).*?\[(.*?)\]", result.stdout)


def libraries(version, dirs):
    """Check first matches in the stated search order and walk DT_NEEDED."""
    vendor = set(VENDORS)
    if version:
        for name in ("glcore", "eglcore", "glsi", "tls", "rtcore", "glvkspirv"):
            vendor.add(f"libnvidia-{name}.so.{version}")
    pins = R535_179 if version == "535.179" else {}
    pending = vendor | set(KIT_LIBS) | set(pins)
    seen, missing, invalid, mismatched = set(), set(), set(), set()
    verified = 0
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if not re.fullmatch(r"[A-Za-z0-9_+.-]+", name):
            invalid.add("unexpected DT_NEEDED entry")
            continue
        try:
            path = next((d / name for d in dirs if (d / name).is_file()), None)
            if path is None:
                missing.add(name)
                continue
            real = path.resolve(strict=True)
            if name in pins:
                if digest(real) != pins[name]:
                    mismatched.add(name)
                    continue
                verified += 1
            if name in vendor and (
                not version or real.name != name.split(".so.")[0] + ".so." + version
            ):
                mismatched.add(name)
                continue
            if name != "nvoptix.bin":
                pending.update(dynamic(real, name))
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            invalid.add(name)
    return {
        "sha256_matches": verified,
        "sha256_expected": len(pins),
        "entries_checked": len(seen),
        "missing": sorted(missing),
        "mismatched": sorted(mismatched),
        "invalid": sorted(invalid),
    }


def device(path, major=None, minor=None):
    try:
        info = path.lstat()
    except OSError:
        return False
    return (
        stat.S_ISCHR(info.st_mode)
        and (major is None or os.major(info.st_rdev) == major)
        and (minor is None or os.minor(info.st_rdev) == minor)
        and os.access(path, os.R_OK | os.W_OK)
    )


def gpu_fds(majors):
    """An open GPU descriptor can survive hiding its path. Inspect only our own fd metadata."""
    count = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            info = os.fstat(int(fd))
        except OSError as exc:
            if (
                exc.errno == errno.EBADF
            ):  # The directory iterator closed its descriptor.
                continue
            raise
        if stat.S_ISCHR(info.st_mode) and os.major(info.st_rdev) in majors:
            count += 1
    return count


def isolation(dev, expected):
    nodes, aliases = [], 0
    for path in dev.iterdir():
        if re.fullmatch(r"nvidia[0-9]+", path.name):
            nodes.append(path)
            continue
        # A bind mount can expose a second GPU under an unrelated filename.
        info = path.lstat()
        if stat.S_ISCHR(info.st_mode):
            major, minor = os.major(info.st_rdev), os.minor(info.st_rdev)
            if major == 226 or (major == 195 and minor < 254):
                aliases += 1
    # Path.glob can silently skip an unreadable directory. Only absence is OK.
    try:
        drm = [
            p for p in (dev / "dri").iterdir() if p.name.startswith(("renderD", "card"))
        ]
    except FileNotFoundError:
        drm = []
    minor = int(nodes[0].name[6:]) if len(nodes) == 1 else None
    one = minor is not None and minor < 254 and device(nodes[0], 195, minor)
    if expected is not None:
        one = one and nodes[0].name == f"nvidia{expected}"
    majors = Path("/proc/devices").read_text("ascii")
    uvm = re.search(r"(?m)^\s*(\d+)\s+nvidia-uvm$", majors)
    uvm_major = int(uvm[1]) if uvm else None
    inherited = gpu_fds({195, 226, uvm_major})
    return {
        "gpu_nodes": len(nodes),
        "drm_nodes": len(drm),
        "extra_device_aliases": aliases,
        "inherited_gpu_fds": inherited,
        "single_node": one and not drm and aliases == 0 and inherited == 0,
        "control": device(dev / "nvidiactl", 195, 255),
        "uvm": bool(uvm) and device(dev / "nvidia-uvm", uvm_major, 0),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--lib-dir",
        action="append",
        type=Path,
        default=[],
        help="Search before system libraries, in order",
    )
    parser.add_argument(
        "--icd", type=Path, default=Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
    )
    parser.add_argument(
        "--egl-vendor", type=Path, help="Also check the NVIDIA EGL vendor JSON file"
    )
    parser.add_argument(
        "--require-pins",
        action="store_true",
        help="Fail if no matching SHA-256 profile exists",
    )
    parser.add_argument(
        "--kit-rules",
        type=Path,
        help="Check the installed kit/driver-requirements.json",
    )
    parser.add_argument(
        "--expect-minor",
        type=int,
        help="Expected /dev/nvidiaN minor, distinct from a CUDA ordinal",
    )
    parser.add_argument(
        "--require-python",
        action="store_true",
        help="Also require CPython 3.11 in this process",
    )
    args = parser.parse_args(argv)
    version = kernel_version()
    icd_ok = manifest_ok(args.icd, GLX)
    egl_ok = manifest_ok(args.egl_vendor, EGL) if args.egl_vendor is not None else None
    libs = libraries(version, [*args.lib_dir, *SYSTEM_LIBS])
    try:
        nodes = isolation(Path("/dev"), args.expect_minor)
    except OSError:
        nodes = {}
    try:
        glibc = os.confstr("CS_GNU_LIBC_VERSION") or ""
    except (OSError, ValueError):
        glibc = ""
    libc_version = re.fullmatch(r"glibc (\d+)\.(\d+)(?:\.\d+)?", glibc)
    py_ok = sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 11)
    host_ok = (
        os.uname().machine == "x86_64"
        and libc_version
        and tuple(map(int, libc_version.groups())) >= (2, 35)
    )
    problems = []
    if not host_ok:
        problems.append("linux_x86_64_glibc_2_35")
    if not version:
        problems.append("unknown_kernel_driver")
    blocked = None
    if args.kit_rules is not None:
        try:
            blocked = rtx_blocked(args.kit_rules, version)
        except (KeyError, TypeError, ValueError, OSError, RecursionError):
            problems.append("unreadable_kit_rules")
        if blocked:
            problems.append("kit_rtx_driver_blocked")
    if not icd_ok:
        problems.append("nvidia_glx_icd")
    if egl_ok is False:
        problems.append("nvidia_egl_vendor")
    if args.require_pins and not libs["sha256_expected"]:
        problems.append("no_sha256_profile")
    if any(libs[k] for k in ("missing", "mismatched", "invalid")):
        problems.append("library_check")
    if not all(nodes.get(k) for k in ("single_node", "control", "uvm")):
        problems.append("device_namespace")
    if args.require_python and not py_ok:
        problems.append("cpython_3_11")
    print(
        json.dumps(
            {
                "scope": "static_only",
                "kernel_driver": version,
                "kit_rtx_driver_blocked": blocked,
                "glibc": glibc,
                "python_3_11": py_ok,
                "icd_ok": icd_ok,
                "egl_vendor_ok": egl_ok,
                "libraries": libs,
                "devices": nodes,
                "problems": problems,
                "static_ok": not problems,
                "gpu_idle_checked": False,
                "runtime_tested": False,
            },
            indent=2,
        )
    )
    return 2 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
