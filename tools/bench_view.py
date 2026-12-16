"""View explicitly selected StreamRUA bench episodes offline (Python 3.10+).

    python3 tools/bench_view.py EPISODE [EPISODE ...] --port 0
    python3 tools/bench_view.py EPISODE [EPISODE ...] --export NEW_DIRECTORY
    python3 tools/bench_view.py EPISODE [EPISODE ...] --single-file NEW.html

The same small, allowlisted projection powers HTTP and file://. Nothing in the
browser ever opens a run directory. Only use recordings you trust and review
the actual camera pixels before sharing an export. Numeric recordings are
verified before playback. Export only scripted numeric episodes.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path

if __package__:
    from . import bench_actions_view as actions
else:
    import sys

    # Direct script execution puts tools/ on sys.path, but not the package root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import bench_actions_view as actions

DOCS = Path(__file__).resolve().parents[1] / "docs"
TEMPLATE = DOCS / "bench" / "viewer.html"
MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".mp4": "video/mp4",
    ".png": "image/png",
}
CASES = {"straight", "switch", "reverse", "rapid", "recall", "live"}
SCENES = {"libero": "LIBERO", "robotwin": "RoboTwin", "robodojo": "RoboDojo"}
PROVIDERS = {"codex": "Codex", "hf": "HF", "chat": "Chat", "responses": "Responses"}
RECALL = "Actually do the very first request again, for the original object."

# Only these exact task phrases may be exported from interactive web input.
# Include a caption and an offline translation only for the phrases actually used.
INSTRUCTIONS = {
    "Put the orange juice carton in the basket.": ("橙汁|Orange juice", "把橙汁盒放进篮子里。"),
    "Put the milk carton in the basket.": ("牛奶|Milk", "把牛奶盒放进篮子里。"),
    "Lift the green cube.": ("绿色方块|Green cube", "抬起绿色方块。"),
    "Lift the red cube.": ("红色方块|Red cube", "抬起红色方块。"),
    "Pick up the toy car and hold it at least 10 cm above the table.": (
        "玩具车|Toy car",
        "拿起玩具车，保持在桌面上方至少 10 厘米处。",
    ),
    "Pick up the shampoo bottle and hold it at least 10 cm above the table.": (
        "洗发水瓶|Shampoo bottle",
        "拿起洗发水瓶，保持在桌面上方至少 10 厘米处。",
    ),
    RECALL: (None, "还是按最开始的指令来，操作最初那个物体。"),
    "别拿洗发水瓶了，改为抓起白色玩具车。": (
        "白色玩具车|White toy car",
        "Leave the shampoo bottle and pick up the white toy car instead.",
    ),
    "别拿绿色了，改为拿起红色方块。": (
        "红色方块|Red cube",
        "Leave the green one and pick up the red cube instead.",
    ),
}

# Only emit public display names. Keep inference packages and model paths out of this CLI.
MODEL_ALIASES = {
    "Fast-RUA-4B-SFT": ("4b", "4b-sft", "fast-rua-4b"),
    "Fast-RUA-9B-SFT": ("9b", "9b-sft", "fast-rua-9b"),
    "Fast-RUA-27B": ("27b",),  # A size alone does not establish the training variant.
    "Fast-RUA-27B-RL": ("27b-rl",),
    "Fast-RUA-27B-SFT": ("27b-sft",),
    "Fast-RUA-27B-Real": ("27b-real",),
    "Fast-RUA-Qwen4-35B-A3B-SFT": (
        "35b",
        "35b-sft",
        "fast-rua-35b",
        "fast-rua-35b-sft",
        "qwen4-35b-a3b-sft",
    ),
    "Qwen3.5-2B": ("qwen-2b",),
    "Qwen3.5-0.8B": ("qwen-0.8b",),
    "Qwen3-VL-2B-Instruct": ("qwen3-vl-2b",),
    "InternVL3_5-2B-HF": ("internvl3.5-2b", "internvl3.5-2b-hf", "internvl3_5-2b"),
    "SmolVLM-500M-Instruct": ("smolvlm-500m",),
    "GPT-6.3 Astra": ("astra", "gpt-6.3-astra"),
}
PUBLIC_NAMES = {
    key.lower(): name for name, aliases in MODEL_ALIASES.items() for key in (name, *aliases)
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def flag(value):
    return value if type(value) is bool else None


def label(value):
    return value if isinstance(value, str) and re.fullmatch("[A-Z]", value) else None


def model_name(model):
    """Resolve bench aliases and known public repositories without exposing identifiers."""
    if not isinstance(model, str) or not model.isascii():
        return None
    key = model.lower()
    if "/" in key:
        org, _, key = key.partition("/")
        if org not in {
            "haodong082399",
            "haodong123",
            "zhide730",
            "qwen",
            "opengvlab",
            "huggingfacetb",
        }:
            return None
    if key in PUBLIC_NAMES:
        return PUBLIC_NAMES[key]
    if re.fullmatch(r"gpt-\d{1,2}(?:\.\d{1,2})?(?:-astra|-mini|-nano)?", model, re.IGNORECASE):
        return model.upper().replace("-ASTRA", " Astra")
    if re.fullmatch(r"qwen\d{1,2}(?:\.\d)?-\d{1,3}(?:\.\d)?b", key):
        return "Qwen" + key[4:].upper()
    return None


def recorded_model(model, summary, cfg):
    """Prefer the worker's actual model over an abbreviated configuration alias."""
    fallback = None
    for record in (model, summary, cfg):
        for field in ("model", "model_name", "repository"):
            name = model_name(record.get(field))
            if name == "Fast-RUA-27B":
                fallback = name
            elif name:
                return name
    return fallback


def environment_scope(info, summary, scene):
    """Keep scene identity, native status and the recorded physics backend separate."""
    native = flag(info.get("native"))
    if native is None:
        native = flag(summary.get("native"))
    implementation = prose(
        info.get("implementation") or info.get("native_vs_port") or info.get("disclosure")
    )
    backend = prose(info.get("backend")) or ""
    if scene == "robodojo" and native is True:
        # Some metadata templates retain the CPU port disclosure. Never attribute it
        # to a native episode, or infer a particular Isaac version from the scene name.
        if re.search(r"\b(?:port|ported)\b", implementation or "", re.IGNORECASE):
            implementation = None
        match = re.fullmatch(
            r"(?:RoboDojo / )?Isaac Sim( \d+(?:\.\d+){0,3})?( \(PhysX CPU, RTX camera\))?",
            backend,
            re.IGNORECASE,
        )
        backend = "RoboDojo / Isaac Sim" + "".join(match.groups("")) if match else None
    elif scene == "robodojo" and backend == "MuJoCo CPU / OSMesa (RoboDojo task port)":
        backend = "MuJoCo CPU / OSMesa"
    elif scene == "robotwin":
        if not re.fullmatch(r"RoboTwin [\d.]+ / SAPIEN [\d.b]+ / PhysX CPU", backend):
            backend = None
    elif scene == "libero" and "MuJoCo" in (implementation or ""):
        backend = "MuJoCo"
    else:
        backend = None
    return {"native": native, "backend": backend, "implementation": implementation}


def prose(value):
    """Bounded public scene descriptions, never prompts or arbitrary log text."""
    if not isinstance(value, str) or not 0 < len(value) <= 800:
        return None
    if not re.fullmatch(r"[\w .,()'’+\-;:!?，。！？、（）]+", value.replace(" / ", " ")):
        return None
    if re.search(
        r"(?i)\b(?:token|api[_ -]?key|bearer|password|secret|session|thread|sk-|gh[op]_|hf_)"
        r"|[0-9a-f]{12}|[\w-]{30,}|\d{9}|\.\.",
        value,
    ):
        return None
    return value


def safe_video(data):
    """Keep the recorder's compressed frames and offsets. Drop optional container tags."""
    buf = bytearray(data)

    def boxes(start, stop):
        while start < stop:
            require(stop - start >= 8, "Broken camera MP4")
            size, kind = struct.unpack_from(">I4s", buf, start)
            require(8 <= size <= stop - start, "Invalid camera box")
            if kind in (b"moov", b"trak", b"mdia"):
                boxes(start + 8, start + size)
            elif kind in (b"udta", b"meta", b"uuid", b"free"):
                # The standard FFmpeg encoder tag is safe to retain byte-for-byte.
                payload = bytes(buf[start + 8 : start + size])
                if not (
                    kind == b"udta"
                    and re.fullmatch(
                        rb".{4}meta\x00{4}.{4}hdlr\x00{8}mdirappl\x00{9}.{4}ilst.{4}\xa9too"
                        rb".{4}data\x00{3}\x01\x00{4}Lavf[0-9.]{1,16}",
                        payload,
                        re.DOTALL,
                    )
                ):
                    buf[start + 4 : start + size] = b"free" + bytes(size - 8)
            start += size

    require(data[4:8] == b"ftyp", "Expected camera MP4")
    boxes(0, len(data))
    return bytes(buf)


def safe_image(data):
    """Copy only the PNG image chunks. Do not export EXIF, comments or text."""
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), "Expected input PNG")
    result = bytearray(data[:8])
    pos = 8
    while len(data) - pos >= 12:
        n, kind = struct.unpack_from(">I4s", data, pos)
        end = pos + 12 + n
        require(end <= len(data), "Truncated input PNG")
        if kind in (b"IHDR", b"PLTE", b"IDAT", b"tRNS", b"IEND"):
            result += data[pos:end]
        if kind == b"IEND":
            return bytes(result)
        pos = end
    raise ValueError("Incomplete input PNG")


def read_file(root, relative):
    path = root / relative
    require(
        not path.parent.is_symlink()
        and not path.is_symlink()
        and path.is_file()
        and path.resolve().is_relative_to(root),
        f"Missing or unsafe {relative}",
    )
    return path.read_bytes()


def moving_ticks(steps, job, *, takeover=None, version=None):
    """Count whole moving approach ticks within one inference window."""
    finish = job.get("finish")
    if finish is None:
        return None
    # A superseded request can finish without starting. Its inference window is empty.
    begin = job.get("begin", finish)
    stop = min(finish, steps[takeover]["begin"]) if takeover else finish
    moving = 0
    for prev, tick in pairwise(steps):
        if version is not None and not (tick["owner"] == tick["requested"] == version):
            continue
        if tick["line"].startswith("APPROACH ") and begin <= tick["begin"] and tick["end"] <= stop:
            a, b = prev["state"].get("eef"), tick["state"].get("eef")
            if not a or not b:
                return None
            moving += int(math.dist(a, b) > 0.00001)
    return moving


def movement(steps, version, selected, previous, plan):
    """Recompute approach and turn from physics ticks, independent of summary fields."""
    first = closer = turn = None
    streak = 0
    for i, tick in enumerate(steps[1:], 1):
        if tick["owner"] != version:
            continue
        if first is None:
            first = i
        if not selected or tick["line"] != f"APPROACH {selected}":
            streak = 0
            continue
        before = steps[i - 1]["state"]["distances"]
        after = tick["state"]["distances"]
        nearer = (
            number(before.get(selected))
            and number(after.get(selected))
            and before[selected] - after[selected] > 0.0001
        )
        if nearer and closer is None:
            closer = i
        # Progress towards both points is possible. Require two consecutive
        # steps whose squared distance preference shifts towards the new one.
        if (
            nearer
            and previous
            and previous != selected
            and number(before.get(previous))
            and number(after.get(previous))
            and after[previous] ** 2 - after[selected] ** 2
            > before[previous] ** 2 - before[selected] ** 2
        ):
            streak += 1
            if streak == 2 and turn is None:
                turn = i
        else:
            streak = 0

    moving = moving_ticks(steps, plan, takeover=first) if previous else 0
    return first, closer, turn, moving


def episode(root, ordinal, files, *, exporting=False):
    """Derive display data from events and applied ticks, never summary.timeline."""
    root = Path(root).resolve(strict=True)
    manifest = {}
    if (root / "hashes.json").exists():
        manifest = json.loads(read_file(root, "hashes.json"))

    def load(name):
        data = read_file(root, name)
        if manifest:
            require(
                hashlib.sha256(data).hexdigest() == manifest.get(name),
                f"Digest mismatch for {name}",
            )
        return data

    def doc(name):
        return json.loads(load(name + ".json"))

    summary = doc("summary")
    env = doc("environment")
    info = env["info"]
    cfg = doc("config") if (root / "config.json").exists() else {}
    staged = cfg.get("staged") is True
    model = doc("model") if (root / "model.json").exists() else {}
    hz = info["hz"]
    require(number(hz) and hz > 0, "Invalid simulation frequency")
    steps = [json.loads(line) for line in load("steps.jsonl").splitlines()]
    events = [json.loads(line) for line in load("events.jsonl").splitlines()]
    require(
        steps
        and summary.get("frames", len(steps)) == len(steps)
        and summary.get("steps", len(steps) - 1) == len(steps) - 1,
        "Frame count mismatch",
    )
    folder = f"media/{ordinal:02d}"
    video = f"{folder}/camera.mp4"
    files[video] = safe_video(load("camera.mp4"))
    if cfg.get("schema") == 4:
        return {
            "scene": SCENES.get(cfg["scene"]),
            "model": recorded_model(model, summary, cfg),
            "provider": PROVIDERS.get(cfg.get("provider")),
            "video": video,
            **actions.project(
                root,
                cfg,
                info,
                steps,
                events,
                files[video],
                lambda seq: safe_image(load(f"q{seq:02d}/input.png")),
                folder,
                files,
                exporting=exporting,
            ),
        }
    commands = {cmd[:-5] for cmd in info["commands"] if re.fullmatch(r"[A-Z_]{1,24} \{id\}", cmd)}

    def action(text):
        return (
            isinstance(text, str)
            and len(text) >= 3
            and text[:-2] in commands
            and text[-2] == " "
            and label(text[-1])
        )

    # Run-length encode just what was applied. No pose dumps, timestamps or job identifiers.
    spans = []
    pending = holds = stale_contact = 0
    for i, s in enumerate(steps):
        require(s["frame"] == i == s["state"]["step"], "Discontinuous step or frame")
        require(
            all(type(s[k]) is int and s[k] >= 0 for k in ("owner", "requested", "begin", "end"))
            and s["begin"] <= s["end"]
            and (not i or steps[i - 1]["end"] <= s["begin"]),
            "Invalid tick order",
        )
        line = s["line"]
        require(
            (i == 0 and line is None) or line == "HOLD" or action(line), "Invalid executed line"
        )
        sub = s["state"].get("subcommand")
        if not isinstance(sub, str) or not re.fullmatch(
            r"[A-Z_]{1,20}(?: [A-Z])?(?: -?\d{1,4}(?:\.\d+)?)?", sub
        ):
            sub = None
        key = {"requested": s["requested"], "owner": s["owner"], "line": line, "sub": sub}
        if not spans or any(spans[-1][k] != v for k, v in key.items()):
            spans.append(dict(start=i, **key))
        spans[-1]["end"] = i
        if line == "HOLD":
            holds += 1
        elif i and s["requested"] != s["owner"]:
            if line.startswith("APPROACH "):
                pending += 1
            else:
                stale_contact += 1

    requests = [e for e in events if e["kind"] == "request"]
    require(requests, "No request events")
    jobs = {}
    for e in events:
        kind = e["kind"]
        if kind == "dispatch":
            seq, step, ver = e["seq"], e["step"], e["version"]
            require(
                type(seq) is int
                and seq == len(jobs) + 1
                and type(step) is int
                and 0 <= step < len(steps)
                and type(ver) is int
                and 1 <= ver <= len(requests)
                and type(e["review"]) is bool,
                "Invalid image association",
            )
            name = f"q{seq:02d}/input"
            meta = doc(name)
            image = load(name + ".png")
            require(
                all(meta[k] == e[k] for k in ("seq", "step", "version", "review"))
                and meta["image_sha256"] == hashlib.sha256(image).hexdigest(),
                "Input mismatch",
            )
            src = f"{folder}/{'review' if e['review'] else 'plan'}-{ver}.png"
            require(src not in files, "Duplicate input")
            files[src] = safe_image(image)
            jobs[seq] = {
                "version": ver,
                "review": e["review"],
                "src": src,
                "step": step,
                "deltas": [],
                "lines": [],
                "discarded": False,
                "agree": None,
            }
        elif kind == "worker":
            job = jobs[e["id"]]
            require(job["version"] == e["version"], "Wrong output version")
            if e["event"] == "delta":
                job["deltas"].append(e)
            elif e["event"] in ("begin", "finish"):
                job[e["event"]] = e["at"]
            elif staged and e["event"] == "fault":
                job["finish"] = e["at"]
        elif kind == "line":
            jobs[e["seq"]]["lines"].append(e)
        elif kind == "discard":
            jobs[e["seq"]]["discarded"] = True
        elif kind == "check":
            jobs[e["seq"]]["agree"] = flag(e["agree"])

    def image_info(job):
        # Keep whitespace and partial final command prefixes in cancelled model output.
        raw = "".join(d["text"] for d in job["deltas"])
        if staged:
            verbs = commands - {"APPROACH"} if job["review"] else commands & {"APPROACH"}
        else:
            verbs = {"CHECK"} if job["review"] else commands
        allowed = {"END"} | {f"{verb} {k}" for verb in verbs for k in info["labels"] if label(k)}
        parts = raw.split("\n")
        if (
            len(raw) > 2048
            or any(
                part.strip(" \t\r") and part.strip(" \t\r") not in allowed for part in parts[:-1]
            )
            or not any(line.startswith(parts[-1].strip(" \t\r")) for line in allowed)
        ):
            raw = None
        return {k: job[k] for k in ("src", "step", "discarded", "agree")} | {"raw": raw}

    timeline = []
    for version, r in enumerate(requests, 1):
        at = r["step"]
        require(
            r["version"] == version
            and type(at) is int
            and 0 <= at < len(steps)
            and (version == 1 or timeline[-1]["requested_step"] <= at),
            "Invalid request boundary",
        )
        calls = {j["review"]: j for j in jobs.values() if j["version"] == version}
        plan, review = calls[False], calls.get(True)
        require(plan["step"] == at, "Request / input step mismatch")
        origin = r["received"]

        def ms(when, origin=origin):
            if when is None:
                return None
            require(type(when) is int and when >= origin, "Invalid response time")
            return round((when - origin) / 1e6, 3)

        delta = next(iter(plan["deltas"]), None)
        line = next(iter(plan["lines"]), None)
        selected = line["line"][-1] if line and action(line["line"]) else None
        owner = r["owner"]
        require(type(owner) is int and 0 <= owner < version, "Invalid prior owner")
        previous = timeline[owner - 1]["selected"] if owner else None
        first, closer, turn, moving = movement(steps, version, selected, previous, plan)

        text = prose(r.get("text"))
        if exporting:
            scripted = r.get("source") == "script" and text in [
                *env.get("instructions", {}).values(),
                RECALL,
            ]
            if not scripted and not (r.get("source") == "web" and text in INSTRUCTIONS):
                text = None
        subject, translation = INSTRUCTIONS.get(text, (None, None))
        timeline.append(
            {
                "version": version,
                "requested_step": at,
                "text": text,
                "subject": subject,
                "translation": translation,
                "expected": label(r.get("expected")),
                "selected": selected,
                "plan": image_info(plan),
                "review": image_info(review) if review else None,
                "first_delta_ms": ms(delta["received"] if delta else None),
                "delta_step": delta["step"] if delta else None,
                "first_line_ms": ms(line["received"] if line else None),
                "line_step": line["step"] if line else None,
                "control_ms": ms(steps[first]["begin"] if first else None),
                "first_step": first,
                "closer_ms": ms(steps[closer]["end"] if closer else None),
                "closer_step": closer,
                "turn_ms": ms(steps[turn]["end"] if turn else None),
                "turn_step": turn,
                "moving_ticks_before_commit": moving,
            }
        )
        if staged:
            followup = review["lines"][0] if review and review["lines"] else None
            timeline[-1].update(
                followup_step=review["step"] if review else None,
                followup_first_line_ms=ms(followup["received"] if followup else None),
                followup_line_step=followup["step"] if followup else None,
                followup_finish_ms=ms(review.get("finish") if review else None),
                followup_moving_ticks=moving_ticks(steps, review, version=version) if review else 0,
            )

    for s in spans:
        require(s["owner"] <= s["requested"] <= len(requests), "Unknown control version")
    for r in timeline:
        for k in ("delta_step", "line_step", "followup_line_step"):
            require(
                r.get(k) is None or type(r[k]) is int and 0 <= r[k] < len(steps),
                "Invalid event step",
            )

    physical = summary.get("physical") or {}
    scene = summary.get("scene") or cfg.get("scene")
    if not scene and isinstance(info.get("backend"), str):
        scene = info["backend"].split(" / ", 1)[0]
    scene = scene.lower() if isinstance(scene, str) else None
    case = summary.get("case", cfg.get("case"))
    provider = summary.get("provider", cfg.get("provider"))
    return {
        "scene": SCENES.get(scene),
        "case": case if case in CASES else None,
        "model": recorded_model(model, summary, cfg),
        "provider": PROVIDERS.get(provider),
        "staged": staged,
        "swap_labels": cfg.get("swap_labels") is True,
        **environment_scope(info, summary, scene),
        "assistance": prose(info.get("assistance")),
        "task": prose(info.get("task")),
        "passed": flag(summary.get("passed")),
        "legacy": cfg.get("schema", 1) < 2,
        "physical": flag(physical.get("passed")),
        "milk": flag(physical.get("native_milk_success")),
        "native_success": flag(physical.get("native_success")),
        "reward_rebound": flag(physical.get("reward_rebound")),
        "stream": flag(summary.get("stream")),
        "holds": holds,
        "continued": pending,
        "stale_contact": stale_contact,
        "steps": len(steps) - 1,
        "hz": hz,
        "video": video,
        "spans": spans,
        "timeline": timeline,
        "wall_motion_s": round((steps[-1]["end"] - steps[1]["begin"]) / 1e9, 3)
        if len(steps) > 1
        else None,
    }


def fonts():
    # A data URL inside a local stylesheet also works from file:// without a font server.
    styles = []
    for name, face, license_name, weight in (
        ("DM-Sans", "DM Sans", "dmsans", "100 1000"),
        ("SkydiveHan", "Skydive Han", "notosanssc", "400"),
    ):
        src = DOCS / "fonts" / (name + ".ttf")
        license_file = src.with_name(license_name + "-OFL.txt")
        if src.is_file() and license_file.is_file():
            data = base64.b64encode(src.read_bytes()).decode("ascii")
            notice = "\n".join(
                line.rstrip() for line in license_file.read_text(encoding="utf-8").splitlines()
            )
            styles.append(
                f"/* {notice} */\n"
                f"@font-face{{font-family:'{face}';font-weight:{weight};font-display:swap;"
                f"src:url(data:font/ttf;base64,{data}) format('truetype')}}"
            )
    return "\n".join(styles).encode()


def viewer_template(single_file, files, *, template=None):
    """Hash trusted template blocks before inserting any episode data."""
    html = (template or TEMPLATE).read_text(encoding="utf-8")
    for marker in ("<!--LOCAL_FONTS-->", "<!--CSP-->", "<!--EPISODES-->"):
        require(html.count(marker) == 1, "Invalid viewer template")
    if single_file:
        local_fonts = "<style>" + fonts().decode("utf-8") + "</style>"
    else:
        files["fonts.css"] = fonts()
        local_fonts = '<link rel="stylesheet" href="fonts.css">'
    html = html.replace("<!--LOCAL_FONTS-->", local_fonts)

    def hashes(tag):
        blocks = re.findall(f"<{tag}>(.*?)</{tag}>", html, re.DOTALL)
        require(blocks, f"Missing viewer {tag}")
        return " ".join(
            "'sha256-" + base64.b64encode(hashlib.sha256(block.encode()).digest()).decode() + "'"
            for block in blocks
        )

    styles = hashes("style")
    assets = (
        "img-src data:; media-src blob:"
        if single_file
        else "img-src 'self' data:; media-src 'self'"
    )
    if not single_file:
        styles += " 'self'"
    policy = (
        "default-src 'none'; base-uri 'none'; form-action 'none'; connect-src 'none'; "
        f"script-src {hashes('script')}; style-src {styles}; font-src data:; {assets}"
    )
    return html.replace(
        "<!--CSP-->", f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
    )


def gallery(roots, *, exporting=False, single_file=False):
    files = {}
    episodes = [
        episode(root, i, files, exporting=exporting or single_file)
        for i, root in enumerate(roots, 1)
    ]
    require(episodes, "Supply at least one episode")
    numeric = any(item.get("schema") == 4 for item in episodes)
    if numeric:
        episodes = [actions.for_gallery(item, INSTRUCTIONS) for item in episodes]
    if single_file:

        def embed(name):
            mime = MIME[Path(name).suffix]
            return f"data:{mime};base64," + base64.b64encode(files.pop(name)).decode("ascii")

        for item in episodes:
            item["video"] = embed(item["video"])
            if numeric:
                for call in item["calls"]:
                    call["src"] = embed(call["src"])
                continue
            for request in item["timeline"]:
                for call in (request["plan"], request["review"]):
                    if call:
                        call["src"] = embed(call["src"])
        require(not files, "Unexpected media in single-file export")
    html = viewer_template(single_file, files, template=actions.TEMPLATE if numeric else None)
    data = json.dumps(episodes, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    files["index.html"] = html.replace("<!--EPISODES-->", data).encode()
    return files


def export_gallery(roots, destination, *, single_file=False):
    require(not Path(destination).is_symlink(), "Cannot export to a symlink")
    dest = Path(destination).resolve()
    roots = list(roots)
    require(
        not any(dest.is_relative_to(Path(root).resolve()) for root in roots)
        and not any(
            (p / "steps.jsonl").exists() or (p / "summary.json").exists() for p in dest.parents
        ),
        "Cannot export inside a run",
    )
    require(not dest.exists(), "Choose a new export destination")
    if single_file:
        require(dest.suffix.lower() == ".html", "Choose a new .html file")
        page = gallery(roots, single_file=True)["index.html"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as out:
            out.write(page)
        return
    files = gallery(roots, exporting=True)
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)


def byte_range(header, size):
    match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", header.strip(), re.ASCII | re.IGNORECASE)
    if not match:
        raise ValueError("Invalid range")
    start, stop = match.groups()
    if not start:
        require(stop and int(stop) > 0, "Invalid suffix")
        return max(0, size - int(stop)), size - 1
    left, right = int(start), min(size - 1, int(stop)) if stop else size - 1
    require(left <= right, "Unsatisfiable range")
    return left, right


class Viewer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass  # A seek can cancel an in-flight media request.

    def do_HEAD(self):
        self.serve(False)

    def do_GET(self):
        self.serve(True)

    def serve(self, body):
        if not re.fullmatch(
            r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?",
            self.headers.get("Host", ""),
            re.IGNORECASE,
        ):
            return self.send_error(403)
        key = self.path.partition("?")[0]
        # Exact lookup only. There is no URL-to-filesystem mapping or directory listing.
        key = "index.html" if key == "/" else key.removeprefix("/")
        data = self.server.files.get(key)
        if data is None:
            return self.send_error(404)
        size = len(data)
        header = self.headers.get("Range")
        try:
            first, last = byte_range(header, size) if header is not None else (0, size - 1)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(206 if header is not None else 200)
        self.send_header("Content-Type", MIME[Path(key).suffix])
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(last - first + 1))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        if header is not None:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        if body:
            self.wfile.write(memoryview(data)[first : last + 1])


def server(files, port=0):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Viewer)
    httpd.files = files
    return httpd


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("episodes", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--port", type=int, help="127.0.0.1 only. 0 selects a free port (default)")
    mode.add_argument(
        "--export",
        "--export-static",
        type=Path,
        metavar="NEW_DIRECTORY",
        help="Create a sanitized offline gallery and exit",
    )
    mode.add_argument(
        "--single-file",
        type=Path,
        metavar="NEW.html",
        help="Embed the sanitized gallery, fonts and all media in one new HTML file",
    )
    args = parser.parse_args(argv)
    try:
        if args.single_file is not None:
            export_gallery(args.episodes, args.single_file, single_file=True)
            print("Exported one offline HTML file. Open it directly in your browser.")
            return
        if args.export is not None:
            export_gallery(args.episodes, args.export)
            print("Exported offline gallery. Open index.html in the new directory.")
            return
        port = args.port if args.port is not None else 0
        require(0 <= port <= 65535, "Port must be between 0 and 65535")
        with server(gallery(args.episodes), port) as httpd:
            print(f"StreamRUA Bench   http://127.0.0.1:{httpd.server_port}/", flush=True)
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(f"Cannot load gallery: {exc}")


if __name__ == "__main__":
    main()
