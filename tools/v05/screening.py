"""Build one local, bilingual screening page from exported episodes and evidence.

All links are relative to the page. Move the page together with its library.
No simulator, network, browser service or mutable client-side database is used.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import math
import os
import re
from pathlib import Path
from urllib.parse import quote

_TAKE = re.compile(r"([a-z][a-z0-9]{1,16})-([0-9]{3,})")
_VIEW = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,48}")
_FONTS = Path(__file__).resolve().parents[2] / "assets" / "fonts"
_SECOND = 1_000_000_000
_AUDIO_CLOCK = {"speech": "start_ns", "onset": "onset_ns", "voiced": "first_ns"}


def _take(name):
    match = _TAKE.fullmatch(name) if isinstance(name, str) else None
    if not match or int(match[2]) == 0 or f"{int(match[2]):03}" != match[2]:
        raise ValueError("Invalid recording identifier")
    return match[1], int(match[2])


def _digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            sha.update(data)
    return sha.hexdigest()


def _match(actual, expected, label):
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"Recording mismatch in {label}")


def _read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _dialogue(data, duration):
    out = []
    rate = data.get("audio_hz", 48000)
    if type(rate) is not int or rate <= 0:
        raise ValueError("Invalid audio clock")
    for cue in data.get("cue_sheet", []):
        a, b = cue["start"] / rate, cue["end"] / rate
        if not 0 <= a < b <= duration or cue["channel"] not in ("user", "robot"):
            raise ValueError("Invalid dialogue interval")
        out.append([a, b, cue["channel"], cue.get("en", ""), cue.get("zh", "")])
    return sorted(out, key=lambda cue: cue[0])


def _events(rows, fps, duration, origin=None):
    """Seek to the first visible frame, but label the actual signal time.

    Speech recognition and the ensuing intent decision share a log row,
    never a presumed timestamp or controller step.
    """
    out = []
    for row in rows:
        logged = row.get("ns")
        offset = (
            logged - origin
            if logged is not None and origin is not None
            else round(row["seconds"] * _SECOND)
        )
        if abs(offset / _SECOND - row["seconds"]) > 1e-9:
            raise ValueError("Invalid event timestamp")
        if "frame_at_or_after" in row:
            _match(
                row["frame_at_or_after"],
                math.ceil(offset * fps / _SECOND),
                "event frame",
            )
        kind = row["event"]
        if kind in ("worker", "partial", "semantic_retired", "cue", "line", "parsed"):
            continue
        detail = next(
            (
                row[k]
                for k in ("choice", "verdict", "reason", "intent", "label")
                if row.get(k)
            ),
            "",
        )
        discarded = bool(row.get("drop")) or row.get("applied") is False
        field = _AUDIO_CLOCK.get(kind, "ns")
        # Older exports only know the log time. Never infer a microphone
        # detection from a subtitle, or a transcript time from a decision.
        clocks = [(kind, field if row.get(field) is not None else "ns")]
        if kind == "final" and row.get("final_ns") is not None:
            clocks.insert(0, ("asr_final", "final_ns"))
        for name, key in clocks:
            delta = offset
            if key != "ns":
                if (
                    type(logged) is not int
                    or type(row[key]) is not int
                    or row[key] > logged
                ):
                    raise ValueError("Invalid source audio timestamp")
                delta -= logged - row[key]
            frame = math.ceil(delta * fps / _SECOND)
            if delta < 0 or frame / fps >= duration:
                continue
            out.append(
                [
                    frame / fps,
                    name,
                    row.get("step") if key == "ns" else None,
                    row.get("source_row"),
                    "" if name == "asr_final" else detail,
                    discarded,
                    delta / _SECOND,
                    row.get("turn_id"),
                    key == "ns" and name in _AUDIO_CLOCK,
                ]
            )
    return sorted(out, key=lambda event: event[6])


def _retained(data, take, first, length, offset):
    """Intersect the terminal image hold with an unretimed source excerpt."""
    fields = ("origin_ns", "last_physics_ns", "end_ns")
    if any(k not in data for k in fields):
        return []
    origin, last, end = (data[k] for k in fields)
    if not origin <= last <= end:
        raise ValueError("Invalid terminal physics timestamp")
    # An ordinary partial final frame at 30 Hz is not a voice tail.
    if last == end:
        return []
    fps = data["fps"]
    start = max(0, (last - origin) / _SECOND - first / fps)
    if start >= length / fps:
        return []
    return [[offset / fps + start, (offset + length) / fps, take]]


class _Library:
    def __init__(self, library, page):
        self.root = library.resolve(strict=True)
        self.page = page
        self.hashes = {}

    def asset(self, relative, *, required=False, sha=None):
        path = self.root / relative
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Media or evidence outside the library")
        if not path.is_file():
            if required:
                raise ValueError(f"Missing file {relative}")
            return None
        if required or sha is not None:
            if path not in self.hashes:
                self.hashes[path] = _digest(path)
            _match(self.hashes[path], sha, relative)
        # Encode each relative link, including spaces, '#', '?' and any colon
        # in an ancestor folder. Never trust a URL read from a manifest.
        return "./" + quote(
            os.path.relpath(path, self.page.parent).replace(os.sep, "/")
        )

    def data(self, relative, fallback=None):
        return _read(self.root / relative) if self.asset(relative) else fallback

    def records(self):
        index = self.data("evidence/attempts.json", {})
        if "count" in index:
            _match(index["count"], len(index["attempts"]), "attempt count")
        indexed = {}
        for entry in index.get("attempts", ()):
            name = entry["id"]
            _match(_take(name), (entry["case"], entry["index"]), name)
            if name in indexed:
                raise ValueError(f"Duplicate receipt {name}")
            indexed[name] = entry
        reports = {
            p.stem
            for p in (self.root / "reports").glob("*.json")
            if _TAKE.fullmatch(p.stem)
        }
        records = {}
        for name in sorted(reports | indexed.keys(), key=_take):
            case, number = _take(name)
            entry = indexed.get(name, {})
            path = f"reports/{name}.json"
            report = self.data(path, {})
            if report:
                _match((report["case"], report["attempt"]), (case, number), path)
                if entry:
                    for key in ("receipt", "success", "platform", "files"):
                        _match(report.get(key), entry.get(key), path)
            summary = report or entry
            result = summary.get("success")
            task = summary.get("task", {})
            physical = task.get("success")
            for verdict in (result, physical):
                if verdict is not None and type(verdict) is not bool:
                    raise ValueError(f"Invalid verdict in {name}")
            native = task.get("native")
            metrics = task.get("metrics", {})
            budget = None
            if "within_native_budget" in metrics:
                steps, limit = metrics["control_steps"], metrics["native_step_limit"]
                if type(steps) is not int or type(limit) is not int:
                    raise ValueError("Invalid native step counts")
                _match(metrics["within_native_budget"], steps <= limit, name)
                budget = [steps, limit, metrics["within_native_budget"]]
            failure = summary.get("failure")
            records[name] = {
                "id": name,
                "code": case,
                "platform": summary.get("platform", ""),
                "passed": result,
                "task": physical,
                "budget": budget,
                "started": entry.get("started"),
                "reason": failure.get("error")
                if isinstance(failure, dict)
                else failure,
                "physical": task.get("checks", entry.get("physical", {})),
                "mechanism": summary.get("mechanism", {}),
                "native": native.get("checks", {}) if isinstance(native, dict) else {},
                "receipt": summary.get("receipt"),
                "files": summary.get("files"),
                "links": {
                    "report": self.asset(path, sha=entry.get("report")),
                    "config": self.asset(
                        f"evidence/{name}.json", sha=entry.get("config")
                    ),
                    "receipt": self.asset(
                        f"evidence/{name}.receipts.json", sha=summary.get("receipt")
                    ),
                },
            }
        return records

    def media(self, folder, data, key, title):
        stats = data[key]
        fps = data["fps"]
        frames = stats["frames"]
        if not (
            type(fps) in (float, int)
            and math.isfinite(fps)
            and fps > 0
            and type(frames) is int
            and frames > 0
        ):
            raise ValueError("Invalid video clock")
        if "samples" in data:
            _match(len(data["samples"]), frames, "frame count")
        for field in ("fps", "audio_hz"):
            if field in stats:
                _match(stats[field], data[field], field)
        movie = self.asset(f"{folder}/{title}.mp4", required=True, sha=stats["sha256"])
        poster = self.asset(f"{folder}/poster.jpg")
        return {
            "poster": poster,
            "duration": frames / fps,
            "fps": fps,
            "views": [["edit", movie]],
            "cues": _dialogue(data, frames / fps),
            "links": {
                "movie": movie,
                "poster": poster,
                **{tag: self.asset(f"{folder}/{tag}.srt") for tag in ("en", "zh")},
                **{
                    tag + "Vtt": self.asset(f"{folder}/{tag}.vtt")
                    for tag in ("en", "zh")
                },
                **{
                    stem: self.asset(
                        f"{folder}/{stem}.wav",
                        sha=data.get("stems", {}).get(stem + ".wav"),
                    )
                    for stem in (
                        "user",
                        "robot",
                        "environment",
                        "music",
                        "music-mixed",
                        "mix",
                    )
                },
            },
        }

    def recording(self, name, records):
        code, attempt = _take(name)
        folder = f"demos/{name}"
        manifest = f"{folder}/edition.json"
        data = self.data(manifest)
        if not data:
            raise ValueError(f"Missing edit {name}")
        _match((data["case"], data["attempt"]), (code, attempt), manifest)
        record = records.get(name)
        if record:
            _match(data.get("receipt"), record["receipt"], name)
            _match(data["platform"], record["platform"], name)
            if "scored_success" in data:
                _match(data["scored_success"], record["passed"], name)
            self.asset(f"reports/{name}.json", sha=data.get("report_sha256"))
        media = self.media(folder, data, "movie", code)
        media.update(
            id=name,
            code=code,
            platform=data["platform"],
            passed=record and record["passed"],
        )
        timeline = f"{folder}/timeline.json"
        digest = data.get("timeline_sha256")
        link = self.asset(timeline, required=digest is not None, sha=digest)
        media["events"] = _events(
            self.data(timeline, []),
            media["fps"],
            media["duration"],
            data.get("origin_ns"),
        )
        media["retained"] = _retained(data, name, 0, data["movie"]["frames"], 0)
        media["links"].update(
            edition=self.asset(manifest),
            timeline=link,
            **(record["links"] if record else {}),
        )
        angles = f"angles/{name}"
        metadata = self.data(f"{angles}/angles.json")
        if metadata:
            # Explicitly exclude the trimmed, silent preview from the switcher.
            self.asset(manifest, required=True, sha=metadata["edition"])
            for key in ("receipt", "fps", "cameras"):
                _match(metadata[key], data[key], angles)
            for view in metadata["cameras"]:
                if not _VIEW.fullmatch(view) or view in ("edit", "preview"):
                    raise ValueError("Invalid camera identifier")
                if not metadata["sha256"].get(view):
                    raise ValueError("Camera digest missing")
                url = self.asset(f"{angles}/{view}.mp4", sha=metadata["sha256"][view])
                if url:
                    media["views"].append([view, url])
            media["links"]["angles"] = self.asset(f"{angles}/angles.json")
            if metadata.get("preview", {}).get("audio") is False:
                media["links"]["preview"] = self.asset(
                    f"{angles}/preview.mp4", sha=metadata["sha256"]["preview"]
                )
        return media

    def feature(self, data, names):
        media = self.media("film", data, "film", "still-holding")
        media.update(id="film", code="film", events=[], retained=[])
        media["links"].update(
            film=self.asset("film/film.json"),
            silent=self.asset(
                "film/still-holding-silent.mp4", sha=data.get("silent_sha256")
            ),
        )
        _match(set(data["sources"]), set(names), "feature sources")
        episodes = {}
        for name, source in data["sources"].items():
            self.asset(
                f"demos/{name}/edition.json", required=True, sha=source["episode"]
            )
            self.asset(f"reports/{name}.json", sha=source.get("score"))
            episode = episodes[name] = self.data(f"demos/{name}/edition.json")
            _match(source["receipt"], episode["receipt"], name)
            _match(source["score"], episode["report_sha256"], name)
            _match(data["fps"], episode["fps"], name)
            for view, digest in source.get("cameras", {}).items():
                if view in episode.get("cameras", {}):
                    _match(digest, episode["cameras"][view], name)
        offset = 0
        for shot, frame in zip(
            data["recipe"]["reels"], data["reel_start_frames"], strict=True
        ):
            _match(offset, frame, "chapter start")
            start = frame / data["fps"]
            length = shot["n"]
            if type(length) is not int or length < 1:
                raise ValueError("Invalid chapter length")
            offset += length
            for item in shot.get("grid", [] if shot.get("end") else [shot]):
                episode = episodes.get(item["take"])
                if (
                    not episode
                    or not 0 <= item["at"] <= episode["movie"]["frames"] - length
                ):
                    raise ValueError("Invalid chapter source")
                media["retained"].extend(
                    _retained(episode, item["take"], item["at"], length, frame)
                )
            if "take" in shot:
                media["events"].append([start, shot["take"], shot["at"] / data["fps"]])
            else:
                media["events"].append([start, "end" if shot.get("end") else "grid"])
        _match(offset, data["film"]["frames"], "feature length")
        return media

    def programme(self, selection):
        film = self.data("film/film.json")
        registered = film["recipe"]["takes"] if film else []
        if isinstance(selection, (str, Path)):
            selection = _read(Path(selection))
        if isinstance(selection, dict):
            selection = selection["takes"]
        if selection is None:
            selection = registered or sorted(
                p.parent.name for p in (self.root / "demos").glob("*/edition.json")
            )
        if not isinstance(selection, (list, tuple)) or not selection:
            raise ValueError("No recordings selected")
        for name in selection:
            _take(name)
        if len(set(selection)) != len(selection):
            raise ValueError("Repeated recording in programme")
        records = self.records()
        demos = [self.recording(name, records) for name in selection]
        feature = (
            self.feature(film, selection)
            if film and set(registered) == set(selection)
            else None
        )
        return {
            "demos": demos,
            "film": feature,
            "records": list(records.values()),
            "index": self.asset("evidence/attempts.json"),
        }


def _font(file, characters):
    """Use the existing OFL-licensed faces. WOFF subsetting is optional."""
    source = _FONTS / file
    try:
        from fontTools import subset
        from fontTools.ttLib import TTFont
    except ImportError:
        data = source.read_bytes()
        kind = "ttf"
    else:
        with TTFont(source, recalcTimestamp=False) as face:
            subsetter = subset.Subsetter()
            subsetter.populate(text=characters)
            subsetter.subset(face)
            face.flavor = kind = "woff"
            buffer = io.BytesIO()
            face.save(buffer)
            data = buffer.getvalue()
    return "data:font/" + kind + ";base64," + base64.b64encode(data).decode("ascii")


def publish(library: Path, output: Path, selection=None) -> Path:
    """Write one HTML file. A selection is a list of take IDs or a JSON file."""
    page = output if output.suffix.lower() == ".html" else output / "index.html"
    page = page.absolute()
    if page.exists() or page.is_symlink():
        raise FileExistsError(page)
    package = _Library(library, page)
    payload = json.dumps(
        package.programme(selection),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    for char in "<>&\u2028\u2029":
        payload = payload.replace(char, f"\\u{ord(char):04x}")
    text = _PAGE + _SCRIPT + payload
    licenses = "\n\n".join(
        (_FONTS / f).read_text(encoding="utf-8")
        for f in ("dmsans-OFL.txt", "notosanssc-OFL.txt")
    )
    code = base64.b64encode(hashlib.sha256(_SCRIPT.encode()).digest()).decode("ascii")
    document = (
        _PAGE.replace("@SCRIPT_HASH@", code)
        .replace("@CSS@", _CSS)
        .replace("@LATIN@", _font("DM-Sans.ttf", text))
        .replace("@HAN@", _font("SkydiveHan.ttf", text))
        .replace("@LICENSE@", html.escape(licenses))
        .replace("@SCRIPT@", _SCRIPT)
        .replace("@DATA@", payload)
    )
    page.parent.mkdir(parents=True, exist_ok=True)
    with page.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(document)
    return page


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file: data:; media-src 'self' file:; font-src data:; style-src 'unsafe-inline'; script-src 'sha256-@SCRIPT_HASH@'; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="referrer" content="no-referrer">
<title>Still Holding · 还握着 — Skydive StreamRUA</title>
<style>@CSS@</style>
</head>
<body id="top">
<svg xmlns="http://www.w3.org/2000/svg" aria-hidden="true" width="0" height="0" class="icons">
 <symbol id="mark" viewBox="0 0 47 29"><path fill="currentColor" stroke="none" d="M0 0H47L41 7H6ZM7 11H40L34 18H13ZM14 22H33L27 29H20Z"/></symbol>
 <symbol id="play" viewBox="0 0 24 24"><path d="M6 3.7 21 12 6 20.3Z" stroke="none" fill="currentColor"/></symbol>
 <symbol id="pause" viewBox="0 0 24 24"><path d="M6 4h4v16H6zM14 4h4v16h-4z" stroke="none" fill="currentColor"/></symbol>
 <symbol id="download" viewBox="0 0 24 24"><path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/></symbol>
 <symbol id="sound" viewBox="0 0 24 24"><path d="M3 9h4l5-4v14l-5-4H3ZM16 8q4 4 0 8m3-11q7 7 0 14"/></symbol>
 <symbol id="mute" viewBox="0 0 24 24"><path d="M3 9h4l5-4v14l-5-4H3Zm13 0 6 6m0-6-6 6"/></symbol>
 <symbol id="fullscreen" viewBox="0 0 24 24"><path d="M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6"/></symbol>
 <symbol id="close" viewBox="0 0 24 24"><path d="m5 5 14 14M19 5 5 19"/></symbol>
 <symbol id="expand" viewBox="0 0 24 24"><path d="M5 12h14M12 5v14"/></symbol>
 <symbol id="arrow" viewBox="0 0 24 24"><path d="M4 12h16m-7-7 7 7-7 7"/></symbol>
</svg>
<noscript>Enable JavaScript to view the local films. 请启用 JavaScript 观看本地影片。</noscript>
<header class="wrap mast">
 <a class="brand" href="#top"><svg aria-hidden="true"><use href="#mark"/></svg>Skydive StreamRUA</a>
 <nav><a href="#recordings" data-i="recordings"></a><a href="#evidence" data-i="archive"></a></nav>
 <div class="langs"><button data-lang="en" lang="en">EN</button><span>/</span><button data-lang="zh" lang="zh-Hans">中文</button></div>
</header>
<main class="wrap">
 <section class="lead" aria-labelledby="title">
  <div class="copy">
   <div class="kicker" id="format"></div>
   <h1 id="title"></h1><div id="translation"></div>
   <p class="question" data-i="question"></p>
  </div>
  <div>
   <button class="poster" id="cover"><img alt=""><span class="watch">
    <span class="play-icon"><svg aria-hidden="true"><use href="#play"/></svg></span>
    <span id="watch"></span><span class="timer" id="length"></span></span></button>
   <div class="legend"><span id="credit"></span><a id="primary"></a></div>
  </div>
 </section>
 <section id="recordings" class="section" aria-labelledby="films">
  <div class="heading"><h2 id="films" data-i="recordings"></h2><p data-i="choose"></p></div>
  <div class="grid" id="grid"></div>
  <p class="context" data-i="verdictNote"></p>
 </section>
 <section id="evidence" class="section" aria-labelledby="recordtitle">
  <div class="heading"><h2 id="recordtitle" data-i="archive"></h2><p data-i="scope"></p></div>
  <div id="filterline"><div class="filters" id="filters"></div><a id="ledger"></a></div>
  <div id="records"></div>
 </section>
</main>
<footer class="wrap colophon"><a href="#top" class="brand"><svg aria-hidden="true"><use href="#mark"/></svg>Skydive StreamRUA</a>
 <details id="licenses"><summary data-i="licenses"></summary><pre>@LICENSE@</pre></details>
</footer>
<dialog id="cinema" aria-labelledby="now">
 <div class="bar"><div><div id="roll" class="kicker"></div><h2 id="now"></h2></div>
  <button id="locale"></button><button id="dismiss"><svg aria-hidden="true"><use href="#close"/></svg></button></div>
 <div class="layout">
  <div class="deck">
   <div id="monitor">
    <div id="stage"><div id="layers"></div><button id="surface"></button>
     <div id="retained" role="status" hidden></div>
     <div id="error" role="status"></div></div>
    <div id="caption" aria-live="off"></div>
    <div class="controls">
     <button id="toggle"></button>
     <span class="timer" id="elapsed">00:00</span>
     <input id="scrub" type="range" min="0" max="1" step="any" value="0">
     <span class="timer" id="duration"></span>
     <button id="audio"></button><select id="cc"></select><button id="full"><svg aria-hidden="true"><use href="#fullscreen"/></svg></button>
    </div>
   </div>
   <div class="angles" id="cameras"></div>
   <div class="below"><span id="note"></span><a id="videoLink"></a></div>
  </div>
  <aside><div id="tabs"></div><div id="list"></div></aside>
 </div>
 <div class="shortcuts" data-i="keys"></div>
</dialog>
<script type="application/json" id="data">@DATA@</script>
<script>@SCRIPT@</script>
</body>
</html>
"""

_CSS = """
@font-face{font-family:DM;src:url(@LATIN@);font-weight:100 1000;font-display:swap}
@font-face{font-family:Han;src:url(@HAN@);font-display:swap}
:root{--paper:#f7f6f0;--ink:#181d1b;--muted:#565b55;--line:#d1d1c8;--accent:#a03e1d;--mono:ui-monospace,'SFMono-Regular',Consolas,'Liberation Mono',monospace}
*{box-sizing:border-box}
html{color:var(--ink);background:var(--paper);font:16px/1.45 DM,Han,Arial,sans-serif;-webkit-font-smoothing:antialiased}
body,p,h1,h2,h3{margin:0}
body:has(dialog[open]){overflow:hidden}
button,select,input{font:inherit;color:inherit;cursor:pointer}
button,a,select{touch-action:manipulation}
button{padding:0;border:0;background:none;text-align:inherit}
a{color:inherit;text-decoration:none}
a:hover,summary:hover{color:var(--accent)}
:focus-visible{outline:3px solid #4473db;outline-offset:3px}
svg{display:block;flex:none;width:20px;height:20px;stroke:currentColor;fill:none;stroke-width:1.65;stroke-linecap:round;stroke-linejoin:round}
.icons{position:absolute;width:0;height:0}
[hidden]{display:none!important}
.wrap{width:min(89.5%,1530px);margin-inline:auto}
.mast,.colophon,.brand,.langs,nav,.bar,.angles,.controls,.below,.legend,.filters,#filterline,.heading,.watch,.index,.facts,.downloads,.tag,.file,#tabs{display:flex;align-items:center}
.mast{height:82px;border-bottom:1px solid var(--line);gap:clamp(24px,4vw,70px)}
.brand{font-size:clamp(18px,1.45vw,24px);letter-spacing:-.032em;line-height:1;font-weight:660;gap:11px;margin-right:auto;white-space:nowrap}
.brand svg{width:1.48em;height:1em}
nav{gap:clamp(20px,3vw,50px);font-size:15px;font-weight:520}
.langs{gap:9px;color:#73766f;font-size:14px;white-space:nowrap}
.langs button{padding:9px 0}
.langs button[aria-pressed=true]{color:var(--ink);font-weight:700}
.langs span{opacity:.5}
.lead{display:grid;grid-template-columns:32fr 68fr;gap:4%;align-items:center;padding:clamp(40px,4.5vw,80px) 0 clamp(50px,6.5vw,120px)}
.kicker,.index,.mono,.timer,.code{font-family:var(--mono),Han;font-variant-numeric:tabular-nums}
.kicker,.index{font-size:12px;line-height:1.2;text-transform:uppercase;letter-spacing:.085em}
#format{display:flex;align-items:center;gap:11px}
#format:before{content:"";display:block;width:7px;height:7px;background:var(--accent);border-radius:50%}
h1{font-weight:465;letter-spacing:-.032em;font-size:clamp(68px,8.1vw,140px);line-height:.91;margin:clamp(22px,2.6vw,48px) 0 18px -.048em}
html[lang=zh-Hans] h1{font-size:clamp(58px,8vw,135px);letter-spacing:-.035em;line-height:1.1}
#translation{font-size:clamp(20px,1.85vw,33px);letter-spacing:.045em;font-weight:430;color:var(--muted)}
html[lang=zh-Hans] #translation{letter-spacing:-.035em;font-size:clamp(28px,3vw,54px)}
.question{font-size:clamp(17px,1.35vw,24px);line-height:1.41;letter-spacing:-.012em;max-width:18em;text-wrap:pretty;margin-top:clamp(25px,3.1vw,58px)}
.poster,.thumb{background:#202523;aspect-ratio:16/9;display:block;position:relative;width:100%;overflow:hidden;isolation:isolate}
.poster img,.poster video,.thumb img,.thumb video,#layers video{display:block;position:absolute;inset:0;object-fit:contain;width:100%;height:100%}
.poster:after,.thumb:after{content:"";position:absolute;inset:45% 0 0;background:linear-gradient(transparent,rgba(0,0,0,.52));pointer-events:none}
.watch{position:absolute;left:4%;right:4%;bottom:7%;color:white;gap:16px;z-index:1;font-size:clamp(17px,1.55vw,24px);font-weight:540;letter-spacing:-.02em}
.play-icon{display:grid;place-items:center;width:clamp(50px,4.5vw,74px);aspect-ratio:1;background:var(--paper);color:var(--ink);border-radius:50%;transition:transform .2s}
.play-icon svg{width:40%;height:auto;aspect-ratio:1}
.poster:hover .play-icon,.card:hover .play-icon{transform:scale(1.075)}
#length{margin-left:auto;font-size:15px}
.legend,.below{padding-top:13px;justify-content:space-between;gap:15px;font-size:14px;line-height:1.4;color:var(--muted)}
a[download]{color:var(--ink);font-weight:550;display:inline-flex;gap:7px;align-items:center;flex:none}
a[download]:hover{color:var(--accent)}
a[download] svg{width:16px;height:16px}
.section{border-top:1px solid var(--line);padding:31px 0 clamp(68px,8vw,155px)}
.heading{justify-content:space-between;align-items:baseline;gap:30px;margin-bottom:34px}
h2{font-size:clamp(30px,3.2vw,56px);letter-spacing:-.025em;font-weight:480;line-height:1.04}
.heading p{color:var(--muted);text-align:right;max-width:42em;text-wrap:balance;font-size:16px;letter-spacing:-.014em}
html[lang=zh-Hans] :is(h2,h3,.title){letter-spacing:0;line-height:1.35}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:clamp(40px,4vw,80px) clamp(20px,1.8vw,36px)}
.grid:has(.card:nth-child(2):last-child){grid-template-columns:repeat(2,minmax(0,1fr))}
.card{text-align:left;min-width:0;align-self:start}
.thumb .play-icon{position:absolute;left:16px;bottom:15px;width:38px;z-index:1}
.thumb .timer{position:absolute;right:16px;bottom:19px;z-index:1;color:#fff;font-size:14px}
.index{justify-content:space-between;gap:10px;color:var(--muted);margin:18px 0 9px;letter-spacing:.04em}
.title{display:block;font-weight:505;letter-spacing:-.022em;line-height:1.13;font-size:clamp(21px,1.92vw,32px);text-wrap:balance}
.audit,.context{display:block;color:var(--muted);font-size:14px;text-wrap:pretty;margin-top:10px}
.audit+.audit{margin-top:2px}
.context{margin-top:clamp(26px,3vw,48px);max-width:60em;line-height:1.56}
.tag{gap:7px;font-size:14px;white-space:nowrap;letter-spacing:0;text-transform:none;font-family:DM,Han,sans-serif;color:var(--muted)}
.tag:before{content:"";width:7px;height:7px;border-radius:50%;background:currentColor}
.pass{color:#176247}.fail{color:#974224}.unknown:before{background:none;box-shadow:inset 0 0 0 1px}
#filterline{justify-content:space-between;gap:14px;margin-bottom:20px;flex-wrap:wrap}
.filters{gap:9px;flex-wrap:wrap}
.filters button,.angles button,#locale{border:1px solid var(--line);padding:6px 14px;border-radius:30px;font-size:14px;font-weight:510;white-space:nowrap}
.filters button:hover,.angles button:hover,#locale:hover{border-color:var(--ink)}
.filters button[aria-pressed=true],.angles button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white}
#records details{border-top:1px solid var(--line)}
#records details:last-child{border-bottom:1px solid var(--line)}
summary{cursor:pointer}
#records summary{display:grid;grid-template-columns:7em 1fr 1fr 9em 22px;align-items:center;gap:16px;padding:19px 2px;list-style:none}
summary::-webkit-details-marker{display:none}
#records summary .title{font-size:18px;letter-spacing:-.015em}
#records summary>svg{transition:transform .2s}
#records details[open] summary>svg{transform:rotate(45deg)}
.code{font-size:13px;text-transform:uppercase;letter-spacing:.04em}
.why{font-size:14px;overflow-wrap:anywhere;color:var(--muted)}
.facts,.downloads{flex-wrap:wrap;gap:10px 28px;margin:0 0 20px;font-size:14px}
.downloads button{font-weight:550;display:inline-flex;gap:5px;align-items:center}.downloads button:hover{color:var(--accent)}.downloads svg{width:15px;height:15px}
.downloads a{text-decoration:underline;text-decoration-color:#b8b8b0;text-underline-offset:4px}
.facts .mono{font-size:12px}
.result{padding:0 0 12px 8em}
details pre{white-space:pre-wrap;overflow-wrap:anywhere}
.colophon{border-top:1px solid var(--line);padding:26px 0 60px;flex-wrap:wrap;gap:30px}
#licenses{font-size:13px;color:var(--muted);max-width:100%}
#licenses[open]{width:100%}
dialog{border:0;width:min(95vw,1640px,183dvh);max-width:none;max-height:96dvh;padding:0 clamp(16px,2vw,38px);background:var(--paper);color:var(--ink);overflow:auto}
dialog::backdrop{background:rgba(12,15,14,.84)}
.bar{min-height:86px;gap:20px;padding:15px 0}
.bar>div{margin-right:auto}
.bar .kicker{font-size:11px;color:var(--muted);letter-spacing:.025em;margin-bottom:6px}
.bar h2{font-size:clamp(22px,2vw,32px);letter-spacing:-.022em}
#dismiss{width:40px;height:40px;display:grid;place-items:center}
#dismiss svg{width:27px;height:27px}
.layout{display:grid;grid-template-columns:minmax(0,1fr) clamp(285px,23%,380px);align-items:stretch;gap:clamp(16px,1.7vw,36px)}
.deck{min-width:0}
#monitor{position:relative;color:#fff;background:#101311;--controls:54px}
#stage{position:relative;aspect-ratio:16/9;isolation:isolate}
#surface{display:grid;place-items:center;position:absolute;inset:0;width:100%;height:100%;text-align:center}
#layers video{pointer-events:none}
#retained{position:absolute;top:4%;left:50%;transform:translateX(-50%);background:rgba(9,11,10,.83);font-size:clamp(12px,1vw,17px);line-height:1.35;max-width:95%;width:max-content;padding:.35em .75em;text-align:center;pointer-events:none}
#monitor.feature #retained{top:11%}
#monitor:fullscreen{display:flex;flex-direction:column;justify-content:center;width:100%;height:100%;background:black}
#monitor:fullscreen #stage{aspect-ratio:auto;flex:1}
#caption{position:absolute;left:3%;right:3%;bottom:calc(var(--controls) + 4%);text-align:center;pointer-events:none;display:grid;justify-items:center;gap:5px}
#caption>span{padding:.24em .6em .31em;max-width:92%;line-height:1.32;font-size:clamp(16px,1.42vw,27px);font-weight:520;background:rgba(9,11,10,.83);text-wrap:balance;overflow-wrap:anywhere}
#monitor.feature #caption{position:static;min-height:3.9em;background:var(--ink);align-content:center;max-height:7em;overflow:auto}
#monitor.feature #caption>span{background:none;font-size:clamp(14px,1.05vw,19px)}
#error{position:absolute;left:0;bottom:0;padding:13px;background:var(--ink);max-width:100%}
#error:empty{display:none}
.controls{padding:0 13px;gap:8px;height:var(--controls)}
.controls button{width:38px;height:40px;display:grid;place-items:center;flex-shrink:0}
.controls :is(button,select):hover{color:#e8b89c}
.controls .timer{font-size:13px}
#scrub{flex:1 1 0;width:0;min-width:24px;margin-inline:6px;accent-color:#fff;height:20px}
#cc{padding:6px 3px;max-width:82px;background:var(--ink);border:1px solid #666;font-size:13px;border-radius:3px}
.angles{margin-top:16px;gap:7px;flex-wrap:wrap}
.angles>span{font-size:14px;color:var(--muted);margin-right:7px}
.below{font-size:13px}
.below>span{max-width:70%}
aside{display:flex;flex-direction:column;min-height:0;min-width:0;border-bottom:1px solid var(--line);contain:size}
#tabs{gap:19px;border-bottom:1px solid var(--line);height:42px}
#tabs button{font-size:15px;color:var(--muted);font-weight:540;height:100%;border-bottom:2px solid transparent}
#tabs button[aria-pressed=true]{color:var(--ink);border-color:var(--ink)}
#list{height:0;flex:1;overflow-y:auto;overscroll-behavior:contain;scrollbar-width:thin}
#list>button,.file{border-bottom:1px solid var(--line);width:100%;text-align:left;padding:14px 10px;font-weight:500;line-height:1.3;overflow-wrap:anywhere}
#list>button{display:grid;grid-template-columns:53px 1fr;align-items:baseline}
#list button:hover,.file:hover{background:#ecece5}
#list button[aria-current=true]{background:#e6e6dc;box-shadow:inset 2px 0 var(--ink)}
#list .timer{font-size:12px;color:var(--muted)}
#list small{margin-top:5px;display:block;color:var(--muted);font-size:12px;line-height:1.35}
#list .file{display:flex;justify-content:space-between;font-size:15px}
#list select{width:100%;background:transparent;border:0;padding:12px;color:var(--muted);font-size:14px}
#list p{font-size:14px;padding:15px;color:var(--muted)}
.shortcuts{font-size:13px;padding:22px 0 18px;color:var(--muted)}
@media(max-width:1050px){
 .wrap{width:91%}.mast{height:66px}.lead{gap:3%}.question{font-size:16px}.kicker,.index{font-size:11px}
 .layout{grid-template-columns:minmax(0,1fr) 260px}.controls{gap:3px;padding:0 9px}
 .angles button{padding:5px 10px}.bar{min-height:74px}.tag{font-size:13px}
 #records summary{grid-template-columns:6em 1fr 1fr 6em 22px}
}
@media(max-width:840px),(max-aspect-ratio:1/1){
 .lead{grid-template-columns:1fr;gap:29px}
 .copy{display:grid;grid-template-columns:1fr auto;align-items:baseline;gap:0 15px}
 #format,.question{grid-column:1/-1}h1,html[lang=zh-Hans] h1{font-size:clamp(55px,10vw,88px);margin:14px 0 5px}
 h1 br{display:none}.question{margin-top:12px;max-width:31em}
 .grid{grid-template-columns:repeat(2,minmax(0,1fr))}
 .heading{align-items:start;flex-direction:column;gap:10px;margin-bottom:24px}.heading p{text-align:left}
 .layout{grid-template-columns:minmax(0,1fr);gap:16px}#list{height:auto;max-height:max(185px,28dvh)}
 .shortcuts{display:none}dialog{padding-bottom:14px}aside{display:block;contain:none}
 #records summary{grid-template-columns:5em 1fr 6em 18px;gap:12px}.why{grid-column:2/5;grid-row:2}.why:empty{display:none}
 .result{padding-left:0}.controls .timer{font-size:12px}
}
@media(max-width:600px){
 .wrap{width:90%}nav{display:none}.mast{height:64px;gap:14px}.brand{font-size:17px;gap:7px}
 .langs{font-size:13px;gap:6px}.lead{padding:36px 0 48px;gap:24px}
 .copy{display:block}h1{font-size:13.7vw}html[lang=zh-Hans] h1{font-size:15vw}
 #translation,html[lang=zh-Hans] #translation{font-size:19px;margin-top:10px;letter-spacing:0}
 .question{font-size:16px;margin-top:18px}.legend{font-size:12px;gap:8px}
 .watch{gap:10px;font-size:16px;bottom:9%;left:5%;right:5%}.watch .play-icon{width:42px}#length{font-size:13px}
 .section{padding-top:24px}.heading p{font-size:15px}
 .grid,.grid:has(.card:nth-child(2):last-child){grid-template-columns:1fr;gap:33px}
 .index{margin:13px 0 6px}.title{font-size:24px}
 .audit,.context{font-size:13px}
 #records summary{grid-template-columns:4em 1fr auto 18px;gap:7px}.code{font-size:12px}
 #records summary .title{font-size:16px}.why{font-size:13px;grid-column:1/-1}.tag{font-size:12px;gap:5px}
 .filters{gap:5px}.filters button{font-size:13px;padding:5px 10px}
 .colophon{padding:20px 0 35px;gap:19px}.facts,.downloads{font-size:13px;gap:12px}
 dialog{width:100vw;max-height:100dvh;min-height:100dvh;padding:0 0 12px}
 .bar{padding:12px 4vw 12px 5vw;gap:10px;min-height:71px}.bar .kicker{font-size:10px}
 .bar h2{font-size:19px}#locale{font-size:13px;padding:5px 10px}#dismiss{width:29px}
 #monitor{--controls:47px}.controls button{width:30px}.controls svg{width:17px;height:17px}
 #scrub{margin-inline:3px}#cc{max-width:62px;font-size:12px}
 #caption>span{max-width:100%;font-size:14px}
 .angles,aside,.below{margin-inline:5vw}.angles>span{display:none}.angles{gap:5px}
 .angles button{font-size:13px;padding:5px 11px}.below{font-size:12px;gap:7px}
 #tabs{justify-content:space-between;gap:10px}#list>button{font-size:15px}
 #list{max-height:none;min-height:0;overflow:auto}
}
@media(max-width:600px) and (min-height:540px){
 dialog[open]{height:100dvh;display:flex;flex-direction:column}
 .bar,.deck,#tabs{flex-shrink:0}
 .layout{display:flex;flex-direction:column;min-height:0;flex:1}
 aside{display:flex;min-height:125px;flex:1}
}
@media(min-width:841px) and (max-height:845px){
 .bar{min-height:70px;padding:11px 0}
 .shortcuts{display:none}
 dialog{padding-bottom:15px;width:min(95vw,1600px,calc(225dvh - 540px))}
}
@media(max-width:370px){.brand{font-size:15px}.langs{font-size:12px}#duration{display:none}.legend{flex-wrap:wrap}}
@media(max-height:550px) and (orientation:landscape){
 dialog{padding:0 12px;width:100vw;max-height:100dvh}
 .layout{display:grid;grid-template-columns:minmax(0,1fr) min(33vw,260px);gap:13px}
 .bar{min-height:50px;padding:5px 0;gap:8px}.bar h2{font-size:17px}.bar>div{display:flex;align-items:center;gap:12px}
 .bar .kicker{margin:0;font-size:10px}
 .angles,aside,.below{margin:0}.below,.angles>span,.shortcuts{display:none}
 .angles{height:46px;gap:5px;flex-wrap:nowrap;overflow-x:auto}
 .angles button{font-size:12px;padding:5px 9px}
 #monitor{--controls:40px}#stage{height:calc(100dvh - 136px);width:auto;aspect-ratio:auto}
 #monitor.feature #stage{height:calc(100dvh - 150px)}
 #monitor.feature:has(#caption[hidden]) #stage{height:calc(100dvh - 90px)}
 #monitor.feature #caption{min-height:60px;max-height:60px;font-size:13px}
 #monitor.feature:fullscreen #stage{height:auto}
 aside{contain:size;display:flex}
 #list{max-height:none;min-height:0}#list>button{grid-template-columns:44px 1fr;font-size:14px;padding:9px 6px}
 .controls button{width:26px}#tabs{justify-content:space-between;gap:5px}
 #tabs button{font-size:clamp(12px,1.8vw,15px)}
}
@media(max-height:550px) and (orientation:landscape) and (max-width:510px){
 .layout{grid-template-columns:100%}aside{contain:none}#list{max-height:170px}
}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
"""

_SCRIPT = """
'use strict';
const $=id=>document.getElementById(id), lib=JSON.parse($('data').textContent);
const dict={
recordings:['Full recordings','完整回合'],archive:['Experiment log','实验记录'],
question:['What happens when the instruction changes while the robot is still holding an object?','人改口的那一刻，机器人手里还拿着东西。接下来怎么办？'],
choose:['Switch cameras or jump to a recorded event.','选择机位，或跳转到真实的执行事件。'],
chooseTimeline:['Jump to a recorded event or watch a complete run.','从真实事件跳转，或观看完整回合。'],
scope:['The log includes unsuccessful attempts. Experimental conditions vary across runs.','记录包含未成功的回合。各次实验的条件不尽相同。'],
verdictNote:['Each result combines physical and protocol checks for this interactive study. It does not grade answer quality or establish that an intervention caused recovery. See individual reports for evidence.','各回合按本研究的交互协议独立评分，综合结果包含物理任务和协议检查。它与原基准的计分条件有差异，未评定回答质量，也不能证明干预导致了恢复。具体证据见各回合报告。'],
passTask:['Task passed','任务通过'],failTask:['Task failed','任务未通过'],noTask:['Task unscored','任务未评分'],
protocol:['Interaction protocol','交互协议'],notChecked:['Unscored','未评分'],
save:['If this opens the file, use Save As to keep a copy.','若浏览器打开了文件，可用“另存为”保存副本。'],
licenses:['Font licenses','字体许可'],film:['Research film','研究短片'],featured:['Featured recording','回合选映'],
watch:['Watch film','观看主片'],watchDemo:['Watch recording','观看完整回合'],simulation:['Recorded in simulation','仿真实录'],
download:['Download MP4','下载 MP4'],ledger:['Download index','下载记录索引'],all:['All','全部'],
passed:['Passed','通过'],failed:['Failed','未通过'],unknown:['Unscored','未评分'],
physical:['Task checks','任务判据'],mechanism:['Runtime checks','运行机制'],native:['Native checks','原任务判据'],
report:['Score report','评分报告'],config:['Configuration','实验配置'],receipt:['File receipts','文件校验清单'],
timeline:['Event timeline','事件时间轴'],edition:['Edit manifest','剪辑清单'],filmData:['Film manifest','主片剪辑清单'],
angles:['Camera manifest','机位清单'],preview:['Silent preview','无声预览'],movie:['Video','视频'],poster:['Poster','海报'],
silent:['Silent film','无声主片'],en:['English · SRT','英文字幕 · SRT'],zh:['Chinese · SRT','中文字幕 · SRT'],
enVtt:['English · VTT','英文字幕 · VTT'],zhVtt:['Chinese · VTT','中文字幕 · VTT'],
'music-mixed':['Mixed score','混缩配乐'],
user:['User','用户'],robot:['Robot','机器人'],environment:['Environment','环境音'],mix:['Mix','混音'],music:['Score','配乐'],
l1:['From juice to milk','从橙汁到牛奶'],l2:['The original drawer','回到最初的抽屉'],
t1:['A pause in midair','停在半空的锅'],t2:['Passing the microphone','把麦克风交到另一只手'],
d1:['Sliding into place','推到轮廓里'],d2:['The first note again','再敲一次第一声'],
filmTitle:['Still Holding','还握着'],keys:['Space  ·  play or pause　　 ← / →  ·  seek 5 s　　 C  ·  subtitles　　 F  ·  full screen　　 Esc  ·  close',
'空格  ·  播放或暂停　　 ← / →  ·  跳转 5 秒　　 C  ·  字幕　　 F  ·  全屏　　 Esc  ·  关闭'],
events:['Events','事件'],dialogue:['Dialogue','对话'],files:['Files','文件'],chapters:['Chapters','章节'],
track:['Choose events','选择事件'],filter:['Highlights','关键事件'],motion:['Motion & contact','运动和接触'],
intent:['Input & planning','输入和规划'],supervision:['Oversight & recovery','监督和恢复'],
empty:['No entries in this view.','此视图无记录。'],step:['Step','控制步'],row:['Row','原始行号'],
dismiss:['Close player','关闭播放器'],audioOn:['Unmute','取消静音'],audioOff:['Mute','静音'],
full:['Full screen','全屏'],play:['Play','播放'],pause:['Pause','暂停'],seek:['Seek','跳转'],
subs:['Subtitles','字幕'],off:['CC off','字幕关'],camera:['Camera','机位'],edit:['Edit','剪辑版'],
wide:['Wide','全景'],close:['Close','近景'],side:['Side','侧面'],top:['Overhead','俯视'],front:['Front','正面'],
follow:['Follow','跟拍'],wrist:['Wrist','腕部'],head:['Head','头部'],fixed:['Fixed','固定'],
macro:['Detail','特写'],rim:['Low angle','低机位'],oblique:['Three-quarter','斜侧'],body:['Full body','全身'],
filmNote:['Both voices are synthesized. The simulators were silent. The film adds an original score and on-screen English translations. Optional captions are separate.','双方语音均为合成。仿真器无现场音，主片加入原创配乐及画内英文翻译，另有可选字幕。'],
sync:['Camera views share the same recording and audio.','各机位共享同一回合和声轨。'],
mediaError:['Playback unavailable. Try the MP4 download.','当前无法播放，可下载 MP4 查看。'],
grid:['Parallel recordings','多回合并列'],end:['Credits','片尾'],source:['Source','来源'],
onset:['Speech detected','检测到用户起音'],speech:['Input audio began','用户音频开始'],
asr_final:['ASR finalized','语音识别定稿'],final:['Intent took effect','意图生效'],
logged:['Log time','记录时间'],turn:['Turn','话轮'],retained:['Final simulation frame held','仿真已结束 · 画面停在末帧'],
arbitration:['Intent decision','意图仲裁'],dispatch:['Planning request','规划请求'],decision:['Plan decision','规划裁决'],
start:['Motion started','动作开始'],contact:['Contact update','接触更新'],interrupt:['Motion interrupted','动作中断'],
paused:['Paused','已暂停'],resumed:['Resumed','已恢复'],perturb:['External disturbance','外部扰动'],
anomaly_arbitration:['Concern escalated','异常提交仲裁'],voiced:['Robot voice began','机器人开始发声'],playback:['Playback record','播放记录'],
semantic_observation:['Semantic observation','语义观察'],review:['Review','复核'],reinspect:['Reinspection','重新检查'],
recapture:['New observation','重新观测'],recovery_request:['Replanning request','重新规划请求'],
repair_start:['Correction started','修正开始'],incident_end:['Incident closed','异常处理结束'],
execution_outcome:['Motion outcome','动作执行结果'],result_confirmed:['Planner confirmation','规划器确认'],
rejected:['Command rejected','指令被拒绝'],halt:['Stopped','已停止'],discarded:['Not applied','未采纳']
};
let lang=0, filter='all', playing=false, movie=null, current=null, pending=null, selected=0, pendingView=null;
let captions='en', explicitCC=false, tab='events', group='filter', track=[], lastRow=-1, lastText='';
const word=k=>Object.hasOwn(dict,k)?dict[k][lang]:String(k).replaceAll('_',' ');
const platforms={libero:'LIBERO',twin:'RoboTwin',dojo:'RoboDojo'};
const label=p=>Object.hasOwn(platforms,p)?platforms[p]:String(p);
const title=m=>m.id==='film'?word('filmTitle'):word(m.code);
const idtag=m=>m.id.toUpperCase();
const fmt=t=>Number.isFinite(t)?[Math.floor(t/60),Math.floor(t%60)].map(n=>String(n).padStart(2,'0')).join(':'):'–';
const feature=lib.film||lib.demos[0], picks=new Map(lib.demos.map(d=>[d.id,d]));
const reports=new Map(lib.records.map(row=>[row.id,row]));
function el(tag,cls,text){
 const n=document.createElement(tag);
 if(cls)n.className=cls;
 if(text!==undefined)n.textContent=text;
 return n;
}
function icon(name){
 const ns='http://www.w3.org/2000/svg',s=document.createElementNS(ns,'svg'),u=document.createElementNS(ns,'use');
 s.setAttribute('aria-hidden','true');u.setAttribute('href','#'+name);s.append(u);return s;
}
function link(n,url,text){
 // Some file:// browsers treat each local file as a separate origin and
 // ignore "download". Keep the screening open when a file is opened instead.
 n.href=url;n.download='';n.target='_blank';n.rel='noopener noreferrer';
 n.onclick=()=>{if(movie&&playing&&location.protocol==='file:'&&/[.](mp4|wav)$/.test(url))toggle()};
 n.title=word('save');n.replaceChildren(text,icon('download'));return n;
}
function button(text,callback,pressed){
 const n=el('button','',text);n.onclick=callback;
 if(pressed!==undefined)n.setAttribute('aria-pressed',String(pressed));return n;
}
function focusLabel(id,text){
 if($(id).title!==text){$(id).setAttribute('aria-label',text);$(id).title=text}
}
function verdict(value){
 const state=value===true?'passed':value===false?'failed':'unknown';
 return el('span','tag '+({passed:'pass',failed:'fail',unknown:'unknown'})[state],word(state));
}
function audit(row){
 const task=word(row?.task===true?'passTask':row?.task===false?'failTask':'noTask');
 const items=Object.values(row?.mechanism||{}).filter(v=>typeof v==='boolean');
 const checks=items.length?items.filter(Boolean).length+' / '+items.length:word('notChecked');
 return task+'   ·   '+word('protocol')+'  '+checks;
}
function budget(row){
 if(!row?.budget)return '';
 const [n,cap,within]=row.budget;
 if(lang)return n+' 步 · '+(within?'未超过':'超过')+'原基准 '+cap+' 步上限';
 return n+' steps · '+(within?'within':'over')+' the original '+cap+'-step limit';
}
function still(img,m){
 img.alt='';
 if(m.poster){img.src=m.poster;return}
 img.hidden=true;
 const v=el('video');v.preload='metadata';v.muted=true;v.playsInline=true;v.src=m.views[0][1]+'#t=0.05';
 img.parentElement.prepend(v);
}
function render(){
 document.documentElement.lang=lang?'zh-Hans':'en';
 document.querySelectorAll('[data-i]').forEach(n=>n.textContent=word(n.dataset.i));
 if(!lib.demos.some(m=>m.views.length>1))document.querySelector('[data-i="choose"]').textContent=word('chooseTimeline');
 document.querySelectorAll('[data-lang]').forEach(n=>n.setAttribute('aria-pressed',String(Boolean(lang)===(n.dataset.lang==='zh'))));
 if(lang)$('title').textContent='还握着';else $('title').replaceChildren('Still ',el('br'),'Holding');
 $('translation').textContent=lang?'Still Holding':'还握着';
 $('format').textContent=word(lib.film?'film':'featured');
 $('credit').textContent=lib.film?word('simulation')+'  ·  '+[...new Set(lib.demos.map(d=>label(d.platform)))].join(' / '):label(feature.platform)+'  /  '+idtag(feature)+'   ·   '+title(feature);
 $('watch').textContent=word(lib.film?'watch':'watchDemo');$('length').textContent=fmt(feature.duration);
 $('cover').onclick=()=>openFilm(feature);
 link($('primary'),feature.views[0][1],word('download'));
 $('grid').replaceChildren();
 for(const m of lib.demos){
   const card=button('',()=>openFilm(m));card.className='card';card.dataset.take=m.id;
   const thumb=el('span','thumb'),img=el('img'),play=el('span','play-icon');play.append(icon('play'));
   thumb.append(img,play,el('span','timer',fmt(m.duration)));still(img,m);
   const meta=el('span','index');meta.append(label(m.platform)+'   /   '+idtag(m),verdict(m.passed));
   card.append(thumb,meta,el('span','title',title(m)),el('span','audit',audit(reports.get(m.id))));
   const limit=budget(reports.get(m.id));
   if(limit)card.append(el('span','audit',limit));
   $('grid').append(card);
 }
 $('evidence').hidden=!lib.records.length;
 if(!lib.records.length)document.querySelector('a[href="#evidence"]').hidden=true;
 $('ledger').hidden=!lib.index;
 if(lib.index)link($('ledger'),lib.index,word('ledger'));
 renderLog();
 if(movie)renderPlayer();
}
function renderLog(){
 const filters=$('filters'),table=$('records');
 const opened=new Set([...table.querySelectorAll('details[open]')].map(n=>n.dataset.id));
 filters.replaceChildren();table.replaceChildren();
 for(const key of ['all',...new Set(lib.records.map(r=>r.platform))]){
   const b=button(key==='all'?word('all'):label(key),()=>{filter=key;renderLog();filters.querySelector('[aria-pressed=true]').focus()},filter===key);
   filters.append(b);
 }
 for(const row of lib.records){
   if(filter!=='all'&&row.platform!==filter)continue;
   const d=el('details'),summary=el('summary'),body=el('div','result');d.dataset.id=row.id;d.open=opened.has(row.id);
   const facts=el('div','facts'),links=el('div','downloads'),failed=[];
   facts.append(el('span','',audit(row)));
   if(row.budget)facts.append(el('span','',budget(row)));
   for(const key of ['physical','mechanism','native']){
     const checks=Object.entries(row[key]).filter(e=>typeof e[1]==='boolean');
     if(!checks.length)continue;
     const misses=checks.filter(e=>!e[1]).map(e=>e[0]);failed.push(...misses);
     if(key!=='mechanism')facts.append(el('span','',word(key)+'  '+(checks.length-misses.length)+' / '+checks.length));
   }
   if(row.started)facts.append(el('span','mono',row.started));
   if(row.receipt){
     const hash=el('span','mono','SHA-256  '+row.receipt.slice(0,12)+'…');
     hash.title=row.receipt;facts.append(hash);
   }
   const reason=row.reason||title(row);
   summary.append(el('span','code',idtag(row)),el('span','title',label(row.platform)),el('span','why',reason),verdict(row.passed),icon('expand'));
   if(failed.length)facts.append(el('span','why mono',failed.join('  ·  ')));
   const selected=picks.get(row.id);
   if(selected){const b=button(word('watchDemo'),()=>openFilm(selected));b.append(icon('play'));links.append(b)}
   for(const [k,url] of Object.entries(row.links))if(url)links.append(link(el('a'),url,word(k)));
   if(selected?.links.timeline)links.append(link(el('a'),selected.links.timeline,word('timeline')));
   body.append(facts,links);d.append(summary,body);table.append(d);
 }
}
function defaultCC(){
 // The feature already has permanent English dialogue in the picture.
 if(!explicitCC)captions=lang?'zh':movie?.id==='film'?'off':'en';
}
function changeLanguage(n){
 lang=n;defaultCC();render();
}
document.querySelectorAll('[data-lang]').forEach(n=>n.onclick=()=>changeLanguage(n.dataset.lang==='zh'?1:0));
$('locale').onclick=()=>changeLanguage(1-lang);
function renderPlayer(){
 const film=movie.id==='film';
 $('monitor').classList.toggle('feature',film);
 $('roll').textContent=film?'Skydive StreamRUA':label(movie.platform)+'   /   '+idtag(movie);
 $('now').textContent=title(movie);
 $('locale').textContent=lang?'EN':'中文';
 $('duration').textContent=fmt(movie.duration);
 $('scrub').max=movie.duration;
 for(const id of ['full','dismiss'])focusLabel(id,word(id));
 focusLabel('scrub',word('seek'));focusLabel('cc',word('subs'));
 $('cc').replaceChildren(new Option('EN','en'),new Option('中文','zh'),new Option(word('off'),'off'));
 $('cc').value=captions;$('cc').hidden=!movie.cues.length;
 $('note').textContent=film?word('filmNote'):budget(reports.get(movie.id))||word(movie.views.length>1?'sync':'simulation');
 $('tabs').replaceChildren();
 for(const id of ['events','dialogue','files']){
   const name=word(film&&id==='events'?'chapters':id);
   const b=button(name,()=>{tab=id;renderList();b.focus()});b.dataset.tab=id;
   $('tabs').append(b);
 }
 lastText='';angles();renderList();update();
}
function angles(){
 const box=$('cameras');box.replaceChildren();box.hidden=movie.views.length<2;
 box.append(el('span','',word('camera')));
 movie.views.forEach(([view,url],i)=>{
   const b=button(word(view),()=>switchView(i),i===(pendingView??selected));
   b.dataset.view=view;b.title=(i+1)+' · '+word(view);box.append(b);
 });
 link($('videoLink'),movie.views[selected][1],word('download'));
}
function markView(){
 document.querySelectorAll('#cameras button').forEach((b,i)=>{
   b.setAttribute('aria-pressed',String(i===(pendingView??selected)));
 });
}
const groups={
 filter:['onset','interrupt','paused','resumed','voiced','perturb','anomaly_arbitration','recovery_request','repair_start','result_confirmed','halt'],
 motion:['start','contact','interrupt','paused','resumed','execution_outcome','perturb','rejected'],
 intent:['speech','onset','asr_final','final','arbitration','dispatch','decision','voiced','playback'],
 supervision:['semantic_observation','review','reinspect','recapture','incident','anomaly_arbitration','recovery_request','repair_start','incident_end','result_confirmed']
};
function renderList(){
 document.querySelectorAll('#tabs button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.tab===tab)));
 const list=$('list');list.replaceChildren();track=[];lastRow=-1;
 function entry(at,text,detail,stamp=at){
   const b=button('',()=>seek(at));b.dataset.time=at;
   const info=el('span','',text);
   if(detail)info.append(el('small','',detail));
   b.append(el('span','timer',fmt(stamp)),info);list.append(b);track.push([at,b]);
 }
 if(tab==='files'){
   for(const [id,url] of Object.entries(movie.links)){
     if(url)list.append(link(el('a','file'),url,word(id==='film'?'filmData':id)));
   }
   for(const [view,url] of movie.views.slice(1))list.append(link(el('a','file'),url,word(view)+' · MP4'));
 }else if(tab==='dialogue'){
   for(const [at,end,role,en,zh] of movie.cues)entry(at,lang?zh:en,word(role));
 }else if(movie.id==='film'){
   for(const [at,key,start] of movie.events){
     const src=picks.get(key);
     entry(at,src?title(src):word(key),src?[label(src.platform),idtag(src),word('source')+' '+fmt(start)].join(' · '):'');
   }
 }else{
   const select=el('select');select.setAttribute('aria-label',word('track'));
   Object.keys(groups).forEach(k=>select.add(new Option(word(k),k)));
   select.value=group;select.onchange=()=>{group=select.value;renderList();list.querySelector('select').focus()};list.append(select);
   const first=movie.events.find(e=>e[1]==='start');
   for(const event of movie.events){
     const [at,kind,step,row,detail,discard,stamp,turn,logged]=event;
     if(!groups[group].includes(kind)&&!(group==='filter'&&event===first))continue;
     const parts=[(logged?word('logged')+' ':'')+stamp.toFixed(3)+' s',
       turn!=null?word('turn')+' '+turn:'',step!=null?word('step')+' '+step:'',
       row?word('row')+' '+row:'',detail,discard?word('discarded'):''];
     entry(at,word(kind),parts.filter(Boolean).join(' · '),stamp);
   }
 }
 if(!track.length&&tab!=='files')list.append(el('p','',word('empty')));
 list.scrollTop=0;update();
}
function symbol(id,key,text){
 if($(id).dataset.icon!==key){$(id).dataset.icon=key;$(id).replaceChildren(icon(key))}
 focusLabel(id,text);
}
function update(){
 if(!movie||!current)return;
 const t=current.currentTime;
 const held=movie.retained.filter(([a,b])=>t>=a&&(t<b||(b===movie.duration&&t>=b)));
 const suffix=movie.id==='film'?held.map(x=>x[2].toUpperCase()).join(' / '):'';
 const notice=held.length?[suffix,word('retained')].filter(Boolean).join('  ·  '):'';
 if($('retained').textContent!==notice){
   $('retained').hidden=!notice;$('retained').textContent=notice;
 }
 const clock=fmt(t),value=clock+' / '+fmt(movie.duration);
 if($('scrub').getAttribute('aria-valuetext')!==value){
   $('elapsed').textContent=clock;$('scrub').setAttribute('aria-valuetext',value);
 }
 $('scrub').value=t;
 const label=word(playing?'pause':'play');
 symbol('toggle',playing?'pause':'play',label);focusLabel('surface',label);
 symbol('audio',current.muted?'mute':'sound',word(current.muted?'audioOn':'audioOff'));
 const active=movie.cues.filter(([a,b])=>t>=a&&t<b);
 $('caption').hidden=captions==='off'||!movie.cues.length;
 const text=active.map(c=>word(c[2])+'  ·  '+c[captions==='zh'?4:3]);
 const fingerprint=JSON.stringify(text);
 if(lastText!==fingerprint){
   lastText=fingerprint;
   $('caption').replaceChildren(...text.map(s=>el('span','',s)));
 }
 let i=track.length-1;
 while(i>=0&&track[i][0]>t+0.0001)i--;
 if(i!==lastRow){
   if(lastRow>=0)track[lastRow][1].removeAttribute('aria-current');
   if(i>=0)track[i][1].setAttribute('aria-current','true');
   lastRow=i;
 }
}
function ticker(video){
 if(current!==video||video.paused||!video.requestVideoFrameCallback||video.framePending)return;
 video.framePending=true;
 video.requestVideoFrameCallback(()=>{
   video.framePending=false;
   if(current===video){update();ticker(video)}
 });
}
function dispose(video){
 if(!video)return;
 video.pause();video.removeAttribute('src');video.load();video.remove();
}
function cancelView(){
 const old=pending;pending=null;pendingView=null;dispose(old);
}
function requestPlay(){
 const video=current;
 video.play().catch(e=>{
   if(video!==current||pending||e.name==='AbortError')return;
   playing=false;if(e.name!=='NotAllowedError')$('error').textContent=word('mediaError');update();
 });
}
function toggle(){
 playing=!playing;
 if(!pending){if(playing)requestPlay();else current.pause()}
 update();
}
function seek(at){
 if(!current)return;
 const t=Math.min(movie.duration,Math.max(0,at));
 current.currentTime=t;
 if(pending)pending.currentTime=t;
 update();
}
function layer(index){
 const v=el('video');
 v.playsInline=true;v.preload='auto';v.disablePictureInPicture=true;v.disableRemotePlayback=true;
 v.addEventListener('playing',()=>{if(v===current&&!v.paused){playing=true;update();ticker(v)}});
 v.addEventListener('pause',()=>{if(v===current&&v.paused&&!pending){playing=false;update()}});
 v.addEventListener('ended',()=>{if(v===current&&!pending){playing=false;update()}});
 for(const type of ['seeked','timeupdate','loadedmetadata'])v.addEventListener(type,()=>{if(v===current)update()});
 v.addEventListener('error',()=>{
   if(v!==current&&v!==pending)return;
   $('error').textContent=word('mediaError');
   if(v===pending){cancelView();markView();if(playing)requestPlay()}
   else playing=false;
   update();
 });
 v.src=movie.views[index][1];$('layers').append(v);return v;
}
function switchView(index){
 if(!current||!movie.views[index]||index===pendingView)return;
 const focused=document.activeElement?.dataset?.view;
 cancelView();$('error').textContent='';
 if(index===selected){markView();if(playing)requestPlay();return}
 // Keep the current frame visible and its time authoritative until the
 // replacement has decoded that same position. Never play two audio tracks.
 current.pause();
 const next=layer(index);pending=next;pendingView=index;next.hidden=true;next.muted=true;
 markView();
 if(focused)$('cameras').querySelector('[aria-pressed=true]').focus({preventScroll:true});
 next.addEventListener('loadedmetadata',()=>{if(next===pending)next.currentTime=current.currentTime});
 function commit(){
   if(next!==pending||next.readyState<2||next.seeking)return;
   if(Math.abs(next.currentTime-current.currentTime)>1/movie.fps){
     if(current.currentTime>next.duration+1/movie.fps){next.dispatchEvent(new Event('error'));return}
     next.currentTime=current.currentTime;return;
   }
   const old=current;current=next;selected=index;pending=null;pendingView=null;
   next.muted=old.muted;next.volume=old.volume;next.hidden=false;dispose(old);
   link($('videoLink'),movie.views[index][1],word('download'));
   if(playing)requestPlay();update();
 }
 for(const type of ['seeked','canplay','loadeddata'])next.addEventListener(type,commit);
}
function openFilm(m){
 if(movie)return;
 movie=m;selected=0;group='filter';tab='events';playing=true;
 defaultCC();
 $('error').textContent='';
 current=layer(0);if(m.poster)current.poster=m.poster;
 renderPlayer();$('cinema').showModal();$('cinema').scrollTop=0;
 $('surface').focus({preventScroll:true});requestPlay();
}
$('cinema').addEventListener('close',()=>{
 cancelView();const previous=current;current=null;movie=null;playing=false;dispose(previous);track=[];
});
$('cinema').addEventListener('click',e=>{
 if(e.target!==$('cinema'))return;
 const rect=$('cinema').getBoundingClientRect();
 if(e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom)$('cinema').close();
});
$('dismiss').onclick=()=>$('cinema').close();
$('surface').onclick=$('toggle').onclick=toggle;
$('scrub').oninput=e=>seek(Number(e.target.value));
$('audio').onclick=()=>{current.muted=!current.muted;update()};
$('cc').onchange=e=>{captions=e.target.value;explicitCC=true;update()};
async function fullscreen(){
 try{
   if(document.fullscreenElement)await document.exitFullscreen();
   else if($('monitor').requestFullscreen)await $('monitor').requestFullscreen();
   else if(current.webkitEnterFullscreen)current.webkitEnterFullscreen();
 }catch(e){$('full').blur()}
}
$('full').onclick=fullscreen;
document.addEventListener('keydown',e=>{
 if(!movie||e.metaKey||e.altKey||e.ctrlKey||e.target.matches('input,select'))return;
 const k=e.key.toLowerCase();
 if(k===' '){
   if(e.target.matches('button,a')&&!['surface','toggle'].includes(e.target.id))return;
   toggle();
 }else if(k==='arrowleft'||k==='arrowright')seek(current.currentTime+(k==='arrowleft'?-1:1)*(e.shiftKey?1/movie.fps:5));
 else if(k==='m')$('audio').click();
 else if(k==='f')fullscreen();
 else if(k==='c'){
   captions={off:'en',en:'zh',zh:'off'}[captions];$('cc').value=captions;explicitCC=true;update();
 }else if(/^[1-9]$/.test(k))switchView(Number(k)-1);
 else return;
 e.preventDefault();
});
still($('cover').querySelector('img'),feature);
render();
"""
