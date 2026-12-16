"""CPU-only contract tests. Synthetic ticks below are fixtures, never reported as runs."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import re
import shutil
import struct
import threading

import pytest

from tools import bench_view as viewer

ORIGIN = 19_241_623_469_389_499  # Exercise subtraction before conversion to JS numbers.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNgYGD4DwABBAEA"
    "X+XDSwAAAABJRU5ErkJggg=="
)
CANARY = "sensitive-canary"


def box(kind, payload):
    return struct.pack(">I4s", len(payload) + 8, kind) + payload


# Only exercise the container and byte ranges. Actual playback uses real episode media.
VIDEO = box(b"ftyp", b"isom") + box(b"mdat", bytes(range(256)))


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def save_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def ns(ms):
    return ORIGIN + int(ms * 1_000_000)


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "episode-private-name"
    root.mkdir()
    instructions = {"A": "Lift the green cube.", "B": "Lift the red cube."}
    info = {
        "labels": ["A", "B"],
        "commands": ["APPROACH {id}", "GRASP {id}"],
        "hz": 20,
        "native": False,
        "disclosure": "Custom task port.",
        "assistance": "Scripted joint control.",
    }
    save(root / "environment.json", {"info": info, "instructions": instructions, "prompt": CANARY})
    save(root / "config.json", {"schema": 2, "source": {CANARY: "private"}})
    save(root / "model.json", {"model": "fast-rua-4b-sft", "path": str(root), "secret": CANARY})
    save(
        root / "summary.json",
        {
            "scene": "robodojo",
            "provider": "hf",
            "case": "switch",
            "native": False,
            "passed": False,
            "physical": {"passed": True, "hidden": CANARY},
            "timeline": [{"closer_ms": -1, "turn_ms": -1, "id": CANARY}],
            "error": CANARY,
        },
    )
    (root / "provider.log").write_text(CANARY)
    (root / "camera.mp4").write_bytes(VIDEO)
    ticks = []
    for i, (a, b) in enumerate(
        [
            (0.2, 0.3),
            (0.198, 0.3),
            (0.197, 0.3),
            (0.190, 0.3),
            (0.190, 0.3),
            (0.189, 0.29995),
            (0.180, 0.299),
            (0.181, 0.298),
            (0.182, 0.297),
            (0.19, 0.297),
        ]
    ):
        owner = 0 if i == 0 else 1 if i <= 4 else 2
        motion = [None, "APPROACH A", "APPROACH B"][owner]
        line = {4: "HOLD", 9: "GRASP B"}.get(i, motion)
        state = {
            "step": i,
            "eef": [i * 0.001, 0, 0],
            "distances": {"A": a, "B": b},
            "action": [CANARY],
            "subcommand": "MOVE A 250" if i == 1 else None,
        }
        ticks.append(
            {
                "frame": i,
                "state": state,
                "requested": min(i, 2),
                "owner": owner,
                "line": line,
                "begin": ns(10 + i * 10) if i else ns(-2),
                "end": ns(12 + i * 10) if i else ns(-1),
            }
        )
    save_rows(root / "steps.jsonl", ticks)
    events = []

    def request(version, step, owner, target, when):
        events.append(
            {
                "kind": "request",
                "version": version,
                "step": step,
                "owner": owner,
                "expected": target,
                "text": instructions[target],
                "source": "script",
                "received": ns(when),
            }
        )

    def call(seq, version, step, review, begin):
        q = root / f"q{seq:02d}"
        q.mkdir()
        header = {"seq": seq, "version": version, "step": step, "review": review}
        save(
            q / "input.json",
            {**header, "prompt": CANARY, "image_sha256": hashlib.sha256(PNG).hexdigest()},
        )
        (q / "input.png").write_bytes(PNG)
        events.append({"kind": "dispatch", **header})
        events.append(
            {"kind": "worker", "id": seq, "version": version, "event": "begin", "at": ns(begin)}
        )

    def answer(seq, version, step, target, start):
        base = {"kind": "worker", "id": seq, "version": version, "step": step}
        for i, text in enumerate(["AP", f"PROACH {target}\nGRASP {target}\nEND"]):
            events.append({**base, "event": "delta", "text": text, "received": ns(start + i)})
        events.append(
            {
                "kind": "line",
                "seq": seq,
                "version": version,
                "step": step,
                "received": ns(start + 1),
                "line": f"APPROACH {target}",
            }
        )
        events.append({**base, "event": "finish", "at": ns(start + 2), "turn": {"thread": CANARY}})

    request(1, 0, 0, "A", 0)
    call(1, 1, 0, False, 1)
    answer(1, 1, 0, "A", 5)
    call(2, 1, 1, True, 23)
    request(2, 1, 1, "B", 25)
    events.append({"kind": "discard", "version": 1, "seq": 2})
    call(3, 2, 1, False, 28)
    answer(3, 2, 4, "B", 56.125)
    save_rows(root / "events.jsonl", events)
    return root


def test_timing_uses_request_clock_and_applied_steps(run):
    data = viewer.episode(run, 1, {})
    first, edit = data["timeline"]
    assert not data["staged"] and "followup_step" not in edit
    assert first["review"]["discarded"] and first["turn_ms"] is None
    assert edit["selected"] == edit["expected"] == "B"
    assert edit["plan"]["raw"] == "APPROACH B\nGRASP B\nEND"
    assert (edit["requested_step"], edit["first_step"], edit["closer_step"], edit["turn_step"]) == (
        1,
        5,
        6,
        8,
    )
    assert (edit["first_delta_ms"], edit["first_line_ms"]) == (31.125, 32.125)
    assert (edit["control_ms"], edit["closer_ms"], edit["turn_ms"]) == (35, 47, 67)
    assert edit["moving_ticks_before_commit"] == 2
    assert data["steps"] == 9 and data["wall_motion_s"] == 0.082
    assert (data["continued"], data["holds"], data["stale_contact"]) == (2, 1, 0)
    assert data["spans"][1]["sub"] == "MOVE A 250"
    assert [(s["start"], s["end"], s["requested"], s["owner"]) for s in data["spans"][2:4]] == [
        (2, 3, 2, 1),
        (4, 4, 2, 1),
    ]
    assert data["native"] is False and data["implementation"] == "Custom task port."
    assert data["physical"] is True and data["passed"] is False


@pytest.fixture
def staged_run(run):
    save(run / "config.json", {"schema": 3, "staged": True})
    env = json.loads((run / "environment.json").read_bytes())
    env["info"]["commands"].append("LIFT {id}")
    save(run / "environment.json", env)
    events = [json.loads(row) for row in (run / "events.jsonl").read_text().splitlines()]
    for event in events:
        if event.get("event") == "delta":
            event["text"] = event["text"].replace("\nGRASP A", "").replace("\nGRASP B", "")
    q = run / "q04"
    q.mkdir()
    header = {"seq": 4, "version": 2, "step": 5, "review": True}
    save(q / "input.json", {**header, "image_sha256": hashlib.sha256(PNG).hexdigest()})
    (q / "input.png").write_bytes(PNG)
    worker = {"kind": "worker", "id": 4, "version": 2}
    events.extend(
        [
            {"kind": "dispatch", **header},
            {**worker, "event": "begin", "at": ns(71)},
            {**worker, "event": "delta", "text": "GRASP B\nLIFT B\nEND"},
            {
                "kind": "line",
                "seq": 4,
                "version": 2,
                "step": 7,
                "received": ns(85),
                "line": "GRASP B",
            },
            {**worker, "event": "finish", "at": ns(92)},
            {"kind": "check", "seq": 4, "version": 2, "agree": True},
        ]
    )
    save_rows(run / "events.jsonl", events)
    return run


def test_staged_followup_uses_its_own_image_job_and_motion_window(staged_run):
    data = viewer.episode(staged_run, 1, {}, exporting=True)
    first, edit = data["timeline"]
    assert data["staged"] and first["review"]["discarded"]
    assert first["followup_first_line_ms"] is None
    assert edit["selected"] == "B" and edit["plan"]["raw"] == "APPROACH B\nEND"
    assert edit["review"]["raw"] == "GRASP B\nLIFT B\nEND"
    assert edit["review"]["agree"] and edit["followup_step"] == edit["review"]["step"] == 5
    assert edit["first_line_ms"] == 32.125 and edit["followup_first_line_ms"] == 60
    assert edit["followup_line_step"] == 7 and edit["followup_finish_ms"] == 67
    # Tick 6 straddles the start of inference. Ticks 7 and 8 are both inside it.
    assert edit["followup_moving_ticks"] == 2
    assert data["spans"][-1]["line"] == "GRASP B"  # No synthetic lift step.


@pytest.mark.parametrize(
    ("staged", "text", "shown"),
    [
        (True, "CHECK B\nEND", False),
        (True, "APPROACH B\nEND", False),
        (True, "GRASP B\nLIF", True),
        (True, "GRASP B\n" + CANARY, False),
        (False, "CHECK B\nEND", True),
        (False, "GRASP B\nLIFT B\nEND", False),
    ],
)
def test_review_action_filter_depends_on_recorded_mode(staged_run, staged, text, shown):
    save(staged_run / "config.json", {"staged": staged})
    path = staged_run / "events.jsonl"
    events = [json.loads(row) for row in path.read_text().splitlines()]
    for event in events:
        if event.get("event") == "delta" and event["id"] == 4:
            event["text"] = text
        if event.get("event") == "delta" and event["id"] == 3:
            event["text"] = event["text"].replace("PROACH B", "PROACH B\nGRASP B")
    save_rows(path, events)
    data = viewer.episode(staged_run, 1, {}, exporting=True)
    edit = data["timeline"][1]
    assert edit["review"]["raw"] == (text if shown else None)
    assert edit["plan"]["raw"] == (None if staged else "APPROACH B\nGRASP B\nEND")


def test_strict_threshold_and_no_inferred_turn(run):
    ticks = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]
    for tick in ticks[4:]:
        tick["state"]["distances"]["B"] = 0
    ticks[4]["state"]["distances"]["B"] = 0.0001
    ticks[2]["state"]["eef"] = ticks[1]["state"]["eef"]
    assert viewer.movement(ticks, 2, "B", "A", {"begin": ns(28), "finish": ns(65)}) == (
        5,
        None,
        None,
        1,
    )
    assert viewer.movement(ticks, 3, "A", "A", {}) == (None, None, None, None)


def test_mismatched_and_missing_results_stay_visible(run):
    rows = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    edit = next(r for r in rows if r["kind"] == "request" and r["version"] == 2)
    edit["expected"] = "A"
    save_rows(run / "events.jsonl", rows)
    data = viewer.episode(run, 1, {})
    assert data["timeline"][1]["selected"] != data["timeline"][1]["expected"]
    assert data["stream"] is None and data["milk"] is None
    # A request can be superseded without ever taking control.
    save_rows(
        run / "steps.jsonl",
        [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()[:5]],
    )
    data = viewer.episode(run, 1, {})
    second = data["timeline"][1]
    assert second["control_ms"] is second["turn_ms"] is second["closer_ms"] is None


def test_export_is_explicit_minimal_and_read_only(run, tmp_path):
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    events[0].update(source="stdin", text="Personal operator note.")
    events[3]["text"] = "</script>" + CANARY
    save_rows(run / "events.jsonl", events)
    originals = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    destination = tmp_path / "gallery"
    viewer.export_gallery([run], destination)
    names = {p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()}
    assert names == {
        "index.html",
        "fonts.css",
        "media/01/camera.mp4",
        "media/01/plan-1.png",
        "media/01/review-1.png",
        "media/01/plan-2.png",
    }
    html = (destination / "index.html").read_text()
    first, second = payload(html)[0]["timeline"]
    assert first["text"] is None and first["plan"]["raw"] is None
    assert second["text"] == "Lift the red cube."
    assert "Personal operator note." not in html
    assert "fast-rua-4b-sft" in html.lower()
    for word in [
        CANARY,
        run.name,
        str(tmp_path),
        "provider.log",
        "image_sha256",
        "events.jsonl",
        "thread",
        "<!--EPISODES-->",
    ]:
        assert word not in html
    assert (destination / "media/01/camera.mp4").read_bytes() == VIDEO
    assert (destination / "media/01/plan-2.png").read_bytes() == PNG
    for path in [destination, run / "new", run / "q01" / "new"]:
        with pytest.raises(ValueError):
            viewer.export_gallery([run], path)
    assert originals == {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}


def test_viewer_template_passes_release_link_check():
    from tools.check_release import check_links

    check_links(viewer.TEMPLATE, viewer.TEMPLATE.read_text(encoding="utf-8"))


def payload(html):
    return json.loads(
        html.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
    )


def embedded(url, mime):
    header, content = url.split(",", 1)
    assert header == f"data:{mime};base64"
    return base64.b64decode(content, validate=True)


def test_single_file_contains_only_selected_safe_media(run, tmp_path):
    second = shutil.copytree(run, tmp_path / "second")
    save(second / "model.json", {"model": "27b-rl"})
    other = VIDEO + box(b"mdat", b"other frames")
    (second / "camera.mp4").write_bytes(other + box(b"udta", CANARY.encode()))
    dest = tmp_path / "local" / "回放.html"
    viewer.main([str(second), str(run), "--single-file", str(dest)])
    assert list(dest.parent.iterdir()) == [dest]
    html = dest.read_text(encoding="utf-8")
    assert all(x not in html for x in (str(tmp_path), run.name, "fonts.css", "media/01/", CANARY))
    assert 'rel="stylesheet"' not in html
    assert viewer.fonts().decode() in html
    episodes = payload(html)
    assert [e["model"] for e in episodes] == ["Fast-RUA-27B-RL", "Fast-RUA-4B-SFT"]
    first_video = embedded(episodes[0]["video"], "video/mp4")
    assert first_video.startswith(other) and CANARY.encode() not in first_video
    assert embedded(episodes[1]["video"], "video/mp4") == VIDEO
    for ep in episodes:
        calls = [r[k] for r in ep["timeline"] for k in ("plan", "review") if r[k]]
        assert len(calls) == 3
        assert all(embedded(c["src"], "image/png") == PNG for c in calls)


@pytest.mark.parametrize("single_file", [False, True])
def test_csp_matches_only_trusted_blocks(run, single_file):
    html = viewer.gallery([run], single_file=single_file)["index.html"].decode()
    policy = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', html)[1]
    directives = {key: values for key, *values in (d.split() for d in policy.split(";"))}
    for name in ("default-src", "base-uri", "form-action", "connect-src"):
        assert directives[name] == ["'none'"]
    assert directives["font-src"] == ["data:"]
    assert directives["media-src"] == (["blob:"] if single_file else ["'self'"])
    assert directives["img-src"] == (["data:"] if single_file else ["'self'", "data:"])
    for tag in ("script", "style"):
        blocks = re.findall(f"<{tag}>(.*?)</{tag}>", html, re.DOTALL)
        assert len(blocks) == (2 if single_file and tag == "style" else 1)
        sources = [
            "'sha256-" + base64.b64encode(hashlib.sha256(block.encode()).digest()).decode() + "'"
            for block in blocks
        ]
        if tag == "style" and not single_file:
            sources.append("'self'")
        assert directives[tag + "-src"] == sources


@pytest.mark.parametrize("single_file", [False, True])
def test_only_known_web_instructions_leave_preview(run, single_file):
    rows = [json.loads(row) for row in (run / "events.jsonl").read_text().splitlines()]
    first, edit = [row for row in rows if row["kind"] == "request"]
    first.update(source="web", expected=None)
    edit.update(source="web", text="别拿绿色了，改为拿起红色方块。", expected=None)
    save_rows(run / "events.jsonl", rows)
    html = viewer.gallery([run], exporting=True, single_file=single_file)["index.html"].decode()
    a, b = payload(html)[0]["timeline"]
    assert a["text"] == first["text"] and a["translation"] == "抬起绿色方块。"
    assert b["text"] == edit["text"] and "red cube" in b["translation"]
    assert b["expected"] is None and b["selected"] == "B"
    assert "别拿洗发水瓶了" not in html
    edit["text"] += " Personal note."
    save_rows(run / "events.jsonl", rows)
    assert viewer.episode(run, 1, {})["timeline"][1]["text"] == edit["text"]
    html = viewer.gallery([run], exporting=True, single_file=single_file)["index.html"].decode()
    redacted = payload(html)[0]["timeline"][1]
    assert all(redacted[k] is None for k in ("text", "subject", "translation"))
    assert "Personal note" not in html


def test_single_file_refuses_unsafe_output_and_invalid_input(run, tmp_path):
    existing = tmp_path / "existing.html"
    existing.write_bytes(b"unchanged")
    link = tmp_path / "link.html"
    link.symlink_to(tmp_path / "outside.html")
    other = tmp_path / "other"
    other.mkdir()
    save(other / "summary.json", {})
    for path in (
        existing,
        link,
        run / "q01" / "out.html",
        other / "out.html",
        tmp_path / "bad.txt",
    ):
        with pytest.raises(ValueError):
            viewer.export_gallery([run], path, single_file=True)
    assert existing.read_bytes() == b"unchanged"
    assert not link.exists() and not (other / "out.html").exists()
    dest = tmp_path / "invalid.html"
    (run / "camera.mp4").write_bytes(b"invalid")
    with pytest.raises(ValueError):
        viewer.export_gallery([run], dest, single_file=True)
    assert not dest.exists()


@pytest.mark.parametrize("conflict", [("--export", "new-dir"), ("--port", "0")])
def test_single_file_is_exclusive(run, conflict, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as caught:
        viewer.main([str(run), "--single-file", "new.html", *conflict])
    assert caught.value.code == 2
    assert not (tmp_path / "new.html").exists()


def test_discarded_prefix_never_becomes_a_selection(run):
    rows = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    # Interrupt the plan after the first delta but before a valid action line.
    rows = rows[
        : next(
            i for i, row in enumerate(rows) if row.get("id") == 3 and row.get("event") == "delta"
        )
        + 1
    ]
    rows.append({"kind": "discard", "seq": 3, "version": 2})
    save_rows(run / "events.jsonl", rows)
    save_rows(
        run / "steps.jsonl",
        [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()[:5]],
    )
    second = viewer.episode(run, 1, {})["timeline"][1]
    assert second["first_delta_ms"] == 31.125 and second["first_line_ms"] is None
    assert second["plan"]["discarded"] and second["plan"]["raw"] == "AP"
    assert (
        second["selected"] is second["control_ms"] is second["moving_ticks_before_commit"] is None
    )


def test_no_container_comments_in_gallery():
    tag = box(b"udta", CANARY.encode())
    movie = viewer.safe_video(VIDEO + box(b"moov", tag))
    assert len(movie) == len(VIDEO) + 8 + len(tag)
    assert movie.startswith(VIDEO) and CANARY.encode() not in movie
    comment = box(b"tEXt", CANARY.encode())
    comment = struct.pack(">I", len(CANARY)) + comment[4:] + bytes(4)
    assert viewer.safe_image(PNG[:8] + comment + PNG[8:]) == PNG
    with pytest.raises(ValueError):
        viewer.safe_video(VIDEO[:-1])
    with pytest.raises(ValueError):
        viewer.safe_image(PNG[:-5])


@pytest.mark.parametrize("item", ["q02", "camera.mp4", "events.jsonl", "q01/input.png"])
def test_symlink_and_digest_checks(run, tmp_path, item):
    path = run / item
    other = tmp_path / "other"
    path.rename(other)
    path.symlink_to(other)
    with pytest.raises(ValueError, match="unsafe"):
        viewer.gallery([run])
    path.unlink()
    other.rename(path)
    save(run / "hashes.json", {"summary.json": "not-the-recorded-hash"})
    with pytest.raises(ValueError, match="Digest mismatch"):
        viewer.gallery([run])


def test_discontinuous_input_is_rejected(run):
    (run / "q01" / "input.png").write_bytes(PNG + b"extra")
    with pytest.raises(ValueError, match="Input mismatch"):
        viewer.gallery([run])
    (run / "q01" / "input.png").write_bytes(PNG)
    steps = (run / "steps.jsonl").read_text().splitlines()
    (run / "steps.jsonl").write_text("\n".join(steps[:3] + steps[4:]))
    with pytest.raises(ValueError, match="Discontinuous"):
        viewer.gallery([run])


@pytest.fixture
def fetch(run):
    with viewer.server(viewer.gallery([run])) as server:
        assert server.server_address[0] == "127.0.0.1"
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()

        def request(path, method="GET", **headers):
            conn = http.client.HTTPConnection(*server.server_address, timeout=3)
            try:
                conn.request(method, path, headers=headers)
                resp = conn.getresponse()
                return resp.status, resp.headers, resp.read()
            finally:
                conn.close()

        try:
            yield request
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_http_allowlist(fetch):
    status, headers, html = fetch("/?lang=en")
    assert status == 200 and headers.get_content_type() == "text/html"
    assert b"fonts.css" in html and CANARY.encode() not in html
    assert fetch("/fonts.css")[0] == 200
    assert fetch("/media/01/plan-2.png")[2] == PNG
    for path in [
        "/events.jsonl",
        "/config.json",
        "/q01/input.json",
        "/provider.log",
        "/media/",
        "/../index.html",
        "/%2e%2e/summary.json",
        "/media/01/../../index.html",
        "/media/02/camera.mp4",
        "/media/01/camera.mp4%00",
        "/tools/bench_view.py",
    ]:
        assert fetch(path)[0] == 404
    assert fetch("/", Host="outside.invalid")[0] == 403
    assert fetch("/", method="POST")[0] == 501


def test_http_video_range_and_head(fetch):
    path = "/media/01/camera.mp4"
    total = len(VIDEO)
    status, headers, data = fetch(path, method="HEAD")
    assert status == 200 and headers["Content-Length"] == str(total) and not data
    assert headers["Accept-Ranges"] == "bytes" and headers["Content-Type"] == "video/mp4"
    for interval, first, stop in [
        ("0-0", 0, 1),
        ("2-10", 2, 11),
        ("-10", total - 10, total),
        ("120-", 120, total),
        ("8-9999", 8, total),
        ("-9999", 0, total),
    ]:
        status, headers, data = fetch(path, Range="bytes=" + interval)
        assert status == 206 and headers["Content-Range"] == f"bytes {first}-{stop - 1}/{total}"
        assert int(headers["Content-Length"]) == len(data)
        assert data == VIDEO[first:stop]
    for interval in ["-0", "-", "2-1", "999-", "a-b", "1-3,6-8"]:
        status, headers, data = fetch(path, Range="bytes=" + interval)
        assert status == 416 and headers["Content-Range"] == f"bytes */{total}" and not data


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("4b", "Fast-RUA-4B-SFT"),
        ("9B", "Fast-RUA-9B-SFT"),
        ("35b", "Fast-RUA-Qwen4-35B-A3B-SFT"),
        ("27b-rl", "Fast-RUA-27B-RL"),
        ("27b-sft", "Fast-RUA-27B-SFT"),
        ("27b-real", "Fast-RUA-27B-Real"),
        ("qwen3.5-2b", "Qwen3.5-2B"),
        ("internvl3_5-2b-hf", "InternVL3_5-2B-HF"),
        ("internvl3.5-2b", "InternVL3_5-2B-HF"),
        ("Qwen3-VL-2B", "Qwen3-VL-2B-Instruct"),
        ("27b", "Fast-RUA-27B"),
        ("smolvlm-500m", "SmolVLM-500M-Instruct"),
        ("qwen-0.8b", "Qwen3.5-0.8B"),
        ("qwen3.5-0.8b", "Qwen3.5-0.8B"),
        ("astra", "GPT-6.3 Astra"),
    ],
)
def test_public_names_from_summary_alone(alias, expected):
    assert viewer.model_name(alias) == expected
    assert viewer.model_name(expected) == expected
    assert viewer.recorded_model({}, {"model": alias}, {}) == expected
    assert viewer.recorded_model({}, {"model_name": alias}, {}) == expected


def test_public_names_match_bench_manifests():
    manifests = viewer.DOCS.parent / "streamrua" / "bench" / "manifests"
    for path in manifests.glob("*.json"):
        metadata = json.loads(path.read_bytes())
        expected = metadata["huggingface"].split("/")[-1]
        assert viewer.model_name(path.stem) == expected
        for registry in ("huggingface", "modelscope"):
            assert viewer.model_name(metadata[registry]) == expected


def test_model_metadata_fallback_and_privacy(run):
    assert viewer.recorded_model({"model": "27b"}, {"model": "27b-sft"}, {}) == "Fast-RUA-27B-SFT"
    for value in (
        None,
        "private/35b",
        "../Fast-RUA-27B-SFT",
        "Qwen/qwen3-vl-2b?key=1",
        "OpenGVLab/InternVL3_5-2B-HF/extra",
        CANARY,
        "private model",
    ):
        assert viewer.model_name(value) is None
    save(run / "model.json", {"model": str(run / "4b"), "path": CANARY})
    save(run / "summary.json", {"model": "internvl3.5-2b"})
    data = viewer.episode(run, 1, {}, exporting=True)
    assert data["model"] == "InternVL3_5-2B-HF"
    assert CANARY not in json.dumps(data)


def test_native_robodojo_metadata_and_label_swap(run):
    env = json.loads((run / "environment.json").read_bytes())
    # A copied port disclosure must not override native Isaac evidence.
    env["info"].update(native=True, backend="RoboDojo / Isaac Sim 5.1", task="general_pickup")
    save(run / "environment.json", env)
    save(run / "config.json", {"schema": 2, "swap_labels": True})
    data = viewer.episode(run, 1, {}, exporting=True)
    assert data["scene"] == "RoboDojo" and data["native"] is True
    assert data["backend"] == "RoboDojo / Isaac Sim 5.1"
    assert data["swap_labels"] and data["implementation"] is None
    assert "port" not in data["task"]
    assert data["assistance"] == "Scripted joint control."


@pytest.mark.parametrize("reward_rebound", [True, False])
def test_native_robodojo_isaac_recording(run, reward_rebound):
    backend = "RoboDojo / Isaac Sim 5.1 (PhysX CPU, RTX camera)"
    env = json.loads((run / "environment.json").read_bytes())
    env["info"].update(native=True, backend=backend, disclosure="Native early termination.")
    save(run / "environment.json", env)
    save(
        run / "summary.json",
        {
            "native": True,
            "physical": {
                "native_success": True,
                "reward_rebound": reward_rebound,
                "reward_target": CANARY,
                "benchmark_score": False,
            },
        },
    )
    data = viewer.episode(run, 1, {}, exporting=True)
    assert data["scene"] == "RoboDojo" and data["native"] is True
    assert data["implementation"] == "Native early termination."
    assert data["backend"] == backend
    assert data["native_success"] and data["reward_rebound"] is reward_rebound
    assert CANARY not in json.dumps(data)


def test_backend_is_not_inferred_from_scene():
    port = {"backend": "MuJoCo CPU / OSMesa (RoboDojo task port)", "native": False}
    scope = viewer.environment_scope(port, {}, "robodojo")
    assert scope["native"] is False and scope["backend"] == "MuJoCo CPU / OSMesa"
    unknown = viewer.environment_scope({}, {}, "robodojo")
    assert unknown["native"] is None and unknown["backend"] is None
    native = viewer.environment_scope(
        {"backend": "RoboDojo / Isaac Sim 5.1"}, {"native": True}, "robodojo"
    )
    assert native["native"] and native["backend"] == "RoboDojo / Isaac Sim 5.1"
    private = viewer.environment_scope(
        {"backend": "private/Isaac Sim 5.1", "native": True}, {}, "robodojo"
    )
    assert private["native"] and private["backend"] is None


def test_cancelled_before_begin_has_no_moving_steps():
    steps = [{"owner": 0}, {"owner": 1, "line": "APPROACH A", "begin": ns(5), "end": ns(7)}]
    assert viewer.movement(steps, 2, None, "A", {"finish": ns(20)}) == (None, None, None, 0)
    assert viewer.movement(steps, 2, None, "A", {}) == (None, None, None, None)
