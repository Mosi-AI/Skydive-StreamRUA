"""Independent, CPU-only integrity checks. Mutate copies, never source records."""

import csv
import gzip
import json

import pytest

from tools import check_release as release
from tools.check_pairs import check_trace, ranks, schedule


@pytest.mark.parametrize(
    "pairs,voice", [(False, False), (True, False), (False, True), (True, True)]
)
def test_release_reports_both_required_gates(monkeypatch, pairs, voice):
    def gate(passed, name):
        def check(folder, *, strict):
            if strict and not passed:
                raise ValueError(name)
            return dict(validated=True)

        return check

    monkeypatch.setattr(release, "audit", gate(pairs, "schedule"))
    monkeypatch.setattr(release, "audit_browser", gate(voice, "presentation"))
    report = release.acceptance()
    assert report["comparisons"]["validated"] and report["browser"]["validated"]
    assert report["acceptance"]["passed"] is (pairs and voice)
    problems = report["acceptance"]["problems"]
    assert ("browser" in problems) is not voice
    assert ("comparisons" in problems) is not pairs


def test_malformed_release_record_always_fails(monkeypatch):
    def invalid(folder, *, strict):
        raise ValueError("wrong timestamps")

    monkeypatch.setattr(release, "audit", invalid)
    with pytest.raises(ValueError, match="wrong timestamps"):
        release.acceptance()


def test_missing_turn_consumes_a_rank():
    assert ranks([1.0] * 18 + [float("inf")] * 2)["p95"] == "inf"
    assert ranks(range(1, 21)) == dict(n=20, p50=10, p95=19, max=20)
    assert ranks([])["n"] == 0
    assert len(set(schedule())) == 160


def test_gallery_references_the_recorded_runs():
    summary = release.evidence()
    assert summary["traces"] == 19
    assert summary["inference"] == dict(visual=49, motion=45, tokens=3689)
    assert summary["late"] == dict(starts=8, untriggered=1, passed=7, requests=15)
    assert summary["runs"]["fail"] >= 2


@pytest.mark.parametrize(
    "field", ["clock", "grip", "previous", "miss", "version", "old", "token", "stalls"]
)
def test_late_edits_are_bound_to_the_held_carton_and_measured_steps(field):
    study = release.read("probes/late.json")
    t = study["trials"][2]
    first, new = t["requests"]
    # The held carton changes candidate index as it crosses the other carton in X.
    assert first["prediction"]["selected"] == "1" and new["query"]["held"] == 2
    if field == "clock":
        t["switch"] -= 1
    elif field == "grip":
        new["held"] = "orange_juice_1"
    elif field == "previous":
        new["query"]["previous"] = ""
    elif field == "version":
        new["query"]["seq"] = 1
    elif field == "old":
        first["proposals"].reverse()
    elif field == "token":
        new["prediction"]["generated_ids"].pop()
    elif field == "stalls":
        t["stalls"].append(t["switch"] - 1)
    else:
        next(r for r in study["trials"] if r.get("error") == "untriggered")[
            "passed"
        ] = True
    with pytest.raises(ValueError):
        release.late_check(study, study["weights_sha256"])


def test_held_example_uses_the_frame_at_the_measured_pose():
    sample = release.read("probes/late.json")["trials"][0]
    sample["requests"][1]["rgb_sha256"][0] = "f" * 64
    with pytest.raises(ValueError, match="Wrong held frame"):
        release.late_frames(sample)


@pytest.mark.parametrize("field", ["timestamp", "step", "state", "film", "duration"])
def test_camera_change_cannot_relabel_a_different_simulation_step(field):
    stage = release.embedded("stage.js", "STAGE")["D05"]
    path = release.DATA / "traces/D05.json.gz"
    trace = json.loads(gzip.decompress(path.read_bytes()))
    if field == "timestamp":
        stage["samples"][17][0] -= 1
    elif field == "step":
        stage["samples"][17][1] += 1
    elif field == "state":
        trace["steps"][187]["state_sha256"] = trace["steps"][186]["state_sha256"]
    elif field == "film":
        stage["video_sha256"] = release.sha(release.MEDIA / "D05.mp4")
    else:
        stage["frames"] += 1
    with pytest.raises(ValueError, match="Camera alignment"):
        release.stage_check("D05", stage, trace, release.sha(path))


def test_bad_stock_tokens_rejected():
    d = release.read("decisions.json")
    c = d["episodes"]["D05"]["commands"][1]
    c["program"]["tokens"] += 1
    with pytest.raises(ValueError):
        release.stock_check(d)


@pytest.mark.parametrize(
    "field", ["rgb", "ids", "text", "clock", "seed", "pose", "lift"]
)
def test_layout_records_bind_the_input_pair_to_the_film(field):
    study = release.read("layouts.json")
    sample = study["trials"][1]
    if field == "rgb":
        sample["rgb_sha256"][2] = sample["rgb_sha256"][1]
    elif field == "ids":
        sample["prediction"]["generated_ids"][0] = 34
    elif field == "text":
        sample["prediction"]["text"] += "\nC"
    elif field == "clock":
        study["media"][sample["trajectory_sha256"]]["starts"][0] = 12
    elif field == "seed":
        sample["seed"] += 1
    elif field == "pose":
        sample["query"]["measurements"]["cartons"][0]["center"][1] += 1
    elif field == "lift":
        sample["held_steps"] = 0
    with pytest.raises(ValueError):
        release.layout_check(study, study["weights_sha256"])


@pytest.mark.parametrize(
    "field", ["clock", "size", "order", "summary", "profile", "type"]
)
def test_layout_measurements_match_the_same_trial(field):
    from tools.layouts import check_timing

    data = release.read("layouts35.json")
    clocks = data["cpu_times"]
    rows = clocks["rows"]
    check_timing(data)
    if field == "clock":
        rows[0]["visual_ns"] = rows[0]["forward_ns"] - 1
    elif field == "size":
        rows.pop()
    elif field == "order":
        rows[2], rows[3] = rows[3], rows[2]
    elif field == "summary":
        clocks["summary"]["generation_ms"]["p50"] = 0
    elif field == "profile":
        data["cpu_times"] = release.read("layouts9.json")["cpu_times"]
    else:
        rows[0]["generation_ns"] = True
    with pytest.raises(ValueError):
        check_timing(data)


def test_unreviewed_media_rejected():
    assert not release.reviewed_binary(release.ROOT / "assets/extra.wav")
    assert not release.reviewed_binary(release.DOCS / "interview.mp4")
    assert not release.reviewed_binary(release.DATA / "inputs/screenshot.png")
    assert release.reviewed_binary(release.DATA / "traces/D05.json.gz")


@pytest.mark.parametrize("prefix", ["ghp_", "github_pat_", "hf_", "sk-proj-"])
def test_unrecognized_credentials_are_not_needed(prefix):
    assert release.PRIVATE.search(prefix + "a" * 32)
    assert not release.PRIVATE.search("weights_sha256=" + "a" * 64)


@pytest.fixture(scope="module")
def comparison():
    data = release.DATA
    with (data / "trials.csv").open(newline="") as f:
        trials = list(csv.DictReader(f))
    sample = json.loads(gzip.decompress((data / "intervals.json.gz").read_bytes()))
    return {
        r["run"]: (r, sample["runs"][r["run"]], v)
        for r, v in zip(trials, release.read("results.json")["timelines"], strict=True)
    }


@pytest.mark.parametrize(
    "key", ["01-D10-stream-4", "02-D08-stream-1", "01-D10-serial-1"]
)
def test_checkpoints_in_clock_record(comparison, key):
    row, trace, view = comparison[key]
    window, full = check_trace(row, trace, view)
    assert max(window) <= max(full)


@pytest.mark.parametrize(
    "field", ["grip", "target", "timestamp", "owner", "old_plan", "chart", "turn"]
)
def test_tampering_is_detected(comparison, field):
    import copy

    row, trace, view = copy.deepcopy(comparison["01-D10-stream-4"])
    r = trace["controls"][int(row["commit_step"]) - 13]
    if field == "grip":
        r[-1] *= -1
    elif field == "target":
        r[-2][0] += 0.002
    elif field == "timestamp":
        r[0] -= 20_000_000
    elif field == "owner":
        r[2] = 1
    elif field == "old_plan":
        r[3] = trace["controls"][0][3]
    elif field == "chart":
        view["controls"].pop()
    else:
        row["turn_step"] = str(int(row["turn_step"]) + 1)
    with pytest.raises(ValueError):
        check_trace(row, trace, view)


def test_input_perturbations_and_generated_commands():
    from tools.attribution import measurements, compare

    observations = release.read("probes/attribution.json")["rows"]
    recordings = release.read("decisions.json")["episodes"]
    for row in observations[:6]:
        c = recordings[row["case"]]["commands"][row["version"] - 1]
        scene, a, b = c["rgb_sha256"]
        assert row["rgb_sha256"] == [scene, *([b, a] if row["reverse"] else [a, b])]
        assert row["same_physical_choice"] and row["raw"] == row["selected"]
        assert int(row["selected"]) == (
            3 - int(c["selected"]) if row["reverse"] else int(c["selected"])
        )
    sample = recordings["D05"]["commands"][1]
    reference = sample["program"]["text"]
    for row, (key, scene) in zip(
        observations[6:], measurements(sample["measurements"]), strict=True
    ):
        assert row["variant"] == key
        assert row["measurements"] == scene
        assert row["parsed"] and row["same_except_xy"]
        assert compare(reference, row["text"], scene)["same_except_xy"]
        assert not compare(reference, row["text"].replace("O", "C"), scene)[
            "same_except_xy"
        ]
        assert not compare(reference, row["text"].replace("98", "97"), scene)[
            "same_except_xy"
        ]
        assert not compare(reference, row["text"] + "\nmove", scene)["parsed"]
        assert compare(reference, reference, scene)["same_except_xy"] == (
            key == "recorded"
        )


def test_tables_follow_published_data():
    from tools.tables import refresh

    refresh()


def test_fast_rua_program_ownership_and_resume():
    from tools.origin import verify

    assert verify() == dict(
        episodes=19,
        model_steps=6648,
        resumed_steps=257,
        pause=203,
        ask=36,
        lines=401,
        used_lines=214,
        tokens=3689,
    )
    before, after = (verify("D01", step) for step in (55, 56))
    assert before["requested"] == after["requested"] == 2
    assert before["active"] == before["source"]["version"] == 1
    assert after["active"] == after["source"]["version"] == 2
    opening = verify("D05", 187)
    assert opening["source"]["token_ids"] == [46, 198] and opening["action"][-1] == -1
    assert opening["contacts"]["orange_juice_1"]["grasp"]
    assert verify("D03", 63)["source"] is None
    resumed = verify("D03", 64)
    assert resumed["active"] == 3 and resumed["source"]["version"] == 1
    assert verify("D06", 36)["mode"] == "ask"
    assert verify("D09", 63)["source"]["attempt"] == 2


@pytest.mark.parametrize(
    "bad",
    ["boundary", "choice", "counts", "owner", "future", "text", "both_ids", "end"],
)
def test_every_control_follows_received_tokens(bad):
    from tools.origin import inspect_episode

    e = release.read("decisions.json")["episodes"]["D05"]
    p = {(x["run"], x["seq"]): x for x in release.read("stock.json")["pairs"]}
    raw = (release.DATA / "traces/D05.json.gz").read_bytes()
    tr = json.loads(gzip.decompress(raw))
    c = e["commands"][1]
    line = c["program"]["lines"][2]
    key = e["run"], c["seq"]
    if bad == "boundary":
        line["token_end"] += 1
    elif bad == "choice":
        tr["steps"][187]["arm"]["call"] = {"op": "close"}
    elif bad == "counts":
        line["steps"] += 1
    elif bad == "owner":
        tr["steps"][140]["arm"] = tr["steps"][139]["arm"]
    elif bad == "future":
        receipt = next(
            x
            for x in tr["events"]
            if x["event"] == "arm_call" and x["index"] == 2 and x["seq"] == c["seq"]
        )
        receipt["at_ns"] = tr["steps"][187]["begin_ns"] + 1
    elif bad == "text":
        line["text"] = "C"
    elif bad == "both_ids":
        p[key]["saved_ids"][25] = p[key]["generated_ids"][25] = 34
    elif bad == "end":
        c["program"]["lines"].pop()
    with pytest.raises(ValueError):
        inspect_episode(e, tr, p)


def test_narrated_handover_uses_the_recorded_frames_and_clocks():
    from tools.inside.story import audit

    plan = release.read("inside.json")
    assert audit(plan) == dict(
        chapters=11,
        spoken_cues=62,
        duration_ms=315108,
        frames=3197,
        motion_tokens=124,
        stills=6,
    )
    plan["lanes"]["D05"]["task"]["worker"] = 0
    with pytest.raises(ValueError, match="lanes"):
        audit(plan)
    plan = release.read("inside.json")
    plan["stills"]["inside-motion.webp"]["pts_ms"] += 1
    with pytest.raises(ValueError, match="stills"):
        audit(plan)


def test_full_replay_keeps_the_failed_task_and_rejects_skipped_frames():
    from tools.replay_series import report

    stored = release.read("paired-replay.json")
    assert report(stored) == dict(
        episodes=160,
        steps=43723,
        rendered=43883,
        controls=41803,
        model_calls=3390,
        distinct_input_steps=3370,
        task_failures=["02-D08-stream-1"],
    )
    stored["episodes"][-1]["replay"]["rendered"] -= 1
    with pytest.raises(ValueError, match="partial replay"):
        report(stored)


@pytest.mark.parametrize(
    "field", ["owner", "velocity", "clock", "images", "output", "cycles"]
)
def test_interactive_timeline_uses_only_recorded_information(field):
    from tools.inside.lanes import audit

    data = release.read("handover.json")
    change = data["D05"]
    control = next(c for c in change["controls"] if c["step"] == 140)
    if field == "owner":
        control["owner"] = 1
    elif field == "velocity":
        control["velocity"] = [0] * 3
    elif field == "clock":
        change["program"][0]["token_ns"][12] -= 100
    elif field == "images":
        del data["D07"]["cameras"][2]
    elif field == "output":
        data["D08"]["program"][0]["pieces"][1] = "0"
    elif field == "cycles":
        data["D08"]["cycles"] = 4
    with pytest.raises(ValueError):
        audit(data)
