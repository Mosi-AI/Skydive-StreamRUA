"""Clock arithmetic only. The fixture contains numeric tokens and no robot control."""

import json
import sys

import pytest

from tools.v05.libero import continuity


def _fixture(root):
    ms = 1_000_000
    (root / "meta.json").write_text('{"scene":"libero"}')
    records = []
    # Each driven point has a distinct measured displacement. Hold points
    # move deliberately far to expose incorrect averaging across a pause.
    entries = [
        (0, None, 0, True, 0),
        (1, 1, 0, False, 1),
        (1, None, 0, True, 200),
        (2, 3, 0, False, 202),
        (2, 3, 0, True, 202.1),
        (2, None, 0, True, 400),
        (2, 4, 0, True, 400.2),
        (2, 4, 1, True, 403.2),
        (2, None, 0, True, 600),
    ]
    for i, (v, seq, index, done, pos) in enumerate(entries):
        t = i * 50 * ms
        records.append(
            {
                "step": i,
                "version": v,
                "owner": v,
                "seq": seq,
                "index": index,
                "line": str(seq),
                "done": done,
                "hold": seq is None,
                "begin": t,
                "end": t + 10 * ms,
                "state": {
                    "substeps": [{"host_ns": t + ms}, {"host_ns": t + 9 * ms}]
                    if i
                    else [],
                    "sim_time": i / 20,
                    "eef": [pos / 1000, 0, 0],
                },
            }
        )
    events = [
        {
            "event": "final",
            "version": 1,
            "onset_ns": 0,
            "final_ns": 25 * ms,
            "text": "a",
        },
        {
            "event": "final",
            "version": 2,
            "onset_ns": 65 * ms,
            "final_ns": 120 * ms,
            "text": "b",
        },
        {"event": "stop", "version": 2, "ns": 396 * ms, "reason": "END"},
        {"event": "settled"},
    ]
    for seq, v, kind, sent, begin, end in [
        (1, 1, "action", 28, 31, 110),
        (2, 2, "anticipate", 67, 70, 190),
        (3, 2, "action", 125, 130, 230),
        (4, 2, "action", 180, 186, 330),
    ]:
        folder = root / "queries" / f"{seq:04d}"
        folder.mkdir(parents=True)
        (folder / "input.json").write_text(
            json.dumps(
                {"seq": seq, "version": v, "kind": kind, "created_ns": sent * ms}
            )
        )
        events.append({"event": "dispatch", "seq": seq, "version": v})
        for name, t in (("begin", begin), ("finish", end)):
            events.append(
                {"event": "worker", "seq": seq, "kind": name, "received": t * ms}
            )
    for name, rows in (("states", records), ("events", events)):
        (root / (name + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )


def test_cli_partitions_holds_and_inflight_queries(tmp_path, monkeypatch, capsys):
    _fixture(tmp_path)
    monkeypatch.setattr(sys, "argv", ["continuity", str(tmp_path)])
    continuity.main()
    result = json.loads(capsys.readouterr().out)
    early, turn = result["turns"]
    assert early["completed_actions"] == 0 and early["gap_count"] == 0
    assert turn["calls_by_kind"] == {"anticipate": 1, "action": 2}
    assert turn["started_actions"] == 3
    assert turn["gap_count"] == turn["held_ticks"] == 1
    assert turn["held_idle_ms"] == turn["longest_held_ms"] == 50
    assert turn["full_gap_host_ms"] == 92
    assert turn["action_inference_overlap_ms"] == 66
    assert turn["different_seq_inference_overlap_ms"] == 23
    assert result["calls"][-1]["inference_on_earlier_sequences_ms"] == 23
    assert result["calls"][-1]["request_on_earlier_sequences_ms"] == 29
    assert turn["action_inference_overlap_fraction"] == pytest.approx(66 / 74)
    assert turn["solver_only_inference_overlap_ms"] == 24
    gap, adjacent = turn["boundaries"]
    assert gap["different_seq"] and gap["next_request_minus_last_sample_ms"] == -29
    assert gap["next_inference_on_prior_move_ms"] == 23
    assert gap["next_request_on_prior_move_ms"] == 29
    assert gap["exit_low_sim_ms"] == gap["entry_low_sim_ms"] == 50
    assert gap["exit_tcp_mm_s"] == 2 and gap["entry_tcp_mm_s"] == 4
    assert not adjacent["different_seq"] and adjacent["held_idle_ms"] == 0
    assert turn["driven_host_interval_ms"]["n"] == 2
    assert turn["tcp_sim_mm_s"]["max"] == 60
    assert [s["first_step"] for s in turn["low_speed_segments"]] == [4, 6]
    assert result["excluded_switches"][0]["held_idle_ms"] == 50
    assert result["excluded_tail"]["held_ticks"] == 1
    assert result["excluded_tail"]["last_drive_to_end_confirmation_ms"] == 37


@pytest.mark.parametrize(
    "change", [{"kind": "anticipate"}, {"created_ns": 115_000_000}]
)
def test_reject_unconfirmed_action(tmp_path, change):
    _fixture(tmp_path)
    path = tmp_path / "queries/0003/input.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises(ValueError, match="predates|non-action"):
        continuity.report(tmp_path)


def test_ignore_unmeasured_inference_and_count_parallel_time_once():
    records = [
        {"begin_ns": a, "end_ns": b}
        for a, b in [(32, 50), (1, 14), (12, 25), (26, None), (None, 35)]
    ]
    assert continuity._overlap(10, 40, records) == 23
