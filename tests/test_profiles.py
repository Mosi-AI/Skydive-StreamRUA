"""Optional model identity and weight layout, without downloading a model."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from experiments.models.download import manifest
from experiments.models.moe import LANG, LAYERS, TABLE, layout, parts, placement
from experiments.models.identity import Profile


def test_9b_uses_the_same_recorded_inputs_and_checks_only_the_issued_prefix():
    from tools.check_release import optional_model_inputs

    counts = optional_model_inputs()
    assert counts["vision"] == counts["same_choice"] == counts["same_raw"] == 49
    assert counts["completed"] == counts["exact_completed"] == 44
    assert counts["cancelled"] == counts["matched_cancelled_prefix"] == 1
    assert counts["recorded_tokens"] == counts["matched_tokens"] == 3689
    assert counts["gpu35"]["counts"] == counts["cpu35"]
    for key, value in counts["cpu35"].items():
        assert counts[key] == value
    assert counts["layouts"] == dict(
        trials=12, passed=12, same_trajectory_pairs=6, shared_tokens=1026
    )
    assert counts["late9"] == dict(starts=8, passed=7, untriggered=1, requests=15)
    assert counts["late35"] == counts["late9"]
    assert counts["prefix35"]["matched"] == counts["prefix35"]["complete"] == 9
    assert counts["prefix35"]["warm_pairs"] == 8
    assert counts["layouts35"] == counts["layouts"]
    assert counts["phrasing"]["4b"]["initial"]["asked"] == 3
    assert counts["phrasing"]["9b"]["initial"]["asked"] == 5
    assert counts["phrasing"]["35b"]["initial"]["misses"] == [13]
    assert counts["phrasing"]["35b"]["resume"]["misses"] == [8]
    for model in ("4b", "9b", "35b"):
        controls = counts["phrasing"][model]
        assert not set(controls["resume"]["misses"]).intersection((3, 4, 5))
        assert controls["held"]["matched"] == controls["held"]["total"] == 16


@pytest.mark.parametrize(("group", "steps"), [("event9", 1001), ("event35", 1012)])
def test_gpu_runs_retain_discarded_predictions_and_bind_each_control(group, steps):
    from tools.check_release import ROOT, optional_gpu_runs
    from experiments.models.rollouts import audit, read

    events = optional_gpu_runs()[group]
    assert all(r["passed"] for r in events)
    assert sum(r["tokens"] for r in events) == 546
    assert sum(r["steps"] for r in events) == steps
    data = read(ROOT / "docs/data" / (group + ".json"))
    latest = data["episodes"][2]
    assert latest["requests"][1]["program"]["stop_reason"] == "superseded"
    assert not any(r["version"] == 2 for r in latest["controls"])
    for path, value in (
        (("controls", 0, "seq"), 2),
        (("controls", -1, "version"), 1),
        (("controls", 5, "action", 2), 3),
        (("requests", 1, "program", "ids", 0), 34),
        (("requests", 1, "prompt"), "a different instruction"),
        (("requests", 1, "program", "prompt"), "a different waypoint"),
        (("requests", 1, "program", "lines", 0, "ready_ns"), 0),
        (("changes", 2, "commit_step"), 1),
        (("workers", 0, "weights_sha256"), "invalid"),
        (("replay", "rendered"), 3),
    ):
        edited = deepcopy(data)
        node = edited["episodes"][2]
        for part in path[:-1]:
            node = node[part]
        node[path[-1]] = value
        with pytest.raises(ValueError):
            audit(edited)


def test_lookup_verifies_every_token_in_each_order(monkeypatch):
    from streamrua.model import lookup_width
    from tools.delta_probe import audit
    from tools.check_release import read

    monkeypatch.delenv("STREAMRUA_LOOKUP", raising=False)
    monkeypatch.delenv("STREAMRUA_EAGER", raising=False)
    assert lookup_width() == 0
    monkeypatch.setenv("STREAMRUA_LOOKUP", "6")
    assert lookup_width() == 6
    for key in ("35b", "9b"):
        with pytest.raises(ValueError):
            lookup_width(key)
    monkeypatch.setenv("STREAMRUA_EAGER", "1")
    with pytest.raises(ValueError):
        lookup_width()
    studies = read("probes/lookup.json")
    data, stock = read("decisions.json"), read("stock.json")
    stats = audit(studies, data, stock, lookup=6)
    assert [s["first"] for s in stats] == ["greedy", "lookup"]
    for path in [("ids", 0), ("lookup", "confirmed")]:
        edited = deepcopy(studies)
        edited[1]["pairs"][0]["lookup"][path[0]][path[1]] = -1
        with pytest.raises(ValueError):
            audit(edited, data, stock, lookup=6)


def test_delta_audit_checks_measurements_and_raw_outputs():
    from tools.delta_probe import audit
    from tools.check_release import read

    studies = read("probes/fused-delta.json")
    data, stock = read("decisions.json"), read("stock.json")
    stats = audit(studies, data, stock)
    assert [s["first"] for s in stats] == ["reference", "fused"]
    assert all(s["fused"]["n"] == s["reference"]["n"] == 45 for s in stats)
    for path, wrong in (
        ((0, "pairs", 0, "fused", "first_token_ms"), -1),
        ((0, "summary", "reference", "visual_ms", "p95"), 0),
        ((1, "pairs", 0, "first"), "reference"),
        ((1, "pairs", 0, "fused", "ids", 0), -1),
        ((1, "pairs", 0, "reference", "inputs", 0), "unknown"),
        ((1, "pairs", 1, "fused", "visual_graph_calls"), 0),
    ):
        edited = deepcopy(studies)
        node = edited
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = wrong
        with pytest.raises(ValueError, match="DeltaNet"):
            audit(edited, data, stock)


def test_qwen4_uses_a_distinct_template_around_the_same_user_content():
    from experiments.models.prompt_report import rendered_prompt
    from tools.check_release import read

    entries = read("decisions.json")["episodes"].values()
    prompts = [
        c["prompt"] for ep in entries for c in ep["commands"] if c["kind"] == "model"
    ]
    assert len(prompts) == 49
    for text in prompts:
        assert rendered_prompt(text, "9b") == text
        q4 = rendered_prompt(text, "35b")
        assert q4.startswith("<|im_start|>system\nReasoning effort is set to off.")
        assert q4.endswith("<think></think>")
        assert (
            q4.split("<|im_start|>user")[1].split("<think>")[0]
            == text.split("<|im_start|>user")[1].split("<think>")[0]
        )
    with pytest.raises(ValueError, match="chat template"):
        rendered_prompt(prompts[0].strip(), "35b")


def test_9b_log_cannot_be_scored_as_qwen4():
    import json
    from experiments.models.prompt_report import DATA, report

    rows = json.loads(
        (DATA.parents[1] / "experiments/models/results/cpu9.json").read_text()
    )["requests"]
    with pytest.raises(ValueError, match="Qwen4 template or weights"):
        report(rows, "35b")


@pytest.mark.parametrize("field", ["instruction", "held", "image", "score", "answer"])
def test_wording_records_are_bound_to_original_context(field):
    import json
    from experiments.models.phrasing import RESULTS, load, summarize

    samples, episodes = load()
    data = json.loads(RESULTS.read_text())["4b"]
    reply = data["groups"]["resume"][1]
    if field == "instruction":
        reply["query"]["instruction"] += "d"
    elif field == "held":
        reply["query"]["held"] = None
    elif field == "image":
        reply["rgb_sha256"].reverse()
    elif field == "score":
        reply["logits"]["5"] += 1
    elif field == "answer":
        reply["selected"] = "5"
    with pytest.raises(ValueError, match="Wording"):
        summarize(samples, episodes, "4b", data)


@pytest.mark.parametrize(
    "field", ["weights", "logits", "rgb", "state", "prompt", "motion", "raw", "dtype"]
)
@pytest.mark.parametrize("model", ["9b", "35b"])
def test_layout_comparison_rejects_mixed_records(field, model):
    from tools.check_release import read, compare_layouts

    extra = read("layouts" + model[:-1] + ".json")
    ref = read("layouts.json")
    row = extra["trials"][0]
    if field == "weights":
        extra["weights_sha256"] = ref["weights_sha256"]
    elif field == "logits":
        row["prediction"] = ref["trials"][0]["prediction"]
    elif field == "rgb":
        for trial in extra["trials"][:2]:
            trial["rgb_sha256"][0] = "f" * 64
    elif field == "state":
        row["lift_mm"] += 1
    elif field == "prompt":
        row["prediction"]["prompt_sha256"] = "e" * 64
    elif field == "motion":
        row["prediction"]["motion_prompt_sha256"] = "c" * 64
    elif field == "raw":
        row["prediction"]["raw_top_text"] = "9"
    elif field == "dtype":
        extra["dtype"] = "torch.float16"
    with pytest.raises(ValueError):
        compare_layouts(extra, model)


@pytest.mark.parametrize("model", ["9b", "35b"])
@pytest.mark.parametrize(
    "field", ["trigger", "scene", "input", "control", "outcome", "prompt", "logits"]
)
def test_late_edits_require_fresh_predictions_on_the_matching_trajectory(field, model):
    import json
    from experiments.models.prompt_report import HERE
    from tools.check_release import compare_late, read

    study = json.loads((HERE / "results" / f"late{model[:-1]}.json").read_text())
    trial = study["trials"][0]
    query = trial["requests"][-1]
    if field == "trigger":
        study["trials"].pop(5)
    if field == "scene":
        query["state_sha256"] = "9" * 64
    if field == "input":
        query["rgb_sha256"].reverse()
    if field == "control":
        trial["trajectory_sha256"] = "8" * 64
    if field == "outcome":
        trial["native"] = not trial["native"]
    if field == "prompt":
        query["prediction"]["motion_prompt_sha256"] = "a" * 64
    if field == "logits":
        other = read("probes/late.json")["trials"][0]["requests"][-1]
        for key in ("margin", "logits"):
            query["prediction"][key] = other["prediction"][key]
    with pytest.raises(ValueError):
        compare_late(study, model)


def test_9b_rejects_a_second_copy_of_the_first_attempt():
    import json
    from experiments.models.prompt_report import HERE, report

    data = json.loads((HERE / "results/cpu9.json").read_text())["requests"]
    data[1] = data[0]
    with pytest.raises(ValueError, match="recorded inputs"):
        report(data)


def test_models_are_pinned_and_distinct():
    for key, n_files in (("9b", 1), ("35b", 3)):
        spec = manifest(key)
        p = Profile(key)
        assert len(p.weights) == n_files
        assert len(p.sha256) == 64
        assert len(spec["revision"]) == len(spec["hf_revision"]) == 40
        assert all(
            len(v["sha256"]) == 64 and v["size"] > 0 for v in spec["files"].values()
        )
    assert Profile("9b").sha256 != Profile("35b").sha256
    with pytest.raises(ValueError):
        Profile("4b")


@pytest.mark.parametrize(
    "key,mode", [("9b", "stream-4"), ("9b", "event-1"), ("35b", "event-1")]
)
def test_binding_and_sha_are_mandatory(key, mode):
    profile = Profile(key)
    count = profile.count(mode)
    cards = [
        {"uuid": f"card{i}", "name": "RTX 4090"} for i in range(profile.shards * count)
    ]
    devices = [profile.binding(cards, i) for i in range(count)]
    assert ",".join(devices).split(",") == [c["uuid"] for c in cards]
    workers = [
        dict(
            device=d,
            model=profile.name,
            shard_sha256=profile.weights,
            weights_sha256=profile.sha256,
        )
        for d in devices
    ]
    data = dict(cards=cards, workers=workers, weights_sha256=profile.sha256)
    assert profile.valid_pool(data)
    for field in ("device", "model", "weights_sha256", "shard_sha256"):
        bad = deepcopy(data)
        bad["workers"][0][field] = "unexpected"
        assert not profile.valid_pool(bad)
    if len(cards) > 1:
        cards.reverse()
        assert not profile.valid_pool(data)
    with pytest.raises(ValueError):
        Profile("35b").count("stream-4")


def test_partitioning_retains_every_element_and_checks_shapes():
    assert placement(LAYERS + "1." + TABLE) == "cpu"
    assert placement(LAYERS + "29.mlp.experts.gate_up_proj") == "cuda:2"
    assert placement("lm_head.weight") == "cuda:3"
    name = LAYERS + "0.mlp.experts.gate_up_proj"
    shape = (2, 6, 3)
    mapping = list(parts(name, shape))
    assert [p[1] for p in mapping] == [
        LANG + LAYERS + f"0.mlp.experts.{i}.{proj}_proj.weight"
        for i in (0, 1)
        for proj in ("gate", "up")
    ]
    assert [p[0] for p in mapping] == [
        (i, slice(start, start + 3)) for i in (0, 1) for start in (0, 3)
    ]
    headers = {
        key: dict(shape=part_shape, dtype="BF16") for _, key, part_shape in mapping
    }
    model = SimpleNamespace(state_dict=lambda: {name: SimpleNamespace(shape=shape)})
    assert len(layout(model, headers)) == 1
    with pytest.raises(ValueError, match="Unconsumed"):
        layout(model, dict(headers, unknown={}))
    first = headers[mapping[0][1]]
    first["dtype"] = "F16"
    with pytest.raises(ValueError, match="dtype"):
        layout(model, headers)
    first["shape"] = (2, 6)
    with pytest.raises(ValueError, match="shape"):
        layout(model, headers)


def test_ngram_shards_use_numeric_order():
    pieces = list(parts(LAYERS + "1." + TABLE, (128 * 1250028, 128)))
    assert len(pieces) == 128
    for i, (slices, key, shape) in enumerate(pieces):
        assert key.endswith(f"ngram_embedding.shard_{i}.weight")
        assert slices == (slice(i * 1250028, (i + 1) * 1250028),)
        assert shape == (1250028, 128)
    with pytest.raises(ValueError):
        list(parts(LAYERS + "1." + TABLE, (1234, 128)))


@pytest.mark.parametrize(
    "corrupt", ["no", "dtype", "shape", "join", "overlap", "order", "size", "count"]
)
def test_lookup_shards_are_not_in_numeric_order(corrupt):
    from experiments.models.moe import row_offsets

    rows, dim = 13, 128
    shape = (rows * 128, dim)
    sections = list(parts(LAYERS + "1." + TABLE, shape))
    pieces = [(index, name) for index, name, _ in sections]
    width = rows * dim * 2
    header = {}
    for n, key in enumerate(sorted(k for _, k in pieces)):
        start = 7824 + width * n
        header[key] = dict(
            shape=[rows, dim], dtype="BF16", data_offsets=[start, start + width]
        )
    if corrupt == "no":
        first, deltas = row_offsets(shape, pieces, header)
        assert first == 7824
        assert deltas[10] == (2 - 10) * rows and deltas[100] == (3 - 100) * rows
        for i, (_, name) in enumerate(pieces):
            assert (
                first + (i * rows + deltas[i]) * 2 * dim
                == header[name]["data_offsets"][0]
            )
        return
    item = header[pieces[63][1]]
    if corrupt == "dtype":
        item["dtype"] = "F16"
    if corrupt == "shape":
        item["shape"].reverse()
    if corrupt == "join":
        item["data_offsets"] = [v + 2 for v in item["data_offsets"]]
    if corrupt == "overlap":
        item["data_offsets"] = header[pieces[0][1]]["data_offsets"]
    if corrupt == "order":
        pieces.reverse()
    if corrupt == "size":
        item["data_offsets"][1] -= 2
    if corrupt == "count":
        pieces.pop()
    with pytest.raises(ValueError):
        row_offsets(shape, pieces, header)


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "weights_sha256",
        "rows",
        "shards",
        "bytes",
        "fixture_rows",
        "sampled_sha256",
    ],
)
def test_qwen4_table_samples_bind_all_shards(field):
    import json
    from tools.check_release import check_table35, ROOT

    probe = json.loads((ROOT / "experiments/models/results/table35.json").read_text())
    assert check_table35(probe) == 4096
    probe[field] = 0
    with pytest.raises(ValueError, match="Qwen4 table"):
        check_table35(probe)
