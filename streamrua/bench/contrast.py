"""Recheck a visual label intervention against the corresponding baseline."""

from __future__ import annotations

from pathlib import Path

from .audit import read, require, rows, verify
from .recorder import hashfile


def compare_labels(standard: Path, exchanged: Path):
    """The first observation has no controller history. Later prompts include it."""
    summaries = [verify(root) for root in (standard, exchanged)]
    cfg, other = [read(root / "config.json") for root in (standard, exchanged)]
    require(cfg["case"] == other["case"] == "switch", "Expected two scripted switches")
    require(
        all(
            cfg[k] == other[k]
            for k in ("provider", "model", "scene", "trigger_mm", "seed", "review")
        ),
        "Different experimental setups",
    )
    require(
        not cfg.get("swap_labels") and other.get("swap_labels"),
        "Second episode must swap labels",
    )

    def backend(c):
        return c.get("backend") or ("mujoco" if c["scene"] == "robodojo" else None)

    require(backend(cfg) == backend(other), "Different physics backends")
    require(
        cfg.get("staged", False) == other.get("staged", False),
        "Different planning modes",
    )
    native = cfg["scene"] == "robodojo" and backend(cfg) == "isaac"
    roots = [standard, exchanged]
    events = [rows(r / "events.jsonl") for r in roots]
    programs = [
        [e for e in group if e["kind"] == "dispatch" and not e["review"]]
        for group in events
    ]
    words = [[e["text"] for e in group if e["kind"] == "request"] for group in events]
    require(words[0] == words[1] and len(words[0]) == 2, "Different instructions")
    require(
        read(standard / "q01/input.json")["prompt"]
        == read(exchanged / "q01/input.json")["prompt"],
        "First prompts differ",
    )
    frames = [
        {s["state"]["step"]: s for s in rows(root / "steps.jsonl")} for root in roots
    ]
    settings = [read(r / "environment.json")["instructions"] for r in roots]
    require(
        settings[0]["A"] == settings[1]["B"] and settings[0]["B"] == settings[1]["A"],
        "Label assignments did not reverse",
    )
    answers = []
    for i in (0, 1):
        exposures = [p[i]["step"] for p in programs]
        samples = [frames[k][n] for k, n in enumerate(exposures)]
        hashes = [s["rgb"] for s in samples]
        paired = {}
        if native:

            def physical(s):
                state = s["state"]
                return {
                    **{
                        k: state[k]
                        for k in (
                            "step",
                            "arms",
                            "joints",
                            "finger_positions",
                            "eef",
                            "physx_step",
                        )
                    },
                    "objects": {v["name"]: v for v in state["objects"].values()},
                }

            paired["same_physical_state"] = physical(samples[0]) == physical(samples[1])
        images = [
            hashfile(root / f"q{programs[k][i]['seq']:02d}" / "input.png")
            for k, root in enumerate(roots)
        ]
        labels = [r["timeline"][i]["selected"] for r in summaries]
        answers.append(
            dict(
                **paired,
                request=words[0][i],
                steps=exposures,
                same_camera_rgb=hashes[0] == hashes[1],
                annotated_image_changed=images[0] != images[1],
                labels=labels,
                matched=labels[0] != labels[1]
                and all(s.get(a) == words[0][i] for s, a in zip(settings, labels)),
            )
        )
    require(
        (answers[0]["same_physical_state"] if native else answers[0]["same_camera_rgb"])
        and answers[0]["annotated_image_changed"],
        "Initial scene mismatch or unchanged input",
    )
    return {
        "scene": cfg["scene"],
        "model": cfg["model"],
        "same_first_prompt": True,
        "comparison": "matched PhysX state, RTX sampling may vary"
        if native
        else "identical first camera RGB",
        "exact_first_camera": answers[0]["same_camera_rgb"],
        "original": standard.name,
        "exchanged": exchanged.name,
        "observations": answers,
        "passed": all(r["passed"] is True for r in summaries)
        and all(a["matched"] and a["annotated_image_changed"] for a in answers),
    }
