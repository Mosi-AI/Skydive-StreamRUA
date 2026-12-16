"""Strict, prompt-identical comparison of camera-only 4B and 9B replies."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from math import dist
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.grounding import DATA, require

PUBLIC = DATA / "camera"
# Manually annotated reference answers for the two stills from the same
# address shuffle. These are used only in the evaluator, after generation.
EXPECTED = {
    "recorded": ["G A", "D A", "D A"],
    "held": ["D A", "G G", "G A", "G A", "D D", "D A"],
}


def truth(study):
    expected = []
    for scene in study["views"]:

        def closest(body, scene=scene):
            return min(
                scene["book"],
                key=lambda k: dist(
                    scene["ref"][body]["xy"], scene["book"][k]["center"][:2]
                ),
            )

        for item in ("milk_1", "orange_juice_1"):
            expected.append(closest(item) + " " + closest("basket_1"))
    return dict(EXPECTED, scene=expected)


def summarize(samples, refs):
    scores = {}
    for key, expected in refs.items():
        subset = [r for r in samples if r["group"] == key]
        require([s["expected"] for s in subset] == expected, "Reference answers")
        scores[key] = {}
        for model in ("4b", "9b"):
            a = [r[model]["text"].strip() for r in subset]
            good = sum(x == y for x, y in zip(a, expected, strict=True))
            semantic = sum(
                "".join(x.split()) == y.replace(" ", "")
                for x, y in zip(a, expected, strict=True)
            )
            scores[key][model] = dict(total=len(a), exact=good, ignore_spaces=semantic)
    return scores


def audit(d, base=PUBLIC, pixels=False):
    study = json.loads((base / "grounding.json").read_text())
    change = json.loads((base / "change" / "trace.json").read_text())
    old = [e for e in change["events"] if e.get("kind") == "vision"]
    rows = d["samples"]
    require(
        len(rows) == 23 and len({r["key"] for r in rows}) == 23,
        "Expected 23 distinct requests",
    )
    for i, s in enumerate(rows):
        group = s["group"]
        if i < 3:
            require(
                group == "recorded" and s["image"] == f"change/{i + 1}.webp",
                "Recorded sample",
            )
            require(
                s["prompt"] == old[i]["prompt"]
                and s["rgb"] == old[i]["rgb"]
                and s["4b"]["ids"] == old[i]["ids"]
                and s["4b"]["text"] == old[i]["text"],
                "Reference motion",
            )
        elif i < 9:
            require(
                group == "held"
                and s["image"] == ("held-orange.webp" if i < 6 else "held-milk.webp"),
                "Held sample",
            )
        else:
            r = study["pairs"][i - 9]
            require(
                group == "scene"
                and s["image"] == f"layout-{(i - 9) // 2}.webp"
                and r["rgb"] == s["rgb"]
                and r["prompt"] == s["prompt"]
                and r["text"] == s["4b"]["text"]
                and r["ids"] == s["4b"]["ids"],
                "Initial choice",
            )
        path = base / s["image"]
        require(
            sha256(path.read_bytes()).hexdigest() == s["file_sha256"],
            "Changed image file",
        )
        if pixels:
            from PIL import Image

            require(
                sha256(Image.open(path).convert("RGB").tobytes()).hexdigest()
                == s["rgb"],
                "Changed visual input",
            )
        payload = sha256((s["prompt"] + s["rgb"]).encode()).hexdigest()
        for k in ("4b", "9b"):
            require(s[k]["input_sha256"] == payload and s[k]["ids"], "Unpaired inputs")
    result = summarize(rows, truth(study))
    require(d["scores"] == result, "Inconsistent visual answers")
    return result


def collect(held, small, big, dest):
    from PIL import Image
    from tools.grounding import geometry

    def load(p):
        return [json.loads(x) for x in (p / "results.jsonl").read_text().splitlines()]

    study = json.loads((PUBLIC / "grounding.json").read_text())
    refs = truth(study)
    change = json.loads((PUBLIC / "change" / "trace.json").read_text())
    known = [e for e in change["events"] if e.get("kind") == "vision"]
    grasp = load(small)
    first = known + grasp[3:] + grasp[:3] + study["pairs"]
    second = load(big)
    dest.mkdir()
    for i, item in enumerate(("milk", "orange")):
        Image.open(held / f"{i}.png").convert("RGB").save(
            dest / f"held-{item}.webp", lossless=True, method=5
        )
    for i in range(7):
        geometry(i)[1].save(dest / f"layout-{i}.webp", lossless=True, method=5)
    samples = []
    for i, (x, y) in enumerate(zip(first, second, strict=True)):
        group = y["sample"].split("-")[0]
        require(
            x["prompt"] == y["prompt"] and x["rgb"] == y["rgb"], "Different prompts"
        )
        if i < 3:
            name = f"change/{i + 1}.webp"
            path = PUBLIC / name
        else:
            name = (
                ("held-orange.webp" if i < 6 else "held-milk.webp")
                if i < 9
                else f"layout-{(i - 9) // 2}.webp"
            )
            path = dest / name

        def reply(r):
            return dict(
                text=r["text"],
                ids=r["ids"],
                input_sha256=sha256((r["prompt"] + r["rgb"]).encode()).hexdigest(),
            )

        ii = sum(t["group"] == group for t in samples)
        samples.append(
            dict(
                key=y["sample"],
                group=group,
                prompt=x["prompt"],
                rgb=x["rgb"],
                image=name,
                file_sha256=sha256(path.read_bytes()).hexdigest(),
                expected=refs[group][ii],
                **{"4b": reply(x), "9b": reply(y)},
            )
        )
    meta = {
        k: json.loads((p / "metadata.json").read_text())
        for k, p in (("4b", small), ("9b", big))
    }
    content = dict(models=meta, samples=samples, scores=summarize(samples, refs))
    (dest / "pairs.json").write_text(
        json.dumps(content, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    print(content["scores"])


def regenerate(profile, output, threads):
    from PIL import Image
    from streamrua.camera.worker import generate, start

    study = json.loads((PUBLIC / "pairs.json").read_text())
    audit(study, pixels=True)
    model, p, meta = start(False, threads, profile)
    require(
        meta["weights_sha256"] == study["models"][profile]["weights_sha256"],
        "Wrong checkpoint",
    )
    with output.open("x") as out:
        for r in study["samples"]:
            question = r["prompt"].split("<|vision_end|>")[-1].split("<|im_end|>")[0]
            pic = Image.open(PUBLIC / r["image"]).convert("RGB")
            a = generate(model, p, question, pic, limit=18)
            require(a["prompt"] == r["prompt"], "Prompt changed")
            print(
                json.dumps(
                    dict(
                        sample=r["key"],
                        text=a["text"],
                        ids=a["ids"],
                        match=a["ids"] == r[profile]["ids"],
                    ),
                    ensure_ascii=False,
                ),
                file=out,
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--collect", nargs=4, type=Path)
    action.add_argument("--rerun", choices=("4b", "9b"))
    p.add_argument("--output", type=Path)
    p.add_argument("--threads", type=int, default=6)
    q = p.parse_args()
    if q.collect:
        collect(*q.collect)
    elif q.rerun:
        if not q.output:
            p.error("Specify a fresh --output file")
        regenerate(q.rerun, q.output, q.threads)
    else:
        print(audit(json.loads((PUBLIC / "pairs.json").read_text()), pixels=True))


if __name__ == "__main__":
    main()
