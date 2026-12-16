"""Blind point predictions and visual address choices on the same 7 images.

The two inference modes share no labels or pose records with the scorer.
Scoring takes only saved model replies and independent simulator resets.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from hashlib import sha256
from math import dist
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "docs/data"
ORDER = ("把牛奶放进篮子里。", "把橙汁放进篮子里。")
POINTS = "请在图中依次指出要拿的饮料盒中心和篮子开口中心的位置。使用以左上角为原点、横轴向右、纵轴向下的 0 到 1000 归一化图像坐标。只输出两个点的 JSON 数组 [[x1,y1],[x2,y2]]，不要解释。"
PAIR = """You are a robot at a table. The large image is the current camera. The small pictures below are a catalog of initial visual locations. Each letter labels the detail to its RIGHT. Match the user's words to the pictures. Plan every transfer to satisfy the latest request. Only use letters from the catalog. A pair of letters means source then destination. To put an item back in its original place, repeat its own letter. If the gripper holds an unwanted item, include that transfer as well. For an unclear request reply Q.
Answer ONLY with pairs of uppercase letters separated by spaces, one pair per transfer. No other words.
Gripper: open and empty.
User: """


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unpack(text):
    result = json.loads(text.strip().removeprefix("```json").removesuffix("```"))
    require(
        len(result) == 2
        and all(
            len(r) == 2 and all(type(i) in (float, int) and 0 <= i <= 1000 for i in r)
            for r in result
        ),
        "Expected two points",
    )
    return [[x * 0.64, y * 0.48] for x, y in result]


def lookup(rgb):
    for group in ("inputs", "layout-inputs"):
        path = Path(group) / (rgb + ".png")
        if (DATA / path).is_file():
            return str(path)
    raise ValueError("Missing source RGB")


def geometry(seed):
    """Read reference poses for scoring only after both sets of responses exist."""
    import numpy as np
    from streamrua.camera.plant import expose
    from streamrua.camera.sensors import regions, catalog, observation
    from streamrua.physics import World, SETTLE, BASKET

    with closing(World(stream=True, seed=seed)) as w:
        for _ in range(SETTLE):
            w.step([0] * 6 + [-1])
        frame = w.camera()
        rgb = sha256(frame.tobytes()).hexdigest()
        exposure = expose(w.sim)
        require(frame.tobytes() == exposure.color.tobytes(), "Depth and color exposure")
        book = regions(exposure, seed + 34)
        pic = observation(frame, catalog(frame, book))
        image_hash = sha256(pic.tobytes()).hexdigest()
        # Reference for the centre of the basket opening: basket axis at
        # the highest edge of its collision boxes, independent of depth.
        top = []
        for name in w.env.env.get_object(BASKET).contact_geoms:
            i = w.sim.model.geom_name2id(name)
            require(int(w.sim.model.geom_type[i]) == 6, "Basket geometry changed")
            h = (
                np.abs(w.sim.data.geom_xmat[i].reshape(3, 3)[2])
                @ w.sim.model.geom_size[i]
            )
            top.append(w.sim.data.geom_xpos[i][2] + h)
        refs = {}
        for name in w.objects:
            pt = w.pos(name).copy()
            if name == BASKET:
                pt[2] = max(top)
            refs[name] = dict(xy=(pt[:2] * 1000).tolist(), uv=w.project(pt))
        return dict(
            seed=seed, book=book, ref=refs, rgb=rgb, board=image_hash, path=lookup(rgb)
        ), pic


def measure(views, raw, answers):
    rows = []
    for slot, v in enumerate(views):
        for col, key in enumerate(("milk_1", "orange_juice_1")):
            index = slot * 2 + col
            a = raw[index]
            b = answers[index]
            require(
                v["seed"] == slot and v["rgb"] == a["rgb"] and v["board"] == b["rgb"],
                "Mismatched images",
            )
            require(
                ("vision_end|>" + ORDER[col] + POINTS + "<|im_end|>") in a["prompt"]
                and ("vision_end|>" + PAIR + ORDER[col] + "<|im_end|>") in b["prompt"],
                "Changed input",
            )
            pred = unpack(a["text"])
            uv = [v["ref"][n]["uv"] for n in (key, "basket_1")]
            pair = b["text"].strip().split()
            require(
                len(pair) == 2 and all(k in v["book"] for k in pair),
                "Unknown visual address",
            )
            xy = [v["book"][k]["center"][:2] for k in pair]
            nearest = [
                min(v["ref"], key=lambda k, p=p: dist(p, v["ref"][k]["xy"])) for p in xy
            ]
            rows.append(
                dict(
                    point=pred,
                    reference=uv,
                    addresses=pair,
                    correct=nearest == [key, "basket_1"],
                    pixels=[
                        round(dist(a, b), 6) for a, b in zip(pred, uv, strict=True)
                    ],
                    millimetres=[
                        round(dist(x, v["ref"][n]["xy"]), 6)
                        for x, n in zip(xy, (key, "basket_1"), strict=True)
                    ],
                )
            )
    require(len(rows) == len(raw) == len(answers) == 14, "7 paired frames expected")
    return dict(
        rows=rows,
        correct=sum(r["correct"] for r in rows),
        median_px=[median(r["pixels"][i] for r in rows) for i in range(2)],
        worst_mm=[max(r["millimetres"][i] for r in rows) for i in range(2)],
    )


def audit(study, physics=False):
    require(
        study["report"] == measure(study["views"], study["pixels"], study["pairs"]),
        "Localization metrics",
    )
    if physics:
        from streamrua.replay_profile import check

        measured = []
        for seed, view in enumerate(study["views"]):
            actual, _ = geometry(seed)
            changed = sorted(
                key
                for key in view.keys() | actual.keys()
                if view.get(key) != actual.get(key)
            )
            check(
                "Projection or depth measurement",
                view,
                actual,
                detail=f" at seed {seed} in {', '.join(changed)}",
            )
            measured.append(actual)
        require(
            measure(measured, study["pixels"], study["pairs"]) == study["report"],
            "Recomputed localization metrics",
        )
    return {k: v for k, v in study["report"].items() if k != "rows"}


def assemble(points, pairs, dst):
    def records(folder):
        return [
            json.loads(t) for t in (folder / "results.jsonl").read_text().splitlines()
        ]

    a, b = records(points), records(pairs)
    meta = json.loads((points / "metadata.json").read_text())
    require(
        meta == json.loads((pairs / "metadata.json").read_text()),
        "Different checkpoints",
    )
    views = [geometry(i)[0] for i in range(7)]
    content = dict(
        model=meta, pixels=a, pairs=b, views=views, report=measure(views, a, b)
    )
    print(audit(content))
    with dst.open("x") as f:
        json.dump(content, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


def prepare(dst):
    """Make requests with no feedback from projected or named objects."""
    from PIL import Image
    from streamrua.camera.plant import Plant
    from streamrua.camera.sensors import regions, catalog, observation

    dst.mkdir()
    for i in range(7):
        with closing(Plant(i)) as w:
            shot = w.expose()
            frame = Image.fromarray(shot.color)
            frame.save(dst / f"{i}.png")
            board = observation(frame, catalog(frame, regions(shot, i + 34)))
            board.save(dst / f"{i}-board.png")


def predict(src, dst, board, threads):
    from PIL import Image
    from tools.attribution import cpu_model
    from streamrua.camera.worker import generate

    model, p, meta = cpu_model(threads)
    dst.mkdir()
    (dst / "metadata.json").write_text(json.dumps(meta))
    with (dst / "results.jsonl").open("x", buffering=1) as f:
        for i in range(7):
            image = Image.open(
                src / (str(i) + ("-board" if board else "") + ".png")
            ).convert("RGB")
            for msg in ORDER:
                prompt = PAIR + msg if board else msg + POINTS
                r = generate(model, p, prompt, image, limit=10 if board else 80)
                print(
                    json.dumps(
                        dict(
                            **r,
                            command=msg,
                            image=f"{i}.png",
                            rgb=sha256(image.tobytes()).hexdigest(),
                        ),
                        ensure_ascii=False,
                    ),
                    file=f,
                )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="verb", required=True)
    subs.add_parser("prepare").add_argument("output", type=Path)
    pred = subs.add_parser("predict")
    pred.add_argument("source", type=Path)
    pred.add_argument("output", type=Path)
    pred.add_argument("--board", action="store_true")
    pred.add_argument("--threads", type=int, default=6)
    make = subs.add_parser("assemble")
    for key in ("pixels", "pairs", "output"):
        make.add_argument(key, type=Path)
    check = subs.add_parser("verify")
    check.add_argument("--physics", action="store_true")
    q = cli.parse_args()
    if q.verb == "prepare":
        prepare(q.output)
    elif q.verb == "predict":
        predict(q.source, q.output, q.board, q.threads)
    elif q.verb == "assemble":
        assemble(q.pixels, q.pairs, q.output)
    else:
        print(
            audit(json.loads((DATA / "camera/grounding.json").read_text()), q.physics)
        )


if __name__ == "__main__":
    main()
