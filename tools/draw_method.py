"""Draw the four-replica handover from the mixed demo using only the standard library.

Run python3 tools/draw_method.py to rebuild the two README illustrations.
Use --check to compare them with the current public trace without writing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK = "#102937"
DIM = "#48616f"
RULE = "#d9e4e8"
TEAL = "#00695b"
BLUE = "#264da2"
AMBER = "#a14c0c"
COLORS = {2: (BLUE, "#e1ecff"), 3: (AMBER, "#ffebd5"), 4: (TEAL, "#cff2e8")}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def measurements(d):
    """Use call intervals for overlap, host receipts for outputs and control steps for ownership."""
    events = d["events"]
    inputs = {e["seq"]: e for e in events if e["event"] == "dispatch"}
    calls = {
        (e["seq"], e["kind"]): e
        for e in events
        if e["event"] == "reply" and e["kind"] in ("resolve", "vision", "plan")
    }
    requests = [e for e in events if e["event"] == "request"]
    require(
        [e["source"] for e in requests] == ["cli", "asr", "asr", "script"],
        "Unexpected input source",
    )
    base = requests[-1]["received_ns"]
    cards = d["config"]["replicas"]
    require(
        len(cards) == 4 and all(m["model"] == "Fast-RUA-9B-SFT" for m in cards),
        "Replica count or model",
    )
    lanes = []
    for worker, (seq, kind) in enumerate(
        ((12, "vision"), (13, "vision"), (14, "vision"), (15, "resolve"))
    ):
        q, e = inputs[seq], calls[seq, kind]
        require(
            q["worker"] == e["worker"] == worker
            and q["version"] == [2, 2, 3, 4][worker],
            "Changed worker route",
        )
        require(
            q["ts"] <= e["compute_ns"] < e["end_ns"] <= e["received_ns"] <= e["ts"],
            "Noncausal timestamps",
        )
        require(
            e["text"] == ("把橙汁放进篮子里。" if seq == 15 else "D A"),
            "Changed model output",
        )
        lanes.append(
            {
                "gpu": cards[worker]["cuda_index"],
                "step": q["step"],
                "version": q["version"],
                "start": (e["compute_ns"] - base) / 1e6,
                "stop": (e["end_ns"] - base) / 1e6,
            }
        )
    a, b = max(l["start"] for l in lanes), min(l["stop"] for l in lanes)
    require(
        -30 <= min(l["start"] for l in lanes)
        and b > a
        and max(l["stop"] for l in lanes) <= 300,
        "Chart range",
    )
    replies = [calls[15, k] for k in ("resolve", "vision", "plan")]
    replies.append(
        next(e for e in events if e.get("seq") == 15 and e.get("kind") == "call")
    )
    require(
        [e.get("text", e.get("line")) for e in replies]
        == ["把橙汁放进篮子里。", "G A", "BACK D, SEND G A", "MOVE D 270"],
        "Changed v4 action",
    )
    require(
        calls[14, "resolve"]["text"] == "把牛奶放进篮子里。"
        and calls[14, "plan"]["text"] == "BACK D, SEND A A",
        "Changed v3 response",
    )
    require(
        [
            e["step"]
            for e in events
            if e["event"] == "discard" and e["seq"] in (12, 13, 14)
        ]
        == [416, 418, 422],
        "Changed discard history",
    )
    require(not any(r["version"] == 3 for r in d["steps"]), "v3 controlled the arm")
    active = [s for s in d["steps"] if s["requested"] == 4]
    step = next(s for s in active if s["version"] == 4)
    prior = [r for r in active if r["step"] < step["step"]]
    require(
        len(prior) == 17
        and all(
            r["version"] == 2 and r["control"]["line"] == "MOVE A 275" for r in prior
        ),
        "Old arm command",
    )
    require(
        step["step"] == 430
        and step["control"]["line"] == "MOVE D 270"
        and d["summary"]["passed"],
        "Changed takeover",
    )
    return (
        lanes,
        a,
        b,
        [(r["received_ns"] - base) / 1e6 for r in replies],
        (step["begin_ns"] - base) / 1e6,
    )


def render(d, zh):
    lanes, a, b, receipts, takeover = measurements(d)

    def tr(cn, en):
        return cn if zh else en

    title = tr("四路本地推理，一台机械臂", "Four local replicas, one arm")
    desc = tr(
        "GPU 4 和 5 复核送牛奶，GPU 6 看图，GPU 7 读四句对话。第三条指令的错误计划被丢弃。机械臂继续执行第二条指令，直到第 430 步第四条接手。",
        "Two replicas check the milk order. A third looks at the table. The fourth reads the dialogue. The v3 plan is discarded. The arm follows v2 until v4 takes over at step 430.",
    )
    rows = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="752" viewBox="0 0 1280 752" xml:lang="{tr("zh-CN", "en")}" role="img" aria-labelledby="title desc" stroke-linecap="round" stroke-linejoin="round">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{desc}</desc>',
        '<style>text{font-family:"DM Sans",Arial,"Noto Sans SC","PingFang SC","Microsoft YaHei","Skydive Han",sans-serif}.mono{font-family:"SFMono-Regular",Consolas,"DejaVu Sans Mono",monospace}</style>',
    ]
    add = rows.append

    def rect(x, y, w, h, fill, r=0, stroke="none"):
        add(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
        )

    def path(route, color=INK, width=2, dash=False):
        pattern = ' stroke-dasharray="4 6"' if dash else ""
        add(
            f'<path d="{route}" fill="none" stroke="{color}" stroke-width="{width}"{pattern}/>'
        )

    def dot(x, y, r, color):
        add(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{color}"/>')

    def label(
        x, y, value, size=20, fill=INK, weight=500, anchor="start", mono=False, limit=0
    ):
        cls = ' class="mono"' if mono else ""
        attr = f' data-width="{limit}"' if limit else ""
        add(
            f'<text x="{x:.2f}" y="{y}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" font-weight="{weight}"{cls}{attr}>{escape(value)}</text>'
        )

    def arrow(x, y, color=TEAL):
        path(f"M{x} {y}h19m-7 -7l7 7-7 7", color, 2.7)

    def chip(x, y, col):
        rect(x, y - 10, 20, 20, "white", 4, col)
        rect(x + 5, y - 5, 10, 10, col, 2)
        for delta in (5, 10, 15):
            path(
                f"M{x + delta} {y - 13}v3m0 20v3M{x - 3} {y - 10 + delta}h3m20 0h3",
                col,
                1.7,
            )

    rect(0, 0, 1280, 752, "#fff")
    label(36, 50, title, 35, INK, 750, limit=685)
    label(
        1244,
        48,
        "4 × Fast-RUA-9B-SFT     /     LIBERO + MuJoCo",
        20,
        DIM,
        600,
        "end",
        limit=504,
    )
    path("M36 74H1244", RULE, 1.5)
    # Magnify a 330 ms window. Each horizontal bar is an actual host call.
    add('<g id="overlap">')

    def xpos(ms):
        return 251 + 2.08 * ms

    left, right = xpos(a), xpos(b)
    label(35, 113, tr("本地副本", "Replica"), 19, DIM, 650, limit=135)
    label(
        250,
        113,
        tr("0 ms · v4 到达", "v4 arrives · 0 ms"),
        18,
        TEAL,
        650,
        "middle",
        limit=175,
    )
    label(
        (left + right) / 2,
        113,
        tr(
            f"主机计时 · 四路重叠 {b - a:.1f} ms", f"{b - a:.1f} ms · host call overlap"
        ),
        20,
        TEAL,
        700,
        "middle",
        limit=315,
    )
    label(875, 113, "+300 ms", 17, DIM, 550, "end")
    label(916, 113, tr("本轮结果", "Result"), 19, DIM, 650, limit=322)
    rect(left, 129, right - left, 221, "#d7f3ec", 5)
    for t in (0, 100, 200, 300):
        x = xpos(t)
        path(f"M{x} 129V350", TEAL if t == 0 else RULE, 1.5, True)
    for i, lane in enumerate(lanes):
        y = 154 + i * 56
        v = lane["version"]
        col, fill = COLORS[v]
        chip(40, y, col)
        label(70, y + 7, "GPU " + str(lane["gpu"]), 19, INK, 700, limit=70)
        label(155, y + 7, f"v{v}", 19, col, 700, "middle", limit=38)
        path(f"M187 {y}H875", "#e0e7eb", 2)
        x = xpos(lane["start"])
        x2 = xpos(lane["stop"])
        rect(x, y - 21, x2 - x, 42, fill, 8)
        rect(x, y - 17, 5, 34, col, 2)
        activity = (
            tr("看图复核", "RGB check") if i < 2 else tr("看图选目标", "Read RGB")
        )
        caption = (
            activity + "  #" + str(lane["step"])
            if i < 3
            else tr("读四句对话", "Read 4 turns")
        )
        # Keep the bracket and dashed edges clear of the lane labels.
        lo, hi = (x, left) if i in (0, 3) else (right, x2)
        label(
            (lo + hi) / 2,
            y + 7,
            caption,
            20,
            col,
            700,
            "middle",
            limit=round(hi - lo - 16),
        )
        if i < 2:
            label(916, y + 7, "D A", 21, col, 700, mono=True)
            label(
                978,
                y - 1,
                tr("牛奶送到篮子", "Milk to basket"),
                18,
                DIM,
                650,
                limit=250,
            )
            label(
                978,
                y + 21,
                tr("复核过时，丢弃于", "Stale · discarded at")
                + " #"
                + str(416 + 2 * i),
                17,
                DIM,
                550,
                limit=258,
            )
        elif i == 2:
            label(916, y + 7, "D A", 21, col, 700, mono=True)
            label(
                978,
                y - 1,
                tr("误读为送牛奶", "Misread as milk delivery"),
                18,
                AMBER,
                650,
                limit=255,
            )
            label(
                978,
                y + 21,
                tr("#422 丢弃，执行 0 步", "Discarded #422 · 0 steps"),
                17,
                DIM,
                550,
                limit=260,
            )
        else:
            label(
                916,
                y + 7,
                tr("把橙汁放进篮子里。", "Put juice in the basket."),
                21,
                TEAL,
                700,
                limit=325,
            )
    path(f"M{left:.2f} 135V126H{right:.2f}V135", TEAL, 2.5)
    for x in (left, right):
        path(f"M{x:.2f} 133V349", TEAL, 1.25, True)
    path("M36 368H1244", RULE, 1.5)
    add("</g>")
    add('<g id="reply-stream">')
    label(36, 410, tr("v4 如何接手", "How v4 takes control"), 27, INK, 750, limit=498)
    label(
        1244,
        409,
        tr(
            "从收到 v4 文字起，记录各项输出到达时间",
            "Output arrivals measured from receipt of v4",
        ),
        18,
        DIM,
        550,
        "end",
        limit=610,
    )
    stages = [
        (36, 237, tr("理解指代", "Resolve"), tr("送橙汁", "Deliver juice")),
        (314, 249, tr("看图", "Vision"), "G A"),
        (604, 299, tr("搬运计划", "Plan"), "BACK D, SEND G A"),
        (944, 300, tr("首行动作", "First move"), "MOVE D 270"),
    ]
    for i, (x, w, text, reply) in enumerate(stages):
        rect(
            x,
            431,
            w,
            93,
            "#f4faf8" if i < 3 else "#dcf6ee",
            10,
            "#c6e5dc" if i < 3 else "#87cbb9",
        )
        label(x + 16, 461, text, 18, DIM, 600, limit=w - 121)
        label(
            x + w - 15, 461, f"+{receipts[i]:.1f} ms", 17, TEAL, 600, "end", limit=107
        )
        label(
            x + 16,
            503,
            reply,
            25 if i != 2 else 24,
            TEAL,
            700,
            mono=i > 0,
            limit=w - 30,
        )
        if i == 1:
            label(
                x + 79,
                501,
                tr("橙汁 → 篮子", "Juice → basket"),
                17,
                TEAL,
                550,
                limit=w - 92,
            )
        if i < 3:
            arrow(x + w + 10, 478)
    add("</g>")
    add('<g id="motion">')
    label(36, 563, tr("交接检查", "Handover"), 20, INK, 700, limit=135)
    for x, caption in [
        (192, tr("最新版本", "Latest version")),
        (390, tr("有效动作", "Valid motion")),
        (579, tr("夹持一致", "Same grip")),
        (752, tr("位姿、速度可衔接", "Pose and velocity")),
    ]:
        dot(x, 555, 10, TEAL)
        path(f"M{x - 5} 555l3 3 6 -7", "white", 2)
        label(x + 18, 562, caption, 18, DIM, 600, limit=202 if x == 752 else 145)
    path(
        "M1091 525V555Q1091 568 1078 568H1030Q1018 568 1018 580V586M1011 579L1018 586L1025 579",
        TEAL,
        2.6,
    )
    # Simple Panda silhouette beside the control row.
    path("M40 659H85M46 652H79L73 639H51ZM62 639L48 612L66 600L88 612", INK, 4)
    for x, y in ((62, 638), (48, 612), (66, 600)):
        dot(x, y, 7, INK)
        dot(x, y, 3, "white")
    path("M88 609V618M82 629V619H94V629", TEAL, 3.5)
    label(107, 620, "Panda", 19, INK, 700, limit=68)
    label(107, 650, "20 Hz", 19, DIM, 600, limit=68)
    add(
        f'<path d="M196 590H804L826 630L804 670H196Q185 670 185 659V601Q185 590 196 590Z" fill="{BLUE}"/>'
    )
    add(
        f'<path d="M810 590H1233Q1244 590 1244 601V659Q1244 670 1233 670H810L832 630Z" fill="{TEAL}"/>'
    )
    label(
        207,
        624,
        tr("v2 继续运动   ·   #413–429", "v2 keeps moving   ·   #413–429"),
        23,
        "white",
        700,
        limit=531,
    )
    label(
        207,
        652,
        tr(
            "MOVE A 275   ·   继续送牛奶 17 步",
            "MOVE A 275   ·   17 more steps carrying milk",
        ),
        18,
        "#e3edff",
        550,
        limit=505,
    )
    for x in (730, 751, 772):
        path(f"M{x} 619l8 11-8 11", "#bbd2fc", 3)
    label(
        854,
        624,
        tr("v4 接手", "v4 starts") + f"   ·   #430   ·   +{takeover:.1f} ms",
        21,
        "white",
        700,
        limit=372,
    )
    label(
        854,
        652,
        tr("先放回牛奶，再送橙汁", "Return milk, then deliver juice"),
        18,
        "#ddfbef",
        550,
        limit=365,
    )
    add("</g>")
    path("M37 712v4m5-10v16m5-20v24m5-18v12m5-8v4", TEAL, 3)
    label(
        72,
        721,
        tr(
            "语音先在本地转写，只提交最终文字。",
            "Only final transcripts reach Fast-RUA.",
        ),
        18,
        DIM,
        500,
        limit=493,
    )
    path("M578 696V731", RULE, 1.5)
    path("M601 706h7l3-4h7l3 4h7v18h-27Z", TEAL, 2.3)
    dot(614.5, 714.5, 5.8, TEAL)
    dot(614.5, 714.5, 3.5, "white")
    label(
        643,
        721,
        tr(
            "模型看彩色图和文字，程序用首帧深度定位 XY。",
            "RGB and text go to the model. First-frame depth gives XY.",
        ),
        18,
        DIM,
        500,
        limit=593,
    )
    add("</svg>")
    return "\n".join(rows) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    trace = json.loads((DOCS / "data/camera/mixed/trace.json").read_bytes())
    for zh in (False, True):
        path = DOCS / ("method.zh.svg" if zh else "method.svg")
        drawing = render(trace, zh)
        if args.check:
            require(path.read_text() == drawing, f"Stale {path.name}")
        else:
            path.write_text(drawing)


if __name__ == "__main__":
    main()
