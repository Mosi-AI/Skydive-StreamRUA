"""Render the English and Chinese reference tables from the same observations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_pairs import MODES, audit, ranks
from tools.browser_measure import measure

DATA = ROOT / "docs/data"


def table(headers, values):
    def row(v):
        return "| " + " | ".join(map(str, v)) + " |"

    return "\n".join(
        [
            row(headers),
            row(["---"] + ["---:"] * (len(headers) - 1)),
            *[row(item) for item in values],
        ]
    )


def format_value(v, decimals=1):
    return "—" if v is None else "∞" if v == "inf" else f"{v:.{decimals}f}"


def triple(s, decimals=1):
    return " / ".join(format_value(s[k], decimals) for k in ("p50", "p95", "max"))


def intro(results, zh):
    n = len(results["timelines"])
    if not results["comparison_checks"]["all_started"]:
        return (
            f"**中期记录，已测 {n} / 160 个回合。** 各行使用本模式已完成的全部记录。组数尚未补齐，暂不验收或比较收益。"
            if zh
            else f"**Interim results · {n} / 160 trials recorded.** Each row includes all available observations for that mode. Wait for the full rotation before comparing modes or assessing acceptance."
        )
    return (
        "同机 4 × RTX 4090，每个模式运行 20 组 D10 和 20 组 D08。下表为 D10，包含失败回合。单位为毫秒。"
        if zh
        else "Four RTX 4090s on one host. Each mode ran 20 D10 trials and 20 D08 trials. The table shows D10 in milliseconds and includes failures."
    )


def summary(results, zh):
    headers = (
        [
            "调度",
            "通过",
            "转向 p50",
            "转向 p95",
            "返回至交接 p95",
            "步间隔 p95",
            "最长步间隔",
            "复核 Hz 中位数",
        ]
        if zh
        else [
            "Mode",
            "Pass",
            "Turn p50",
            "Turn p95",
            "Ready → commit p95",
            "Step gap p95",
            "Max gap",
            "Review Hz p50",
        ]
    )
    rows = []
    for mode, s in results["measurements"]["D10"].items():
        rows.append(
            [
                f"`{mode}`",
                f"{s['success']}/{s['n']}",
                format_value(s["turn_ms"]["p50"]),
                format_value(s["turn_ms"]["p95"]),
                format_value(s["ready_to_commit_ms"]["p95"]),
                format_value(s["control_gap_ms"]["p95"]),
                format_value(s["control_gap_ms"]["max"]),
                format_value(s["review_hz"]["p50"], 2),
            ]
        )
    detail = (
        "步间隔窗口从收件前一步到转向后第五步。串行会冻结仿真，因而单看转向时间无法反映运动连续性。浏览器呈现和全回合间隔另列。"
        if zh
        else "Step gaps span the last step before receipt through five steps after the turn. Serial inference freezes the simulation, so turn latency alone misses a visible pause. Full-run gaps and browser presentation are measured separately."
    )
    return "\n\n".join([intro(results, zh), table(headers, rows), detail])


def details(results, trials, zh):
    def t(en, cn):
        return cn if zh else en

    out = [
        t("# Four schedules on the same machine", "# 同机四种调度"),
        t(
            "[Methods](../MEASUREMENTS.md) · [中文](schedules.zh-CN.md)",
            "[测量协议](../MEASUREMENTS.zh-CN.md) · [English](schedules.md)",
        ),
        intro(results, zh),
        t(
            "Each numeric triple gives **p50 / p95 / maximum** by nearest rank. Times are in milliseconds unless labelled. Timing windows pool the measured step gaps. Other percentiles use one value per episode. See [all rows](trials.csv), [step clocks](intervals.json.gz) and [statistics with sample sizes](results.json).",
            "三元数字依次为**中位数 / p95 / 最大值**，按最近秩计算。未另标单位的时间均为毫秒。控制间隔汇总窗口内的所有步，其余指标每回合取一个值。参阅[逐次记录](trials.csv)、[逐步时钟](intervals.json.gz)与[含样本数的统计](results.json)。",
        ),
    ]
    for task in ("D10", "D08"):
        group = results["measurements"][task]
        out.append(
            "## "
            + task
            + " · "
            + (
                t("One change", "单次改口")
                if task == "D10"
                else t("Revise a pending change", "连续改口")
            )
        )
        out.append(
            table(
                [
                    t("Mode", "模式"),
                    t("Pass", "通过"),
                    t("Native true", "原生为真"),
                    t("Untriggered", "未触发"),
                    t("Matched at v2", "v2 匹配"),
                    t("Matched at last", "最终输入匹配"),
                    t("Stalls", "停顿"),
                    t("Version errors", "版本错误"),
                ],
                [
                    [
                        m,
                        f"{s['success']}/{s['n']}",
                        *[
                            s[k]
                            for k in (
                                "native",
                                "untriggered",
                                "paired",
                                "last_matched",
                                "stalls",
                                "version_errors",
                            )
                        ],
                    ]
                    for m, s in group.items()
                ],
            )
        )
        key = "turn_ms" if task == "D10" else "v2_v3_inference_overlap_ms"
        field = (
            t("Physical turn", "实际转向")
            if task == "D10"
            else t("v2/v3 overlap", "v2/v3 重叠")
        )
        out.append(
            table(
                [
                    t("Mode", "模式"),
                    field,
                    t("Ready → commit", "返回至交接"),
                    t("Input → commit", "收件至交接"),
                    t("Input → ready", "收件至返回"),
                ],
                [
                    [
                        m,
                        *[
                            triple(s[k])
                            for k in (
                                key,
                                "ready_to_commit_ms",
                                "handover_ms",
                                "returned_ms",
                            )
                        ],
                    ]
                    for m, s in group.items()
                ],
            )
        )
        out.append(
            table(
                [
                    t("Mode", "模式"),
                    t("Window n", "窗口数"),
                    t("Window gap", "窗口步间隔"),
                    t("All gaps n", "全程数"),
                    t("Full gap", "全程步间隔"),
                ],
                [
                    [
                        m,
                        s["control_gap_ms"]["n"],
                        triple(s["control_gap_ms"]),
                        s["full_gap_ms"]["n"],
                        triple(s["full_gap_ms"]),
                    ]
                    for m, s in group.items()
                ],
            )
        )
        out.append(
            table(
                [
                    t("Mode", "模式"),
                    t("Queue", "排队"),
                    t("Frame ready", "画面就绪"),
                    t("Vision", "视觉前向"),
                    t("First XYZ", "首个路点"),
                    t("Full program", "整段生成"),
                ],
                [
                    [
                        m,
                        *[
                            triple(s[k])
                            for k in (
                                "queue_ms",
                                "snapshot_ms",
                                "forward_ms",
                                "arm_first_call_ms",
                                "arm_full_ms",
                            )
                        ],
                    ]
                    for m, s in group.items()
                ],
            )
        )
        out.append(
            table(
                [
                    t("Mode", "模式"),
                    t("Control Hz", "控制 Hz"),
                    t("Camera Hz", "相机 Hz"),
                    t("Inference Hz", "视觉调用 Hz"),
                    t("Review Hz", "复核 Hz"),
                    t("Frames reviewed", "复核帧数"),
                ],
                [
                    [
                        m,
                        *[
                            triple(s[k], 2)
                            for k in (
                                "control_hz",
                                "camera_hz",
                                "model_hz",
                                "review_hz",
                            )
                        ],
                        triple(s["reviews"], 0),
                    ]
                    for m, s in group.items()
                ],
            )
        )
        if task == "D08":
            out.append(
                t(
                    "v3 returns to the original goal, so there is no physical turn. The overlap interval is the intersection from the start of each visual forward through the first complete waypoint returned. The v3 camera state can differ with scheduling. Use this as a burst workload, not an identical-image speed test.",
                    "v3 改回原目标，无需实际转向。重叠时间取两次视觉前向开始至各自首个完整路点返回区间的交集。调度会影响 v3 收件时的机械臂位置和画面。该项反映连续改口时的负载，不能用于推断同一张图上的加速。",
                )
            )
    out.append(t("## Startup costs on D10", "## D10 启动成本"))
    out.append(
        t(
            "Cold n counts new worker pools. The single-card modes sometimes inherit the same pool. Ready includes allocation, validation and simulation warmup. Load and forward times are for the fixed reference card. Peak memory is in MiB per device as tracked by PyTorch.",
            "冷启动次数按新建副本池统计。几种单卡模式有时共享一个已预热的池。从启动到就绪包含设备分配、校验和仿真预热。加载与前向耗时取同一张参考卡。峰值显存为 PyTorch 统计的单卡 MiB。",
        )
    )
    out.append(
        table(
            [
                t("Mode", "模式"),
                t("Cold n", "冷启动数"),
                t("Ready", "启动至就绪"),
                t("Load", "加载"),
                t("First vision", "首次视觉"),
                t("Warm vision", "预热视觉"),
                t("Max MiB", "峰值 MiB"),
            ],
            [
                [
                    m,
                    s["cold_ready_ms"]["n"],
                    *[
                        triple(s[k])
                        for k in (
                            "cold_ready_ms",
                            "load_ms",
                            "first_forward_ms",
                            "warmup_ms",
                        )
                    ],
                    format_value(s["peak_mib"]["max"]),
                ]
                for m, s in results["measurements"]["D10"].items()
            ],
        )
    )
    if results["comparison_checks"]["all_started"]:
        out.append(t("## Within-trial differences on D10", "## 同组 D10 差值"))
        out.append(
            t(
                "B minus A on matched inputs, per trial. Positive values mean B took longer or saw a larger gap. These are paired differences, so the p95 column can differ from subtracting two p95 values.",
                "只对输入匹配的回合逐组计算 B 减 A，正值表示 B 更慢或间隔更大。差值的 p95 与两列 p95 直接相减可能不同。",
            )
        )
        pairs = []
        for a, b in zip(MODES, MODES[1:]):
            fields = ("turn_ms", "queue_ms", "returned_ms", "window_gap_max_ms")
            subset = [
                r for r in trials if r["case"] == "D10" and r["matched"] == "True"
            ]
            by = {m: {r["trial"]: r for r in subset if r["mode"] == m} for m in (a, b)}
            keys = by[a].keys() & by[b].keys()
            stats = []
            for f in fields:
                vals = [
                    float(by[b][i][f]) - float(by[a][i][f])
                    for i in keys
                    if by[b][i][f] and by[a][i][f]
                ]
                stats.append(
                    triple(ranks(vals))
                    + (f" (n={len(vals)})" if len(vals) != len(keys) else "")
                )
            pairs.append([a, b, len(keys), *stats])
        out.append(
            table(
                [
                    "A",
                    "B",
                    "n",
                    t("Turn", "转向"),
                    t("Queue", "排队"),
                    t("Response", "返回"),
                    t("Max gap", "最长间隔"),
                ],
                pairs,
            )
        )
    out.append(t("## Failures retained", "## 保留的失败"))
    for r in trials:
        if r["success"] != "True":
            out.append(f"- `{r['run']}` · `{r['errors']}`")
    out.append(
        t(
            "Rebuild with `python3 tools/tables.py`. The same command with `--check` verifies the documents without writing files.",
            "用 `python3 tools/tables.py` 从原始统计量重建表格。增加 `--check` 只核对文档，不写文件。",
        )
    )
    return "\n\n".join(out) + "\n"


def browser_table(folder, zh):
    """Use the original client clock for perceived latency, including the buffer."""

    def t(en, cn):
        return cn if zh else en

    labels = {
        "text": t("Keyboard", "回车改口"),
        "voice": t("Virtual mic", "虚拟麦克风"),
        "pause": t("Edit after resume", "恢复后改口"),
        "burst": t("Three edits", "连续改口三次"),
    }
    rows = []
    for path in sorted(folder.glob("*.json")):
        result = measure(json.loads(path.read_text())["sample"])
        voice = result["test"] == "voice"
        passed = result["speech_window_pass" if voice else "text_window_pass"]
        client = (
            result["speech"].get("client_release_to_turn_frame_ms")
            if voice
            else result["key_to_turn_frame_ms"].get("present")
        )
        window = result["window"]
        gaps = " / ".join(
            format_value(window[k]["max"]) for k in ("loaded", "draw", "presented")
        )
        label = labels[result["test"]]
        rows.append(
            [
                f"[{label}](data/browser/{path.name})",
                result.get("display_ms", "—"),
                format_value(result["action"]["commit_ms"]),
                format_value(result["physics_turn_ms"]),
                format_value(client),
                gaps,
                f"{window['n']} / {len(window['missing'])} / {len(window['missing_callbacks'])}",
                t("Pass", "通过") if passed else t("Fail", "失败"),
            ]
        )
    return table(
        [
            t("Input", "输入"),
            t("Buffer", "缓冲"),
            t("Commit", "交接"),
            t("Turn", "转向"),
            t("Visible", "呈现"),
            t("Max load / draw / callback gaps", "加载 / 绘制 / 回调最长间隔"),
            t("Frames / lost / missing callbacks", "帧数 / 缺帧 / 缺回调"),
            t("Window", "窗口"),
        ],
        rows,
    )


def refresh(check=True):
    results = json.loads((DATA / "results.json").read_text())
    with (DATA / "trials.csv").open(newline="") as f:
        trials = list(csv.DictReader(f))
    for zh in (False, True):
        suffix = ".zh-CN.md" if zh else ".md"
        page = ROOT / ("REFERENCE" + suffix)
        first, rest = page.read_text().split("<!-- summary:start -->")
        _, last = rest.split("<!-- summary:end -->")
        text = (
            first
            + "<!-- summary:start -->\n"
            + summary(results, zh)
            + "\n<!-- summary:end -->"
            + last
        )
        methods = ROOT / "docs" / ("MEASUREMENTS" + suffix)
        before, remainder = methods.read_text().split("<!-- browser:start -->")
        _, after = remainder.split("<!-- browser:end -->")
        browser = (
            before
            + "<!-- browser:start -->\n"
            + browser_table(DATA / "browser", zh)
            + "\n<!-- browser:end -->"
            + after
        )
        for path, new in (
            (page, text),
            (methods, browser),
            (DATA / ("schedules" + suffix), details(results, trials, zh)),
        ):
            if check:
                if not path.is_file() or new != path.read_text():
                    raise ValueError(f"Stale table: {path.relative_to(ROOT)}")
            else:
                path.write_text(new)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    options = p.parse_args()
    audit(DATA, strict=options.check)
    refresh(options.check)
