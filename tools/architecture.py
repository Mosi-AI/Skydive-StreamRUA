"""Author the two self-contained, network-free SVG documents."""

from pathlib import Path
from html import escape
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.traces import TRACE_DIR, load

paper = "#f7f6f2"
ink = "#232422"
accent = "#bd432b"
teal = "#266460"
sub = "#505550"
line = "#c8cac2"
muted = "#676963"
dark = "#292f2d"
gold = "#fae5da"
jade = "#dcece6"
W, H = 1500, 1000
trace = load("D08", TRACE_DIR)
events = trace["events"]
cmd = {e["version"]: e["step"] for e in events if e["event"] == "command"}
accept = {e["version"]: e["step"] + 1 for e in events if e["event"] == "handover"}
assert sorted(accept) == [1, 3] and [
    e["version"] for e in events if e["event"] == "receipt" and e["kind"] == "command"
] == [1, 3, 2]
assert not any(r["version"] == 2 for r in trace["steps"])
assert any(e["event"] == "discard" and e["version"] == 2 for e in events)
assert any(e["event"] == "injection_begin" and e["version"] == 2 for e in events)


def out(s):
    doc.append(s)


def tr(en, cn):
    return cn if zh else en


def title(en, cn):
    out(f'<title id="title">Skydive StreamRUA · {escape(tr(en, cn))}</title>')


def desc(en, cn):
    out(f'<desc id="summary">{escape(tr(en, cn))}</desc>')


def p(d, stroke=ink, w=2, fill="none", other=""):
    out(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{w}"{other}/>')


def rule(x1, y1, x2, y2, color=line, w=1.5):
    p(f"M{x1} {y1}H{x2}" if y1 == y2 else f"M{x1} {y1}L{x2} {y2}", color, w)


def dot(x, y, r, c, stroke="none", w=0):
    out(
        f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{stroke}" stroke-width="{w}"/>'
    )


def rect(x, y, w, h, r, fill, stroke="none", sw=0):
    out(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    )


def txt(
    x,
    y,
    en,
    cn="",
    size=20,
    weight=400,
    color=ink,
    face="plain",
    anchor="start",
    tracking=0,
    extra="",
):
    s = tr(en, cn) if cn else en
    t = f' letter-spacing="{tracking}"' if tracking else ""
    out(
        f'<text class="{face}" x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}"{t}{extra}>{escape(s)}</text>'
    )


def arrow(x, y, u, col=ink, w=2.5):
    rule(x, y, u - 5, y, col, w)
    p(f"M{u - 13} {y - 6}L{u} {y}L{u - 13} {y + 6}Z", "none", 0, col)


def start(x, y):
    out(f'<g transform="translate({x} {y})">')


def end():
    out("</g>")


def section(x, y, idx, en, cn):
    txt(x, y, idx, size=19, weight=700, color=accent, face="mono")
    rule(x + 39, y - 16, x + 39, y + 2, line, 2)
    txt(x + 55, y, en, cn, 20, 700, ink, "plain", "start", 1 if zh else 0.5)


def body(x, y, en, cn):
    txt(x, y, en, cn, 20, 400, sub)


def headline(x, y, en, cn):
    txt(x, y, en, cn, 25, 700, ink)


def chip(x, y, n, c):
    start(x, y)
    rect(3, 3, 43, 43, 5, "none", c, 2.1)
    p(
        "".join(f"M{i} 0v-3M{i} 49v3M0 {i}h-3M49 {i}h3" for i in (10, 20, 30, 40)),
        c,
        2.3,
    )
    rect(8, 8, 33, 33, 3, jade if c == teal else gold)
    txt(24.5, 32.5, str(n), size=22, weight=700, color=c, face="mono", anchor="middle")
    end()


def camera(x, y):
    start(x, y)
    p("M0 12V2H11 M39 2H50V12 M0 36V46H11 M39 46H50V36", teal, 2.6)
    rect(7, 10, 36, 28, 4, jade, teal, 2.25)
    dot(25, 24, 8, paper, teal, 2.25)
    dot(25, 24, 3, teal)
    dot(38, 15, 1.7, teal)
    end()


def speech(x, y):
    start(x, y)
    p(
        "M6 2H44Q50 2 50 8V33Q50 39 44 39H23L11 48V39H6Q0 39 0 33V8Q0 2 6 2Z",
        accent,
        2.35,
        gold,
    )
    p("M10 18v6M16 15v12M22 9v23M28 14v13M34 12v17M40 19v4", accent, 2.6)
    end()


def join(x, y):
    start(x, y)
    p("M0 39H14C34 39 25 9 48 9H56", teal, 3.2)
    p("M14 39H54", muted, 1.7, "none", ' stroke-dasharray="3 5"')
    dot(14, 39, 5, paper, teal, 2.5)
    dot(48, 9, 5, paper, teal, 2.5)
    end()


def boundary(x, y):
    start(x, y)
    p("M2 44V3H49V44 M10 44H-4M42 44H56", accent, 2.4)
    p("M11 13H39V23H11Z", accent, 2, gold)
    p("M14 23L21 13M24 23L31 13M34 23L39 16", accent, 2)
    p("M25 43V31M20 36L25 30L30 36", accent, 2.5)
    end()


def gripper(x, y):
    start(x, y)
    p("M14 1V9H37V1", teal, 2.5)
    rect(2, 10, 47, 14, 3, jade, teal, 2.5)
    p("M6 25V43H14V35M45 25V43H37V35", teal, 2.8)
    rect(19, 31, 13, 18, 1, paper, teal, 2.1)
    end()


def render():
    out(
        f'<svg xmlns="http://www.w3.org/2000/svg" xml:lang="{tr("en", "zh-CN")}" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="title summary" stroke-linecap="round" stroke-linejoin="round">'
    )
    title("Four-GPU control architecture", "四卡流式控制架构")
    desc(
        "Independent LIBERO and MuJoCo simulation. Camera frames and local commands feed four pretrained replicas. Only the latest validated action can take over at a control tick. Example D08 intentionally delays the second result.",
        "独立的 LIBERO 与 MuJoCo 仿真项目。四份预热模型并行复核画面和处理改口，最新动作通过校验后才在控制周期边界接管。示例 D08 人为延迟了第二次结果。",
    )
    out("""<style>
    .plain{font-family:Arial,'Helvetica Neue','DejaVu Sans','PingFang SC','Microsoft YaHei','Noto Sans CJK SC','WenQuanYi Zen Hei',sans-serif}
    .mono{font-family:'SFMono-Regular',Consolas,'DejaVu Sans Mono',monospace}
    .brand{font-family:Georgia,'Times New Roman','DejaVu Serif',serif}
  </style>""")
    rect(0, 0, W, H, 0, paper)
    out('<g id="heading">')
    txt(47, 68, "Skydive StreamRUA", size=44, weight=700, face="brand", tracking=-1.7)
    p("M52 80Q139 73 231 80", accent, 3.2)
    txt(
        1452,
        39,
        "Streaming control architecture",
        "流式控制架构",
        25,
        700,
        ink,
        anchor="end",
    )
    txt(
        1452,
        73,
        "stream-4    /    4 × RTX 4090    /    BF16",
        size=18,
        weight=500,
        color=teal,
        face="mono",
        anchor="end",
    )
    rule(48, 100, 1452, 100, ink, 2)
    end()

    out('<g id="inputs">')
    section(48, 140, "01", "LIVE INPUTS", "持续输入")
    camera(50, 178)
    headline(121, 194, "LIBERO + MuJoCo", "LIBERO + MuJoCo")
    body(121, 224, "640 × 480 RGB each tick", "每步采集 640 × 480 彩色图")
    body(121, 252, "Two crops per inference", "推理时另取两张候选物特写")
    speech(50, 302)
    headline(121, 318, "Text or local speech", "文字或本地语音")
    body(121, 348, "Show partial ASR text.", "局部转写只更新字幕。")
    body(121, 376, "Submit only final text.", "文字或语音定稿才提交。")
    end()

    out('<g id="replicas">')
    section(493, 140, "02", "Fast-RUA-4B-SFT", "Fast-RUA-4B-SFT")
    txt(919, 140, "4 warm replicas", "四份预热副本", 18, 500, muted, anchor="end")
    chip(495, 182, 0, teal)
    chip(559, 182, 1, teal)
    headline(633, 194, "Visual review", "视觉复核")
    body(633, 224, "Alternate on fresh frames.", "运动中新帧交替送检。")
    body(633, 252, "Keep the newest frame.", "积压时仅保留最新帧。")
    chip(495, 306, 2, accent)
    chip(559, 306, 3, accent)
    headline(633, 318, "Arm programs", "生成机械臂动作")
    body(633, 348, "Select a visual goal.", "根据图像和指令选目标。")
    body(633, 376, "Stream XYZ and grip calls.", "逐行生成 XYZ 和夹爪指令。")
    end()

    out('<g id="validation">')
    section(1016, 140, "03", "CPU VALIDATION", "CPU 校验")
    headline(1016, 194, "Check the target and grip", "核对目标和夹持状态")
    body(
        1016,
        224,
        "Conflicts trigger another review.",
        "有冲突就再次复核，未确认前禁止抓放。",
    )
    body(1016, 252, "Reviews cannot change the plan.", "后台复核无权替换执行计划。")
    headline(1016, 318, "Validate the first waypoint", "校验最新请求的首个航点")
    body(
        1016,
        348,
        "Check version, score, age, reach and grip.",
        "检查版本、分数、时效、可达性和夹持。",
    )
    body(
        1016,
        376,
        "Check each later call before execution.",
        "逐行检查后续动作，再交给控制器。",
    )
    end()

    out('<g id="routes">')
    arrow(405, 202, 473, teal)
    p("M432 202V312Q432 326 446 326H459", teal, 2.3)
    dot(432, 202, 4, teal)
    arrow(451, 326, 473, teal)
    arrow(405, 350, 473, accent)
    arrow(933, 202, 994, teal)
    arrow(933, 326, 994, accent)
    end()

    out('<g id="pause">')
    rule(48, 402, 1452, 402, line)
    rect(57, 427, 10, 29, 2, accent)
    rect(74, 427, 10, 29, 2, accent)
    txt(121, 449, "Pause button", "显式暂停键", 23, 700, accent)
    rule(314, 441, 425, 441, accent, 2)
    txt(
        703,
        448,
        "Bypass inference and pause on the next tick",
        "绕过模型推理，在下一控制周期生效",
        21,
        500,
        accent,
        anchor="middle",
    )
    arrow(960, 441, 994, accent, 2)
    txt(
        1016,
        449,
        "Hold position and keep the grip.",
        "受控停下，保持夹持。",
        22,
        700,
        ink,
    )
    rule(48, 479, 1452, 479, ink, 2)
    end()

    out('<g id="double-buffer">')
    section(48, 523, "04", "DOUBLE BUFFER", "双缓冲交接")
    txt(
        1452,
        523,
        "D08   /   Injected delay on v2. Event order only.",
        "D08   /   人为延迟 v2 结果，间距仅表示事件先后。",
        19,
        500,
        muted,
        anchor="end",
    )
    txt(48, 600, "Requested", "最新请求", 23, 700, accent)
    txt(48, 696, "Executing", "正在执行", 23, 700, teal)
    arrow(241, 592, 1438, accent, 3.2)
    for x, txt_en, txt_cn in [
        (243, "v1   Juice", "v1   橙汁"),
        (477, f"v2   Milk · step {cmd[2]}", f"v2   牛奶   第 {cmd[2]} 步"),
        (736, f"v3   Juice · step {cmd[3]}", f"v3   橙汁   第 {cmd[3]} 步"),
    ]:
        dot(x, 592, 7, paper, accent, 3.3)
        txt(x - 5, 571, txt_en, txt_cn, 21, 700, ink)
    p(
        "M477 601V626Q477 640 491 640H556 M866 640H946",
        accent,
        2.3,
        "none",
        ' stroke-dasharray="5 6"',
    )
    txt(
        711,
        647,
        "Late v2 result discarded",
        "迟到的 v2 结果被丢弃",
        20,
        600,
        accent,
        anchor="middle",
    )
    p("M958 633L972 647M958 647L972 633", accent, 3)
    txt(1104, 571, "v3 passes validation", "v3 通过校验", 21, 700, ink)
    dot(1109, 592, 7, accent)
    rule(1109, 601, 1109, 676, teal, 2.8)
    p("M1102 669L1109 682L1116 669Z", "none", 0, teal)
    txt(1130, 647, "Control tick", "控制周期边界", 19, 500, teal)
    arrow(243, 688, 1438, teal, 4)
    dot(243, 688, 7, teal)
    dot(1109, 688, 8, paper, teal, 3.4)
    txt(
        238,
        726,
        "v1 keeps moving along the reversible path.",
        "新请求等待处理时，v1 持续沿可逆轨迹运动。",
        21,
        600,
        teal,
    )
    txt(
        1099,
        726,
        f"v3 takes over at step {accept[3]}.",
        f"第 {accept[3]} 步起只提交 v3 动作。",
        21,
        600,
        teal,
    )
    rule(48, 755, 1452, 755, line)
    end()

    out('<g id="controller">')
    join(48, 783)
    headline(120, 804, "Continuous handover", "连续交接")
    body(120, 835, "Blend from measured position,", "换轨时从当前末端位置、速度、")
    body(120, 863, "velocity and acceleration.", "加速度做五次多项式接续。")
    boundary(494, 783)
    headline(568, 804, "Grasp and release", "抓放边界")
    body(568, 835, "Block unconfirmed actions.", "结果待定或复核冲突时禁止抓放。")
    body(568, 863, "Stop at the braking limit.", "制动余量不足时受控停下。")
    gripper(1017, 782)
    headline(1091, 804, "One physics thread", "单线程推进仿真")
    body(1091, 835, "7D OSC_POSE at 20 Hz.", "20 Hz 输出七维 OSC_POSE。")
    body(1091, 863, "Only one plan drives the arm.", "只有执行版本可提交控制量。")
    rule(48, 892, 1452, 892, ink, 1.8)
    end()

    out('<g id="scope">')
    txt(48, 930, "Simulator state", "仿真真值辅助", 20, 700)
    txt(
        324,
        930,
        "MuJoCo provides crop boxes, coordinates and contacts. The prompt includes examples and calibrated heights.",
        "MuJoCo 提供裁剪框、坐标和接触证据。动作提示词含标定高度和另一组坐标的示例。",
        20,
        400,
        sub,
    )
    txt(48, 968, "Inference setup", "推理配置", 20, 700)
    txt(
        324,
        968,
        "CUDA Graphs run on fresh inputs. Only the fixed motion prefix reuses KV and recurrent states across requests.",
        "CUDA Graph 处理最新输入。仅复用动作提示词固定前缀的 KV 和递归状态，图像和坐标每次重算。",
        20,
        400,
        sub,
    )
    end()
    out("</svg>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    for zh in (False, True):
        doc = []
        render()
        (output / ("architecture" + (".zh" if zh else "") + ".svg")).write_text(
            "\n".join(doc) + "\n", encoding="utf8"
        )
