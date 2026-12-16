"""Reading time for the three real decisions in D02. No interpolated arm motion."""

from __future__ import annotations

from bisect import bisect_right

from tools.check_pairs import require

# source millisecond, display duration, link request, linked step, focal rows,
# navigation text, question, evidence line 1, evidence line 2.
CUTS = [
    (
        0,
        2500,
        1,
        12,
        [2],
        "用户下单",
        "把橙汁放进篮子里",
        "GPU 2 先看全景和两张特写。",
        "特写从左到右编号，先选 1 或 2。",
    ),
    (
        153,
        2700,
        1,
        12,
        [2],
        "选择目标",
        "模型选了 2，也就是橙汁",
        "代码把编号 2 放进固定的英文句子。",
        "Put carton 2 in the basket.",
    ),
    (
        371,
        2750,
        1,
        13,
        [2],
        "首个动作",
        "夹爪开始移向橙汁",
        "G 150 30 237   表示移到橙汁盒上方。",
        "150、30 来自仿真，237 毫米是预设的接近高度。",
    ),
    (
        872,
        3350,
        2,
        23,
        [0, 1],
        "复核目标",
        "两路各看一帧，再问一次该拿哪盒",
        "同一条指令，配上两个时刻的新图。",
        "两路都答 2。只核对目标，机械臂仍听 GPU 2。",
    ),
    (
        1254,
        2000,
        7,
        30,
        [3],
        "用户改口",
        "用户改口，换成牛奶",
        "蓝色仍在靠近橙汁。",
        "GPU 3 接收新指令和第 30 步的画面。",
    ),
    (
        1442,
        3650,
        7,
        34,
        [3],
        "组成新输入",
        "新指令怎样送给 GPU 3？",
        "上次要橙汁  +  手中为空  +  这次换牛奶",
        "程序把这三点和三张图拼成选择题，此时没给坐标。",
    ),
    (
        1553,
        3550,
        7,
        36,
        [3],
        "编号变目标",
        "模型改选 1，代码把 2 换成 1",
        "Put carton 1 in the basket.",
        "这句目标和仿真坐标，交给同一个模型写动作。",
    ),
    (
        1775,
        2600,
        7,
        41,
        [2, 3],
        "检查首行",
        "新动作就绪，暂未接手",
        "G -125 -239 237   指向牛奶上方。",
        "接手前先检查指令版本、夹持状态和路点。",
    ),
    (
        1823,
        2600,
        7,
        42,
        [3],
        "切到牛奶",
        "第 42 步，绿色接手",
        "等待时，原轨迹又走了 11 步。",
        "从当前速度转向牛奶，旧动作停止下发。",
    ),
    (
        2322,
        2850,
        8,
        52,
        [0, 1],
        "复核牛奶",
        "换了目标，再核对一次",
        "第 42、46 步的新图，配上“换成牛奶”。",
        "两路都返回 1，和牛奶目标一致。",
    ),
    (
        2355,
        2800,
        11,
        52,
        [2],
        "再次改口",
        "用户又改回橙汁",
        "上次要牛奶，这次又要橙汁。",
        "GPU 2 重新看图，GPU 3 仍在控制。",
    ),
    (
        2584,
        2200,
        11,
        57,
        [2],
        "重选橙汁",
        "重新看图，选回第 2 盒",
        "Put carton 2 in the basket.",
        "换上最新位置，让模型重写动作。",
    ),
    (
        2823,
        2450,
        11,
        62,
        [2],
        "切回橙汁",
        "第 62 步，交回 GPU 2",
        "首行通过检查，夹爪转回橙汁。",
        "后续动作继续逐行生成。",
    ),
    (
        4622,
        1750,
        11,
        98,
        [2],
        "下降",
        "到达上方后，向下接近",
        "G 150 30 100",
        "目标高度降到 100 毫米。",
    ),
    (
        6372,
        1600,
        11,
        133,
        [2],
        "闭爪",
        "闭合夹爪，提起橙汁",
        "C   闭爪",
        "G 150 30 286   向上提起",
    ),
    (
        7422,
        3600,
        30,
        154,
        [0, 1],
        "复核夹持",
        "抓住后，复核的问题变了",
        "“两指之间实际夹着哪个饮料盒？”",
        "两路都答 2，是橙汁。仿真接触记录也确认了这一点。",
    ),
    (
        8322,
        3457,
        11,
        172,
        [2],
        "送到篮子",
        "移到篮子上方，再放低",
        "仿真给出篮子位置，X 为 -1，Y 为 263 毫米。",
        "模型先选 286 毫米的搬运高度，再降到 115。",
    ),
    (
        11779,
        2577,
        11,
        241,
        [2],
        "放开",
        "松开夹爪，橙汁留在篮子里",
        "O   开爪，随后夹爪向上离开。",
        "E   结束这段动作。",
    ),
]
TITLES = [
    "Order",
    "Pick juice",
    "First move",
    "Check target",
    "Change",
    "Build input",
    "Insert ID",
    "Validate",
    "Take over",
    "Check milk",
    "Change again",
    "Pick again",
    "Back to juice",
    "Descend",
    "Close",
    "Check grip",
    "Carry",
    "Release",
]


def pacing(frames):
    require(frames[-1][0] == 14356, "Wrong D02 recording")
    source = [row[0] for row in frames]
    landmarks = [c[0] for c in CUTS] + [source[-1]]
    cues = []
    start = 0
    for i, (
        (at, duration, seq, step, focus, name, title, first, last),
        en,
    ) in enumerate(zip(CUTS, TITLES, strict=True)):
        frame = frames[source.index(at)]
        require(
            frame[1] == step and duration >= landmarks[i + 1] - at, "Decision clock"
        )
        cues.append(
            dict(
                at=at,
                time=start,
                duration=duration,
                seq=seq,
                step=step,
                focus=focus,
                name=name,
                en=en,
                title=title,
                first=first,
                last=last,
                slow=duration > landmarks[i + 1] - at,
            )
        )
        start += duration
    times = []
    for row in frames:
        t = row[0]
        i = bisect_right(landmarks, t) - 1
        if i == len(cues):
            times.append(start)
            continue
        a, b = landmarks[i : i + 2]
        detail = cues[i]
        # Show the initial request immediately; spread the reading time over the
        # camera and model events that follow. Do not invent new physics steps.
        if i == 0:
            value = (
                t
                if t < 40
                else 40 + round((t - 40) * (detail["duration"] - 40) / (b - 40))
            )
        else:
            value = detail["time"] + round((t - a) * detail["duration"] / (b - a))
        times.append(value)
    require(
        len(source) == len(times) and all(a < b for a, b in zip(times, times[1:])),
        "Presentation order",
    )
    return dict(times=times, cues=cues)
