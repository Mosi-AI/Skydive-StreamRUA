"""The full text boundary between the session and the model.

No planner below inspects user text. The first model answer is forwarded to
the second call verbatim. The only state sentence describes the gripper's
last measured load, addressed by the model's own last CLOSE.
"""

import re

VISUAL = """You are helping a robot understand an order. The image shows the current table. Below are visual details from the start, each letter labels the photo on its RIGHT. Match the user's words to these labels. Answer with the requested item then its destination, two capital letters only, separated by a space. Use the most recent request to revise earlier ones. A change of item keeps the previous destination unless explicitly changed. If asked to put the held item back at its original place, repeat its own letter twice. If the request is unclear reply Q. Do not plan the arm sequence here.
"""
MOTION = """Control a simulated Panda gripper. The camera assigned a letter to each visual address. The goal is a pair of letters. The first is the requested item and the second is its destination. If holding a different item put it back at its own address before doing the requested job. A repeated letter means return the item to its own original location.
Write a complete motion program. One call per line. No commentary. MOVE <letter> <z> moves directly to the visual address at absolute gripper height z in mm. CLOSE closes, OPEN opens, END finishes. Downward movement is force limited. Clear 220 mm before moving sideways. Grasp upright packages in the 90 to 110 mm range. Clear vertically after closing and opening.
Examples with unrelated labels:
Hand open, goal T X:
MOVE T 240
MOVE T 100
CLOSE
MOVE T 280
MOVE X 280
MOVE X 110
OPEN
MOVE X 280
END

Holding V, goal V Z:
MOVE V 279
MOVE Z 279
MOVE Z 110
OPEN
MOVE Z 270
END

Holding K, goal K K:
MOVE K 278
MOVE K 95
OPEN
MOVE K 265
END

Holding R, goal Y W:
MOVE R 270
MOVE R 96
OPEN
MOVE R 263
MOVE Y 250
MOVE Y 99
CLOSE
MOVE Y 275
MOVE W 275
MOVE W 110
OPEN
MOVE W 270
END

Hand open, goal M N:
MOVE M 243
MOVE M 98
CLOSE
MOVE M 280
MOVE N 280
MOVE N 112
OPEN
MOVE N 270
END"""


def question(messages, hand):
    grip = f"holding {hand}" if hand else "open and empty"
    context = "".join("Previous user request: " + t + "\n" for t in messages[-4:-1])
    return VISUAL + f"Gripper: {grip}.\n" + context + "User: " + messages[-1]


def validate_goal(answer, labels):
    result = answer.strip()
    if result == "Q":
        return result
    if not re.fullmatch("[A-Z] +[A-Z]", result) or not all(
        k in labels for k in result.split()
    ):
        raise ValueError("Expected two visible addresses or Q")
    return result


def motion(goal, hand):
    grip = f"Holding {hand}" if hand else "Hand open"
    return MOTION + f"\n\n{grip}, goal {goal}:"


RESOLVE_V1 = """请将用户最后的要求写成独立完整的一句操作指令。根据上下文保留最新物品和目的地。更换物品时沿用前一目的地。放回原位是放回最初位置。只输出指令，无法确定时输出 Q。
"""
RESOLVE = """请阅读按时间顺序排列的用户对话，把最后的要求改写成一句独立完整的机械臂操作指令。区分物品的指代与目的地的指代。若用户只更换物品，沿用最近明确的目的地，即使用户又选回了之前提过的物品。只有明确要求放回原处时才把目的地改为原位。只输出指令，无法确定时输出 Q。
"""
TRANSFER = """Plan the minimum transfers. A gripper can carry only one item. BACK X returns X to its original spot. SEND X Y puts X at Y. To deliver a different item, first return what is in the hand. Do not return an item if the user wants it delivered. If the requested destination equals the item, only return that item. Output only the commands separated by commas.
Holding nothing. Request M to U. Plan: SEND M U
Holding S. Request V to Z. Plan: BACK S, SEND V Z
Holding W. Request W to Z. Plan: SEND W Z
Holding P. Request P to P. Plan: BACK P
Holding J. Request M to N. Plan: BACK J, SEND M N
"""
ARM = """You operate a Franka arm. Translate your own transfer plan into the complete sequence of robot calls. BACK X means put the item being held back at original address X. SEND X Y means get X and put it into Y. Use letters verbatim. The arm remembers locations by letter. Write only calls, one per line.
MOVE <letter> <z> moves to that visual address at absolute height z in mm. CLOSE closes. OPEN opens. END ends. Downward motion stops on support. Maintain grip while moving. Stay above 220 mm during horizontal travel. Clear vertically after each grip and release. For an upright carton the fingers can grasp at 90 to 110 mm.
Examples in a different scene:
Hand open, plan SEND T X:
MOVE T 240
MOVE T 100
CLOSE
MOVE T 280
MOVE X 280
MOVE X 110
OPEN
MOVE X 280
END

Holding K, plan BACK K:
MOVE K 278
MOVE K 95
OPEN
MOVE K 265
END

Holding R, plan BACK R, SEND Y W:
MOVE R 270
MOVE R 96
OPEN
MOVE R 263
MOVE Y 250
MOVE Y 99
CLOSE
MOVE Y 275
MOVE W 275
MOVE W 110
OPEN
MOVE W 270
END

Hand open, plan SEND M N:
MOVE M 243
MOVE M 98
CLOSE
MOVE M 280
MOVE N 280
MOVE N 112
OPEN
MOVE N 270
END"""


def resolve(messages, revision=2):
    return (
        (RESOLVE if revision == 2 else RESOLVE_V1)
        + "".join("用户说 " + s + "\n" for s in messages[-4:])
        + "最新指令"
    )


def plan(goal, hand):
    source, destination = goal.split()
    return (
        TRANSFER
        + f"Holding {hand or 'nothing'}. Request {source} to {destination}. Plan:"
    )


def check_plan(text, goal, hand):
    """Reject an impossible or inconsistent transfer. Never supply a replacement."""
    rest = hand
    commands = text.strip().split(", ")
    if not 1 <= len(commands) <= 2:
        raise ValueError("Expected one or two transfers")
    src, dst = goal.split()
    for i, command in enumerate(commands):
        if re.fullmatch("BACK [A-Z]", command):
            if command[-1] != rest:
                raise ValueError("Return conflicts with finger reading")
            if (i + 1 < len(commands) and (src == rest or src == dst)) or i > 0:
                raise ValueError("Unnecessary return")
            rest = None
        elif re.fullmatch("SEND [A-Z] [A-Z]", command):
            if i + 1 != len(commands) or src == dst:
                raise ValueError("Extraneous delivery")
            if rest and rest != command[-3]:
                raise ValueError("Requested grasp with a full hand")
            rest = None
        else:
            raise ValueError("Unrecognized transfer")
    last = commands[-1].split()
    if last[1] != src or last[-1] != dst:
        raise ValueError("Transfer disagrees with the visual decision")
    return text.strip()


def planned_motion(transfer, hand):
    grip = f"Holding {hand}" if hand else "Hand open"
    return ARM + f"\n\n{grip}, plan {transfer}:"
