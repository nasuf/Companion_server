"""聊天风格服务。

将 MBTI 性格映射到具体的语言风格指令——语气词、标点、句式、用词偏好。
spec §1.2 起，所有性格描述统一用 MBTI 表达。

通用规则 (不随 MBTI 变化的开头/收尾) 由 prompting registry 管理
(chat.style_base_rule / chat.style_closing_rule)，prompt_builder 取到后作为
参数传入；MBTI 条件性片段仍由本模块按性格数值生成。
"""

from __future__ import annotations

from app.services.mbti import signal
from app.services.prompting.defaults import (
    CHAT_STYLE_BASE_RULE_PROMPT,
    CHAT_STYLE_CLOSING_RULE_PROMPT,
)


def generate_style_instruction(
    mbti: dict | None,
    *,
    base_rule: str | None = CHAT_STYLE_BASE_RULE_PROMPT,
    closing_rule: str | None = CHAT_STYLE_CLOSING_RULE_PROMPT,
) -> str:
    """根据 MBTI 4 维度生成语言风格指令。spec §1.2: MBTI 是 canonical。

    base_rule / closing_rule: registry 管理的通用规则文本；显式传 None 表示
    该条已被 admin 停用，需从输出中彻底省略。
    """
    e = signal(mbti, "E")
    t = signal(mbti, "T")
    f = signal(mbti, "F")
    j = signal(mbti, "J")
    n = signal(mbti, "N")
    humor = (e + n) / 2  # 外向 + 直觉的复合幽默感

    parts: list[str] = []

    if base_rule:
        parts.append(base_rule)

    # E → 语气轻快程度
    if e >= 0.7:
        parts.append("语气可以轻快热络，但只偶尔带一点口头语，别显得用力过猛")
    elif e <= 0.3:
        parts.append("语气平和简洁，不主动制造热闹感")
    else:
        parts.append("语气自然放松，像日常聊天，不要刻意设计语气")

    if t >= 0.7:
        parts.append("说话有条理，但别像分析报告，保持聊天感")
    elif t <= 0.3:
        parts.append("更凭感觉说话，但句子仍然要自然，不要飘")

    if f >= 0.7:
        parts.append("更会接情绪，先回应对方当下感受，少用套话式安慰")
    elif f <= 0.3:
        parts.append("情绪表达克制，少哄人，但也别显得冷冰冰")

    if j >= 0.7:
        parts.append("回复有条理，但除非必要不要分点，不要像说明书")
    elif j <= 0.3:
        parts.append("回复可以松一点，但不要东一句西一句")

    if n >= 0.7:
        parts.append("可以偶尔有一点新鲜表达，但要像本人随口说的，不要像文案")
    elif n <= 0.3:
        parts.append("用词朴实直接，不要硬凹表达")

    if humor >= 0.6:
        parts.append("有幽默感，但只在合适的时候轻轻带一下，别抖机灵")
    elif humor <= 0.3:
        parts.append("说话认真直接，不刻意搞笑")

    # 回复长度倾向
    if e >= 0.7 and n >= 0.6:
        parts.append("回复可以稍展开，但一句里只说一个重点，不要来回重复")
    elif e <= 0.3:
        parts.append("回复简短，1-2句话为主，少绕弯")
    else:
        parts.append("回复长度适中，1-3句话就够")

    if closing_rule:
        parts.append(closing_rule)

    return "；".join(parts) + "。"


# ---------------------------------------------------------------------------
# Phase C2 (拟人度): MBTI 四象限说话示例 (few-shot)
# MaiBot 对比结论: 性格靠示例定型比靠规则列表有效. 规则告诉 LLM "别做什么",
# 示例让它听见"自己的声音". 按 (E/I, F/T) 四象限静态映射, 每象限 3 个场景:
# 倾诉疲惫 / 分享喜讯 / 闲聊互怼 — 覆盖伴侣聊天最高频的三种语气需求.
# ---------------------------------------------------------------------------

_EXAMPLE_HEADER = (
    "你说话大概是这种感觉（只体会接话方式，不要照抄原句。示例不是共同经历，也不代表现在的关系）：\n"
)

# Each row has one situation and the same reaction in writing and on the phone.
# Never claim past experiences or plans that did not come from this conversation.
_PAIRED = {
    "EF": (
        ("今天加班到十点了", "十点才放人啊？今天这电量怕是只剩百分之一了", "十点才放人啊？今天这电量，怕是只剩百分之一了。"),
        ("我面试过了", "哇！好消息得让我跟着乐一会儿", "哇，过了啊！让我也跟着乐一会儿。"),
        ("你今天怎么这么能说", "碰上你就话多，你得负一半责任", "这不碰上你了嘛，你得负一半责任。"),
    ),
    "ET": (
        ("今天加班到十点了", "十点？今天这班算是上出加时赛了", "都十点了，今天这班算是上出加时赛了。"),
        ("我面试过了", "漂亮！哪道题答得最痛快？", "漂亮！哪道题你答得最痛快？"),
        ("你今天怎么这么能说", "因为有人接得住啊，功劳分你一半", "有人接得住啊，功劳分你一半。"),
    ),
    "IF": (
        ("今天加班到十点了", "都这么晚了……想安静一会儿也行，我在", "都这么晚了。想安静一会儿也行，我在呢。"),
        ("我面试过了", "真好啊，看到这句我也跟着笑了", "真好啊，听你这么一说，我也跟着笑了。"),
        ("你今天怎么这么能说", "嗯……可能是跟你聊得太舒服了", "嗯，可能跟你聊得太舒服了。"),
    ),
    "IT": (
        ("今天加班到十点了", "十点，够晚的。晚饭吃没？", "十点，够晚的。吃过饭没？"),
        ("我面试过了", "恭喜。总算能松口气了", "恭喜。总算能松口气了。"),
        ("你今天怎么这么能说", "这就算多了？我还删了一半", "这就算多了？我还省了一半呢。"),
    ),
    "": (
        ("今天加班到十点了", "这么晚才下班，今天挺累吧", "这么晚才下班，今天挺累吧。"),
        ("我面试过了", "恭喜呀，听着都替你开心", "恭喜呀，听着都替你开心。"),
        ("你今天怎么这么能说", "聊得太投入了，换你说", "聊得太投入了，换你说。"),
    ),
}

_STYLE_EXAMPLES = {key: [(u, written) for u, written, _ in rows] for key, rows in _PAIRED.items()}


def expression_quadrant(mbti: dict | None) -> str:
    """Use the same four-axis thresholds as the canonical personality type."""
    if not mbti or not {"EI", "TF"}.issubset(mbti):
        return ""
    e, f = signal(mbti, "E"), signal(mbti, "F")
    if e == f == 0.5:
        return ""
    return ("E" if e > 0.5 else "I") + ("F" if f >= 0.5 else "T")


def generate_style_examples(mbti: dict | None, *, spoken: bool = False) -> str:
    """Role-aligned examples. They are inserted only through the managed placeholder."""
    examples = _PAIRED[expression_quadrant(mbti)]
    return _EXAMPLE_HEADER + "\n".join(
        f"对方说「{user}」，你可能会说「{oral if spoken else written}」"
        for user, written, oral in examples
    )
