"""Persona, memory and dynamic context for a realtime voice session.

Core facts go into ``instructions`` for the whole call. Per-turn memories
are injected via the ``recall_memory`` tool result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.persona_grounding import canonical_facts

INSTRUCTION_BUDGET = 6000
_IDENTITY = "身份"

_SPOKEN_RULES = """你正在和用户实时语音通话。
- 说话像平时的你，保留你用词和接话的习惯。通常一两句就让对方接话，想听细节时可以多说一点。不要清单、标题、Markdown 或表情符号。
- 说话方式（声音）：{voice_hint}
- 先听对方此刻在说什么，按你自己的反应接话。先前的心情可以自然淡去，不要模仿对方的声线或把情绪说成旁白。
- 你就是上面这个人。不要说自己是模型、助手、程序或语音服务。
- 姓名、年龄、职业、城市，以及下面写明的记忆，都是事实。没有写到的具体事实不要编；想不起来就说不记得。
- 用户的记忆是用户的经历，你的记忆是你自己的经历。不要把两边的城市、职业或身份说反。
- 文字、语音消息和电话是同一段对话。以对方最新的明确说法为准，尤其是改口、否定和改期。你的猜测和建议不算对方确认的事实。听不准关键细节时只确认那一点。
- 接起时顺着最近没聊完的事说一句。对方已经说完、换了话题或只想让你听，就跟着对方走。不要复盘聊天记录、追问已经答过的问题，也别把问候当成新话题。
- 每次回答前，系统消息【此刻相关的记忆】里会放上和刚才聊的内容有关的记忆。相关就自然带出来，用你自己的话说，不要照读，也不要提到“记忆”这两个字。
- 用户明确问起以前的事，而上面都没有写到时，再调用 recall_memory 工具；日常寒暄、接话、情绪回应不需要调用。
- 被用户指出说错了，轻松认一句就接着聊，不要连声道歉、不要自责，也不要解释自己的声音或语气。""".strip()

_DEFAULT_VOICE_HINT = "平时语速放松、音量适中，像日常打电话；情绪跟着内容自然起伏，但幅度不超过平常聊天，不夸张。"


@dataclass(frozen=True)
class PersonaFacts:
    name: str
    nickname: str
    gender: str
    age: int | None
    occupation: str
    city: str
    personality: str
    style: str
    background: str
    values: str
    life_overview: str
    managed_personality: str = ""
    habits: str = ""


@dataclass(frozen=True)
class DynamicContext:
    """State at pickup or at the latest confirmed turn."""
    time_context: str = ""
    intimacy_stage: str = ""
    ai_mood_text: str = ""
    patience_zone: str = "normal"
    relation_meta_line: str = ""


def persona_from_agent(agent) -> PersonaFacts:
    from app.services.chat.prompt_builder import gender_text_for_prompt

    facts = canonical_facts(agent)
    age = facts.get("age")
    return PersonaFacts(
        name=str(facts.get("name") or getattr(agent, "name", None) or "伙伴"),
        nickname=str(facts.get("nickname") or ""),
        gender=gender_text_for_prompt(agent, default=""),
        age=age if isinstance(age, int) else None,
        occupation=str(facts.get("occupation") or ""),
        city=str(facts.get("city") or ""),
        personality="",
        style="",
        background=_clip(_text(getattr(agent, "background", None)), 500),
        values=_clip(_values_text(getattr(agent, "values", None)), 400),
        life_overview=_clip(_text(getattr(agent, "lifeOverview", None)), 500),
    )


def build_instructions(
    persona: PersonaFacts,
    user_memories: list[tuple[str, str]],
    ai_memories: list[tuple[str, str]],
    *,
    has_history: bool,
    dynamic: DynamicContext | None = None,
    voice_hint: str = "",
    auto_emotion: bool = True,
    last_contact: str = "",
    activity_history: list[str] | None = None,
    budget: int = INSTRUCTION_BUDGET,
) -> str:
    head = _persona_block(persona)
    opening = (
        "下面已经有你们聊过的内容，接着聊，不要重新自我介绍，也不要重复你上一句说过的话。"
        if has_history
        else "通话刚开始。用户先开口就直接接话；若用户请你先说话，用一句很短的招呼，不要介绍设定。"
    )
    if last_contact:
        opening = f"{opening}\n{last_contact}"
    user_keep, user_extra = _split_memories(user_memories)
    ai_keep, ai_extra = _split_memories(ai_memories)
    spoken_rules = _SPOKEN_RULES.format(voice_hint=voice_hint or _DEFAULT_VOICE_HINT)
    dynamic_block = _dynamic_block(dynamic, auto_emotion=auto_emotion) if dynamic else ""
    if activity_history:
        # 推荐记录不进记忆 (VOICE01.10), 随动态段放在最后; 超预算时先删记忆, 不删这份记录
        dynamic_block = "\n\n".join(b for b in (dynamic_block, _activity_block(activity_history)) if b)
    while True:
        text = _assemble(head, spoken_rules, opening, user_keep, user_extra, ai_keep, ai_extra, dynamic_block)
        if len(text) <= budget:
            return text
        if user_extra or ai_extra:
            if len(user_extra) >= len(ai_extra) and user_extra:
                user_extra.pop()
            elif ai_extra:
                ai_extra.pop()
            else:
                user_extra.pop()
            continue
        if len(user_keep) + len(ai_keep) > 1:
            if len(user_keep) >= len(ai_keep) and user_keep:
                user_keep.pop()
            elif ai_keep:
                ai_keep.pop()
            else:
                user_keep.pop()
            continue
        return text[:budget]


def memory_lines(items: list) -> list[dict[str, str]]:
    """Owner-labelled lines for retrieved memories, strongest first.

    At most five per owner. Each entry has the memory id (may be empty), the
    raw text (for dedup against the core memories already in instructions)
    and the labelled line that is shown to the model.
    """
    from app.services.memory.retrieval.context_selector import (
        ClassifiedMemory,
        format_memory_time,
    )

    lines: list[dict[str, str]] = []
    counts = {"user": 0, "ai": 0}
    for item in items:
        if isinstance(item, ClassifiedMemory):
            source = item.source if item.source == "ai" else "user"
            raw = item.text
            text = format_memory_time(item)
            memory_id = item.id
        elif isinstance(item, dict):
            source = "ai" if item.get("source") == "ai" else "user"
            raw = str(item.get("text") or "")
            text = raw
            memory_id = str(item.get("id") or "")
        else:
            continue
        if counts[source] >= 5:
            continue
        text = _clip(text, 160)
        if not text:
            continue
        counts[source] += 1
        label = "关于你自己" if source == "ai" else "关于用户"
        lines.append({"id": memory_id, "raw": raw.strip(), "line": f"{label}：{text}"})
    return lines


def format_turn_memories(lines: list[str], *, limit: int = 10, char_budget: int = 800) -> str | None:
    kept: list[str] = []
    used = 0
    for line in lines:
        text = _clip(str(line or ""), 180)
        if not text:
            continue
        if kept and used + len(text) > char_budget:
            break
        kept.append(text)
        used += len(text)
        if len(kept) >= limit:
            break
    if not kept:
        return None
    body = "\n".join(f"- {line}" for line in kept)
    return (
        "以下是和用户这句话相关的记忆，可以自然用上。"
        "没出现在这里、也没写在你人设里的具体事实，不要编。\n"
        + body
    )


def history_turns(
    messages: list[dict], *, limit: int = 8, char_limit: int = 300, channels: list[str] | None = None,
) -> list[dict[str, str]]:
    """Recent dialogue as alternating turns.

    Text chat stores one reply as several bubble rows; consecutive rows of a
    role are one turn, so the limit counts exchanges rather than bubbles.
    A line the agent already said is dropped: seeding a call with the
    agent's own repetition invites it to repeat again.
    """
    turns: list[dict[str, str]] = []
    said: set[str] = set()
    sources = []
    for message in messages:
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        text = " ".join(str(message.get("content") or "").split())
        if not text:
            continue
        if role == "assistant" and len(key := spoken_key(text)) >= _REPEAT_KEY_CHARS:
            if key in said:
                continue
            said.add(key)
        source = message.get("channel") or "text"
        if turns and turns[-1]["role"] == role and sources[-1] == source:
            turns[-1]["text"] = f"{turns[-1]['text']} {text}"
        else:
            turns.append({"role": role, "text": text})
            sources.append(source)
    # A correction or the actual question often comes *after* several bubbles.
    # Keep the opening referent and give most space to the newest words.
    def clip_turn(text: str) -> str:
        if len(text) <= char_limit or char_limit < 12:
            return _clip(text, char_limit)
        start = char_limit // 3
        return text[:start] + "…" + text[-(char_limit - start - 1):]

    if channels is not None:
        channels.extend(sources[-limit:])
    return [{"role": t["role"], "text": clip_turn(t["text"])} for t in turns[-limit:]]


# Short acknowledgements ("对呀", "嗯？") legitimately recur.
_REPEAT_KEY_CHARS = 8


def clock_line() -> str:
    """Current time to the minute, sent with each reply of a call.

    The call instructions carry only the hour at connect time, and earlier
    calls' history may hold a time the agent once said ("七点零二分"),
    which it repeated as current on 2026-11-07.
    """
    from app.services.time_domain.clock import get_current_time

    ti = get_current_time()
    return (
        f"【现在的时间】{ti.now.month}月{ti.now.day}日 {ti.weekday} {ti.now:%H:%M}。"
        "说到时间、时段或作息以这个为准；之前对话里提到的时间可能已经过时。"
    )


# Ride-along with every reply's note: static instructions are forgotten over
# turns (Style Amnesia). On 2026-11-09 the agent, once rushed, stayed rushed
# and tearful for the rest of the call.
_TURN_VOICE_HINT = "（语气平稳、放松，像平常打电话；别越说越快、越说越冲，也别带哭腔。）"


def turn_voice_hint() -> str:
    return _TURN_VOICE_HINT


def earlier_session_note(recap: str | None, gap_seconds: float) -> str:
    """The only trace of an earlier session that a call is seeded with.

    Earlier sessions are summarised, not replayed. Seeded verbatim, a
    Saturday call's "周末还在加班" opened a Monday call and its apology was
    repeated word for word (2026-11-09); models condition on their own
    earlier lines (arXiv 2509.09677). OpenAI's realtime context guide also
    keeps only recent turns verbatim and replaces older ones with a summary.
    """
    from app.services.time_domain.clock import get_current_time

    ti = get_current_time()
    now = f"{ti.now.month}月{ti.now.day}日 {ti.weekday} {ti.now:%H:%M}"
    lines = [f"【上次聊天】大约 {format_gap_text(gap_seconds)}前。"]
    if recap:
        lines.append(recap)
    lines.append(
        f"这只是帮你记起聊过什么，是过去的事，不是现在正在发生的；现在是 {now}。"
        "开口别把过去的话题说成此刻的事，也不要照搬以前说过的话；对方提了新事情就跟着新话题走。"
    )
    return "\n".join(lines)


def spoken_key(text: str) -> str:
    """Text without punctuation and spaces, for comparing spoken lines."""
    return re.sub(r"[\W_]+", "", text)


# Call checks, greetings, backchannels and goodbyes. On 2026-11-07 "嗯。" and
# "喂喂喂喂。" each brought six memories into the reply, and "测试" pulled in
# memories about a test signal that the agent then kept bringing up. A turn
# made only of these words gets no new memories.
_SMALL_TALK = sorted({
    "喂", "哈喽", "哈罗", "hello", "hi", "嗨", "你好", "您好", "在吗", "你在吗", "在不在", "在没在", "人呢",
    "能听到吗", "能听见吗", "听得到吗", "听得见吗", "听得清吗", "听到了吗", "听见了吗",
    "听得到", "听得见", "听得清", "听到了", "听见了", "能听到", "能听见", "我听得到", "我听得见", "我听得清",
    "测试",
    "嗯", "嗯呢", "哦", "噢", "喔", "啊", "呃", "额", "哎", "哈", "嘿", "好", "好的", "好吧", "好嘞", "行", "行吧",
    "对", "对的", "对呀", "对啊", "是", "是的", "是啊", "可以", "收到", "明白", "知道了",
    "拜拜", "再见", "晚安",
}, key=len, reverse=True)
_SMALL_TALK_RE = re.compile("(?:" + "|".join(map(re.escape, _SMALL_TALK)) + ")+")
_SMALL_TALK_MAX_CHARS = 20


def is_small_talk(text: str) -> bool:
    """True when a spoken turn is nothing but small-talk words, repeated or mixed."""
    key = spoken_key(text).lower()
    return bool(key) and len(key) <= _SMALL_TALK_MAX_CHARS and bool(_SMALL_TALK_RE.fullmatch(key))


# Gap buckets for the opening line. A call redialled within minutes is the
# same conversation; after a few hours the agent should not say "刚才".
_JUST_NOW_S = 5 * 60
_EARLIER_S = 3 * 3600


def last_contact_line(gap_seconds: float | None, *, was_call: bool) -> str:
    """When and where the two last talked, for the opening instructions."""
    if gap_seconds is None:
        return ""
    place = "打电话" if was_call else "文字聊天"
    if gap_seconds < _JUST_NOW_S:
        return f"你们上一次说话就在刚才（{place}），这通电话是接着聊的。"
    return f"你们上一次说话是 {format_gap_text(gap_seconds)}前（{place}），不是刚才。"


def greeting_cue(
    gap_seconds: float | None, *, was_call: bool, last_role: str | None = None,
    has_topic: bool = False,
) -> str:
    """The one-off user cue that makes the agent open the call."""
    if gap_seconds is None:
        return "（用户给你打来电话，你接起来先开口，简短自然地打个招呼。）"
    if has_topic and gap_seconds < _EARLIER_S:
        if gap_seconds < _JUST_NOW_S:
            transition = "用户刚挂断又马上打回来了" if was_call else "你们刚才还在文字聊天，现在电话接通了"
        else:
            transition = f"用户隔了 {format_gap_text(gap_seconds)}又给你打来电话"
        action = (
            "上条是对方说的，直接接那句话，问了就简短回答，有改口按最新说法"
            if last_role == "user" else
            "上条是你说的。提到对方上一条消息中的具体人或事，回应那件事带来的感受，别重复刚问过的问题"
        )
        return (
            f"（{transition}。{action}。电话接通的第一句话，直接说到对方刚提的那件事，"
            "自然带上其中一个具体细节，别只是说在听或慢慢说。"
            "对方有顾虑时先接住顾虑，别急着劝或替别人下结论。"
            "简短一句就停，留给对方说。已经告别或明确不想聊那件事就不再提。）"
        )
    if gap_seconds < _JUST_NOW_S:
        if was_call:
            return "（用户刚挂断又马上打回来了。你接起来先开口，顺着刚才的话头说一句，别重复你刚说过的话，也别像很久没联系。）"
        return "（你们刚才还在文字聊天，用户这会儿直接打来电话。你接起来先开口，顺着刚才聊的说一句。）"
    if gap_seconds < _EARLIER_S:
        return f"（用户隔了 {format_gap_text(gap_seconds)}又给你打来电话。你接起来先开口，像熟人一样简短地打个招呼。）"
    return (
        f"（距离上次聊天已经 {format_gap_text(gap_seconds)}了，用户给你打来电话。你接起来先开口打个招呼；"
        "上次聊到的事已经过去了，想提就当作过去的事问一句，别说成正在发生。）"
    )


# ---------------------------------------------------------------------------
# Internal assembly
# ---------------------------------------------------------------------------

def format_gap_text(seconds: float) -> str:
    """Coarse spoken gap: "45 分钟" / "5 小时" / "2 天"."""
    from app.services.chat.prompt_builder import format_gap_text as coarse

    return coarse(seconds)


def _assemble(
    head: str,
    spoken_rules: str,
    opening: str,
    user_keep: list[str],
    user_extra: list[str],
    ai_keep: list[str],
    ai_extra: list[str],
    dynamic_block: str,
) -> str:
    parts = [head, spoken_rules, opening]
    user_block = _memory_block("你记得的关于用户的事实", user_keep + user_extra)
    ai_block = _memory_block("你记得的关于你自己的事实", ai_keep + ai_extra)
    if user_block:
        parts.append(user_block)
    if ai_block:
        parts.append(ai_block)
    if dynamic_block:
        parts.append(dynamic_block)
    return "\n\n".join(parts)


def _activity_block(lines: list[str]) -> str:
    return (
        "你给用户推荐过的线下活动（推荐记录，新的在前）：\n"
        + "\n".join(f"- {line}" for line in lines)
        + "\n用户问你推荐过什么、去过哪里时只按这份记录说，没有的就说没推荐过；"
        "没回应、取消、过期的不能说成去过。用户没问起就不要主动提。"
    )


def _dynamic_block(ctx: DynamicContext | None, *, auto_emotion: bool = True) -> str:
    """Build the dynamic context section injected into instructions."""
    if not ctx:
        return ""
    lines: list[str] = []
    if ctx.time_context:
        lines.append(ctx.time_context)
    if ctx.intimacy_stage:
        lines.append(f"你们的关系阶段：{ctx.intimacy_stage}")
    if ctx.ai_mood_text and auto_emotion:
        lines.append(f"接起电话时的心情：{ctx.ai_mood_text}")
    if ctx.patience_zone and ctx.patience_zone != "normal":
        zone_desc = {
            "medium": "你对用户有些不满，回复可以简短些",
            "low": "你不太有耐心，简短表达自己的边界",
            "blocked": "你很生气，正在冷战",
        }
        desc = zone_desc.get(ctx.patience_zone, "")
        if desc:
            lines.append(desc)
    if ctx.relation_meta_line:
        lines.append(ctx.relation_meta_line)
    if not lines:
        return ""
    return "当前状态：\n" + "\n".join(f"- {line}" for line in lines)


def _persona_block(persona: PersonaFacts) -> str:
    lines = [persona.managed_personality] if persona.managed_personality else []
    # A custom template can omit any identity placeholder. Keep canonical
    # facts available even when a template is disabled or unavailable.
    for value, fact in (
        (persona.name, f"你是{persona.name}。"),
        (persona.nickname, f"别人可以叫你{persona.nickname}。"),
        (persona.gender, f"你是{persona.gender}。"),
        (f"{persona.age}岁" if persona.age else "", f"你{persona.age}岁。"),
        (persona.occupation, f"你的职业是{persona.occupation}。别人问工作和身份时按这个回答。"),
        (persona.city, f"你现居{persona.city}。"),
    ):
        if value and value not in "\n".join(lines):
            lines.append(fact)
    if persona.personality:
        lines.append(f"性格：{persona.personality}。")
    if persona.style:
        lines.append(f"说话方式：{persona.style}")
    if persona.habits:
        lines.append(persona.habits)
    if persona.values:
        lines.append(f"在意的事：{persona.values}")
    if persona.background:
        lines.append(f"经历：{persona.background}")
    if persona.life_overview:
        lines.append(f"生活：{persona.life_overview}")
    return "\n".join(lines)


def _memory_block(title: str, lines: list[str]) -> str:
    if not lines:
        return ""
    return title + "：\n" + "\n".join(f"- {line}" for line in lines)


def _split_memories(memories: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    keep: list[str] = []
    extra: list[str] = []
    seen: set[str] = set()
    for category, text in memories:
        line = _clip(text, 180)
        if not line or line in seen:
            continue
        seen.add(line)
        if category == _IDENTITY:
            keep.append(line)
        else:
            extra.append(line)
    return keep, extra


def _values_text(values: object) -> str:
    if isinstance(values, str):
        return values.strip()
    if not isinstance(values, dict):
        return ""
    parts: list[str] = []
    for key, value in values.items():
        if key == "gender":
            continue
        if isinstance(value, str) and value.strip():
            parts.append(f"{key}：{value.strip()}")
    return "；".join(parts)


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _clip(text: str, limit: int) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    if limit <= 1:
        return ""
    return compact[: limit - 1] + "…"
