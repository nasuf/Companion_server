from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass

_CASUAL_DELIVERY = "吐字松弛，自然连读，语气词轻读，停顿短，少重音，句尾轻收。"
DEFAULT_STYLE_INSTRUCTION = f"像随手发的微信语音，{_CASUAL_DELIVERY}保持原文。"
VOICE_ANCHOR = "保持本人平时的声线、音区和口音，像跟熟人说话。"
# Admin-facing budget (a Han character weighs 2), with room left for the
# per-sentence mood clause.
MAX_INSTRUCTION_BILLABLE_CHARACTERS = 100
logger = logging.getLogger(__name__)

_EMOTION_STYLES = {
    "高兴": "笑意",
    "悲伤": "低落，轻声",
    "愤怒": "不满，克制",
    "惊讶": "意外，轻扬",
    "恐惧": "不安，轻声",
    "厌恶": "反感，收住",
    "焦虑": "担心，放柔",
    "失望": "遗憾，轻收",
    "欣慰": "释然",
    "感激": "暖意",
    "戏谑": "调侃的笑意",
}
# Strip control tags the model may still emit from older prompts. The reader
# speaks every character it is given, so cues travel in the instruction.
# Preserve ordinary square-bracket text (e.g. [项目名]).
_CONTROL_RE = re.compile(
    r"\[(?:sad|amazed|deep and loud shouting|trembling|angry|excited|sarcastic|"
    r"curious|like dracula|bored|tired|scornful|shouting|asmr|panicked|"
    r"mischievously|empathetic|whispers|reluctantly|crying|serious|very slowly|"
    r"very fast|gasp|sighing|clears throat|giggles|laughing|cough|snorts)\]",
    re.IGNORECASE,
)
_CUE_RE = re.compile(r"（(?:开心地|难过地|生气地|惊讶地|害怕地|嫌弃地|失落地|温柔地|真诚地|调皮地|轻笑|叹气)）")


@dataclass(frozen=True)
class SpeechPlan:
    text: str
    instruction: str


def rate_instruction(rate: float) -> str:
    """Omni accepts a pace hint, not an exact playback multiplier."""
    if rate < 0.85:
        return "语速偏慢。"
    if rate < 0.97:
        return "语速稍慢。"
    if rate > 1.15:
        return "语速偏快。"
    if rate > 1.03:
        return "语速稍快。"
    return ""


def build_call_delivery_hint(
    *, instruction: str | None, rate: float, enabled: bool, scale: float, compact: bool = False,
) -> str:
    """Pin delivery at pickup. Subsequent notes only reinforce explicit settings."""
    custom = (instruction or "").strip()
    if not custom or custom in (DEFAULT_STYLE_INSTRUCTION, DEFAULT_STYLE_INSTRUCTION.replace("。保持原文", "，保持原文")):
        delivery = "" if compact else _CASUAL_DELIVERY
    else:
        delivery = resolve_style_instruction(custom)
    if not enabled or not emotion_score(50, scale):
        mood = "保持平常语气，情绪平稳。"
    elif scale < 0.75:
        mood = "情绪只流露一点。"
    elif scale <= 1.25:
        mood = "" if compact else "情绪随话意自然变化。"
    else:
        mood = "情绪可以鲜明些，仍像日常说话。"
    if compact:
        # The turn-specific colour follows this reminder. Never truncate a
        # custom instruction or repeat the general emotional examples.
        return "".join(("保持原声线和口音。", delivery, rate_instruction(rate), mood))
    return "".join((VOICE_ANCHOR, delivery, rate_instruction(rate), mood, "别越说越快，别喊，别带哭腔。"))


def emotion_score(intensity: int | float | None, scale: float) -> int:
    try:
        value, factor = float(intensity or 0), float(scale)
        if not math.isfinite(value) or not math.isfinite(factor):
            return 0
        return round(min(100, max(0, min(100, value)) * max(0, min(2, factor))))
    except (TypeError, ValueError, OverflowError):
        return 0


async def resolve_voice_emotion(
    text: str,
    emotion: str | None,
    intensity: int | float | None,
    *,
    enabled: bool,
    detect_missing: bool,
) -> tuple[str | None, int | float | None]:
    """Reuse chat signals; classify only missing signals on other voice paths."""
    if (
        not enabled or not detect_missing
        or (emotion is not None and intensity is not None)
    ):
        return emotion, intensity
    try:
        from app.services.chat.intent_replies import ai_reply_emotion

        async with asyncio.timeout(3):
            result = await ai_reply_emotion(text)
        return result.get("emotion"), result.get("intensity")
    except Exception as exc:
        logger.warning("TTS emotion detection failed: %s", type(exc).__name__)
        return emotion, intensity


def build_speech_plan(
    text: str,
    emotion: str | None,
    intensity: int | float | None,
    *,
    instruction: str | None,
    enabled: bool,
    scale: float,
) -> SpeechPlan:
    """Shared by delivery and audition; never rewrite the displayed transcript."""
    from app.services.emoji import limit_emojis

    clean_text = " ".join(
        limit_emojis(_CUE_RE.sub("", _CONTROL_RE.sub("", text or "")), max_keep=0).split()
    )
    if not any(ch.isalnum() for ch in clean_text):
        raise ValueError("TTS text contains no speakable content")
    base = resolve_style_instruction(instruction)
    label = (emotion or "中性").strip()
    score = emotion_score(intensity, scale) if enabled else 0
    mood = _EMOTION_STYLES.get(label)
    if mood and score >= 25:
        degree = "略带" if score < 50 else "带点" if score < 70 else "自然流露"
        combined = f"{base}{degree}{mood}。"
        # Preserve the whole admin instruction, never silently truncate it.
        if instruction_billable_characters(combined) <= MAX_INSTRUCTION_BILLABLE_CHARACTERS:
            base = combined
    return SpeechPlan(text=clean_text, instruction=base)


def _weighted_length(text: str) -> int:
    return sum(
        2 if "\u3400" <= char <= "\u4dbf" or "\u4e00" <= char <= "\u9fff"
        or "\uf900" <= char <= "\ufaff" or 0x20000 <= ord(char) <= 0x323AF else 1
        for char in text
    )


def instruction_billable_characters(value: str | None) -> int:
    return _weighted_length((value or "").strip())


def resolve_style_instruction(value: str | None) -> str:
    instruction = (value or "").strip() or DEFAULT_STYLE_INSTRUCTION
    if instruction_billable_characters(instruction) > (
        MAX_INSTRUCTION_BILLABLE_CHARACTERS
    ):
        raise ValueError("TTS instruction exceeds provider limit")
    return instruction
