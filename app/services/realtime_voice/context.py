"""Load persona, core memories, dynamic context and recent dialogue for one call."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from app.db import db
from app.services.chat.live_dialogue import LiveDialogue, clip_dialogue
from app.services.memory.core_memory import load_core_memory_strings
from app.services.realtime_voice.dialogue_sync import DialogueSync, spoken_row
from app.services.realtime_voice.instructions import (
    DynamicContext,
    PersonaFacts,
    build_instructions,
    earlier_session_note,
    greeting_cue,
    history_turns,
    is_small_talk,
    last_contact_line,
    persona_from_agent,
)

logger = logging.getLogger(__name__)

# The recap is usually cached (text chat builds the same one at the same
# gap); a fresh one took 0.9-1.2 s on qwen3.5-flash (2026-11-09).
_RECAP_TIMEOUT_S = 2.0


async def load_call_context(
    *,
    agent,
    user_id: str,
    workspace_id: str | None,
    conversation_id: str,
    voice_hint: str = "",
    auto_emotion: bool = True,
    sync: DialogueSync | None = None,
) -> tuple[PersonaFacts, str, list[dict[str, str]], str]:
    """Load everything needed to configure a voice session.

    Returns (persona, instructions_text, history_turns_list, greeting_cue).
    """
    (
        user_memories, ai_memories, recent,
        dynamic, activity_history,
    ) = await _gather_all(
        agent=agent,
        user_id=user_id,
        workspace_id=workspace_id,
        conversation_id=conversation_id,
    )
    persona = persona_from_agent(agent)
    gap, was_call = _last_contact(recent)
    earlier, current = _split_sessions(recent)
    # Only the current session is replayed word for word; an earlier one
    # reaches the model as its recap (see earlier_session_note).
    if sync is not None:
        sync.seed(recent, current)
    focus = sync.focus if sync is not None else LiveDialogue.from_rows(current)
    if focus.changes:
        user_memories = [m for m in user_memories if not focus.blocks(str(m))]
    # A bounded dialogue window, not a fixed number of database bubbles.
    history = history_turns(current, limit=16, channels=sync.channels if sync else None)
    if focus.changes:
        for change in reversed(focus.changes):
            if change.text not in " ".join(row["text"] for row in history):
                history.insert(0, {"role": "user", "text": "【本段对话中已更正】" + change.text})
                if sync:
                    sync.channels.insert(0, change.channel)

    # Older recaps must not delay or displace a live text-to-call handoff.
    # Keep the latest dialogue in its original roles, never paste it into
    # a system prompt or the synthetic user cue.
    has_topic = any(t["role"] == "user" and not is_small_talk(t["text"]) for t in history)
    cue = greeting_cue(
        gap, was_call=was_call, last_role=history[-1]["role"] if history else None,
        has_topic=has_topic,
    )
    if earlier and not has_topic:
        ago = _seconds_since(earlier[-1].get("createdAt"))
        recap = await _earlier_recap(conversation_id, earlier, ago)
        if not recap and ago is not None and ago <= 86400:
            # Never paste untrusted text into a system instruction. A single
            # substantive message is enough to resume an unfinished plan.
            ref = next((m for m in reversed(earlier) if m["role"] == "user"
                        and m.get("evidence_text", m["content"])
                        and not is_small_talk(m.get("evidence_text", m["content"]))
                        and (_seconds_since(m.get("createdAt")) or 0) <= 86400), None)
            if ref:
                from app.services.time_domain.timestamps import local_clock
                old = f"【历史发言 {local_clock(ref['createdAt'])}】" + clip_dialogue(ref.get("evidence_text",ref["content"]), 180)
                history.insert(0, {"role": "user", "text": old})
                if sync:
                    sync.channels.insert(0, ref.get("channel") or "text")
        history = [{"role": "system", "text": earlier_session_note(recap, ago)}, *history]
    instructions = build_instructions(
        persona,
        user_memories,
        ai_memories,
        has_history=bool(recent),
        dynamic=dynamic,
        voice_hint=voice_hint,
        auto_emotion=auto_emotion,
        last_contact=last_contact_line(gap, was_call=was_call),
        activity_history=activity_history,
    )
    return persona, instructions, history, cue


async def load_dynamic_context(
    *,
    agent_id: str | None,
    user_id: str,
    conversation_id: str,
) -> DynamicContext:
    """Load dynamic context (time, intimacy, mood, patience, relation meta).

    Each source is best-effort: failure returns a default rather than
    crashing the call.
    """
    time_ctx = ""
    intimacy_stage = ""
    ai_mood_text = ""
    patience_zone = "normal"
    relation_meta_line = ""

    try:
        from app.services.time_domain.clock import build_time_context
        time_ctx = build_time_context()
    except Exception:
        logger.debug("[realtime-voice] time context unavailable")

    try:
        from app.services.relationship.intimacy import (
            get_relationship_stage,
            get_topic_intimacy,
        )
        if agent_id and user_id:
            score = await get_topic_intimacy(agent_id, user_id)
            intimacy_stage = get_relationship_stage(score)
    except Exception:
        logger.debug("[realtime-voice] intimacy unavailable")

    try:
        from app.services.relationship.ai_mood import format_ai_mood_text, load_ai_mood
        mood = await load_ai_mood(conversation_id)
        ai_mood_text = format_ai_mood_text(mood)
    except Exception:
        logger.debug("[realtime-voice] ai mood unavailable")

    try:
        from app.services.interaction.boundary import get_patience, get_patience_zone
        if agent_id:
            patience = await get_patience(agent_id, user_id)
            patience_zone = get_patience_zone(patience)
    except Exception:
        logger.debug("[realtime-voice] patience unavailable")

    try:
        from app.services.relationship.relation_meta import (
            format_relation_meta_line,
            get_relation_meta,
        )
        meta = await get_relation_meta(conversation_id)
        relation_meta_line = format_relation_meta_line(meta)
    except Exception:
        logger.debug("[realtime-voice] relation meta unavailable")

    return DynamicContext(
        time_context=time_ctx,
        intimacy_stage=intimacy_stage,
        ai_mood_text=ai_mood_text,
        patience_zone=patience_zone,
        relation_meta_line=relation_meta_line,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

async def _gather_all(
    *,
    agent,
    user_id: str,
    workspace_id: str | None,
    conversation_id: str,
) -> tuple[list, list, list, DynamicContext, list[str]]:
    """Parallel load of all call setup data."""
    agent_id = getattr(agent, "id", None)
    # Optional context must never hold a call open indefinitely, especially
    # during setup before the conversation lock's periodic renewal starts.
    async def bounded(coro):
        async with asyncio.timeout(2.5):
            return await coro

    results = await asyncio.gather(
        bounded(load_core_memory_strings(user_id=user_id, workspace_id=workspace_id, source="user")),
        bounded(load_core_memory_strings(user_id=user_id, workspace_id=workspace_id, source="ai")),
        bounded(_recent_messages(conversation_id)),
        bounded(load_dynamic_context(
            agent_id=agent_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )),
        bounded(_activity_history(user_id, workspace_id)),
        return_exceptions=True,
    )
    user_memories = _or_empty(results[0], "user core memories")
    ai_memories = _or_empty(results[1], "ai core memories")
    if isinstance(results[2], BaseException):
        # Do not make an established relationship sound like a first meeting.
        from app.services.realtime_voice.provider import RealtimeSetupError
        raise RealtimeSetupError("conversation history unavailable") from results[2]
    recent = results[2]
    dynamic = results[3] if isinstance(results[3], DynamicContext) else DynamicContext()
    if isinstance(results[3], BaseException):
        logger.warning("[realtime-voice] dynamic context failed: %s", results[3])
    activity_history = _or_empty(results[4], "activity recommendations")
    return user_memories, ai_memories, recent, dynamic, activity_history


async def _activity_history(user_id: str, workspace_id: str | None) -> list[str]:
    """推荐过的线下活动 (VOICE01.10): 开场注入一次; 没推荐过就不注入, 通话规则已要求不编。"""
    from app.services.offline import recommendation_history
    from app.services.offline.module_settings import is_activity_enabled

    if not await is_activity_enabled():
        return []
    return recommendation_history.render_lines(
        await recommendation_history.load_recent(user_id, workspace_id)
    )


def _or_empty(value, label: str):
    if isinstance(value, BaseException):
        logger.warning("[realtime-voice] %s unavailable: %s", label, value)
        return []
    return value or []


def _last_contact(recent: list[dict]) -> tuple[float | None, bool]:
    """Seconds since the last message, and whether it was said on a call."""
    if not recent:
        return None, False
    last = recent[-1]
    return _seconds_since(last.get("createdAt")), last.get("channel") == "realtime_voice"


def _aware(created) -> datetime | None:
    if not isinstance(created, datetime):
        return None
    return created if created.tzinfo else created.replace(tzinfo=timezone.utc)


def _seconds_since(created) -> float | None:
    at = _aware(created)
    return None if at is None else max(0.0, (datetime.now(timezone.utc) - at).total_seconds())


def _split_sessions(recent: list[dict]) -> tuple[list[dict], list[dict]]:
    """(earlier, current): current is what was said since the last pause of
    RECAP_GAP_SECONDS or more, the boundary text chat uses for its recap."""
    from app.services.chat.session_recap import RECAP_GAP_SECONDS

    times = [_aware(m.get("createdAt")) for m in recent]
    if not recent or times[-1] is None:
        return [], recent
    if (_seconds_since(times[-1]) or 0) >= RECAP_GAP_SECONDS:
        return recent, []
    for index in range(len(recent) - 1, 0, -1):
        before, after = times[index - 1], times[index]
        if before and after and (after - before).total_seconds() >= RECAP_GAP_SECONDS:
            return recent[:index], recent[index:]
    return [], recent


async def _earlier_recap(conversation_id: str, earlier: list[dict], ago: float | None) -> str | None:
    """The text-chat "上次聊到" recap of the earlier session; None if unavailable.

    A recap still running at the timeout is left to finish in the background,
    so it lands in the shared cache for the next call or text reply.
    """
    from app.services.chat.session_recap import get_or_build_session_recap
    from app.services.runtime.tasks import fire_background

    task = fire_background(get_or_build_session_recap(conversation_id, earlier, gap_seconds=ago))
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=_RECAP_TIMEOUT_S)
    except Exception as exc:  # TimeoutError included: the call opens without it
        logger.warning("[realtime-voice] earlier-session recap unavailable: %s", type(exc).__name__)
        return None


async def _recent_messages(conversation_id: str) -> list[dict]:
    rows = await db.message.find_many(
        where={"conversationId": conversation_id},
        order=[{"createdAt": "desc"}, {"id": "desc"}],
        take=80,
    )
    return [item for row in reversed(rows) if (item := spoken_row(row)) is not None]
