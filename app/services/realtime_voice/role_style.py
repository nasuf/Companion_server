"""Pin the managed text-chat persona and its optional sections at pickup."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from app.services.chat import expression_learner, prompt_builder
from app.services.prompting import store

logger = logging.getLogger(__name__)
_KEYS = (
    "chat.personality_section", "chat.style_base_rule", "chat.style_closing_rule",
    "persona.grounding_context", "chat.expression_habits_section",
    "chat.ai_mood_section", "chat.relationship_stage_section",
    "boundary.patience_instruction_medium", "boundary.patience_instruction_low",
)


@dataclass(frozen=True)
class CallStyle:
    status: str = "degraded"
    personality: str = ""
    habits: str = ""
    habit_count: int = 0
    mood: bool = False
    relationship: bool = False
    patience_zones: frozenset[str] = frozenset()


async def _habits(agent_id: str, user_id: str) -> tuple[str, int]:
    if not await store.is_prompt_enabled("chat.expression_habits_section"):
        return "", 0
    lines = expression_learner.sanitize_habits(
        await expression_learner.sample_expression_habits(agent_id, user_id)
    )
    section = await prompt_builder._build_expression_habits_section(lines)
    body = section.body if section else ""
    # Count only references that survived the active Web template.
    return body, sum(line in body for line in lines)


async def _render(agent, user_id: str) -> CallStyle:
    # Keep the live-disable check inside each shared prompt renderer.
    persona, habits, mood, relationship, medium, low = await asyncio.gather(
        prompt_builder._build_personality_section(agent, spoken=True),
        _habits(agent.id, user_id),
        store.is_prompt_enabled("chat.ai_mood_section"),
        store.is_prompt_enabled("chat.relationship_stage_section"),
        store.is_prompt_enabled("boundary.patience_instruction_medium"),
        store.is_prompt_enabled("boundary.patience_instruction_low"),
        return_exceptions=True,
    )
    degraded = any(isinstance(value, BaseException) for value in (persona, habits, mood, relationship, medium, low))
    body = persona.body if isinstance(persona, prompt_builder._PromptBody) else ""
    references, count = habits if isinstance(habits, tuple) else ("", 0)
    # Do not truncate mid-rule or count a habit that never reached the model.
    if len(body) > 1700:
        body, degraded = "", True
    if len(references) > 360:
        references, count, degraded = "", 0, True
    return CallStyle(
        status="degraded" if degraded else ("loaded" if body else "disabled"),
        personality=body, habits=references, habit_count=count,
        mood=mood is True, relationship=relationship is True,
        patience_zones=frozenset(zone for zone, enabled in (("medium", medium), ("low", low)) if enabled is True),
    )


async def load_call_style(agent, user_id: str) -> CallStyle:
    if not user_id or not getattr(agent, "id", None) or getattr(agent, "userId", None) != user_id:
        return CallStyle()
    try:
        async with asyncio.timeout(0.5):
            if store.get_prompt_snapshot() is not None:
                return await _render(agent, user_id)
            rows = await store.db.prompttemplate.find_many(where={"key": {"in": list(_KEYS)}})
            snapshot = store.PromptSnapshot(
                {r.key: (r.content, bool(r.isEnabled)) for r in rows},
                revisions={r.key: r.revision for r in rows},
            )
            token = store.bind_prompt_snapshot(snapshot)
            try:
                return await _render(agent, user_id)
            finally:
                store.reset_prompt_snapshot(token)
    except Exception as exc:  # noqa: BLE001 - optional style must not block pickup
        logger.warning("[realtime-voice] optional role style unavailable (%s)", type(exc).__name__)
        return CallStyle()
