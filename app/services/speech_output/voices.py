from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.db import db
from app.services.name_templates import normalize_name_gender
from app.services.speech_output.client import TTS_PROVIDER


# Voice messages and calls share one voice per agent: both run on the
# realtime model the library is bound to, and clones target that model.
TTS_MODEL = "qwen3.8-omni-flash-realtime"
DEFAULT_SPEECH_RATE = 0.9


async def resolve_agent_tts_model() -> str:
    """The realtime model, which must be the one the voice library targets."""
    from app.config import settings
    from app.services.runtime_config import get_effective_realtime_model
    from app.services.speech_output.client import SpeechSynthesisError

    model = ((await get_effective_realtime_model()) or settings.dashscope_realtime_model).strip()
    if model != TTS_MODEL:
        raise SpeechSynthesisError(f"当前实时模型与音色库不兼容，请配置 {TTS_MODEL}")
    return model


@dataclass(frozen=True)
class AgentTtsSettings:
    voice_id: str
    rate: float
    volume: int
    instruction: str | None
    auto_emotion: bool
    emotion_scale: float


def _cache_voice_on_agent(agent: Any, voice_id: str) -> None:
    try:
        agent.ttsVoiceId = voice_id
    except (AttributeError, TypeError, ValueError):
        pass


def _gender_key(gender: str | None) -> str:
    return normalize_name_gender(gender) or "female"


async def default_voice_for_gender(gender: str | None) -> str | None:
    """The admin-chosen default voice (tts_voice_profiles.is_default)."""
    rows = await db.query_raw(
        """
        SELECT voice_id
        FROM tts_voice_profiles
        WHERE provider = $1
          AND model = $2
          AND gender = $3
          AND enabled = true
          AND is_default = true
        LIMIT 1
        """,
        TTS_PROVIDER,
        TTS_MODEL,
        _gender_key(gender),
    )
    if not rows:
        return None
    return str(rows[0].get("voice_id") or "").strip() or None


async def assign_random_voice(
    *,
    agent_id: str,
    gender: str | None,
    agent: Any | None = None,
) -> str:
    """Bind the gender default voice, or a random enabled one if none is set."""
    gender_key = _gender_key(gender)
    # Lock the chosen row through the write. A concurrent disable/delete
    # either waits for the new binding or removes the candidate from this
    # draw. Never silently replace an unknown non-empty identity. A missing
    # clone must be repaired by an administrator. Only the two retired voice
    # libraries retained by the provider migrations can be migrated lazily.
    rows = await db.query_raw(
        """
        WITH candidate AS (
            SELECT voice_id
            FROM tts_voice_profiles
            WHERE provider = $1 AND model = $2 AND gender = $3
              AND enabled AND btrim(voice_id) <> ''
            ORDER BY is_default DESC, random()
            LIMIT 1 FOR SHARE
        )
        UPDATE ai_agents a
        SET tts_voice_id = candidate.voice_id, updated_at = NOW()
        FROM candidate
        WHERE a.id = $4 AND (
            NULLIF(btrim(a.tts_voice_id), '') IS NULL OR (
                EXISTS (
                    SELECT 1 FROM tts_voice_profiles old
                    WHERE old.voice_id = a.tts_voice_id AND (old.provider, old.model) IN (
                        ('stepfun', 'stepaudio-2.5-tts'), ('dashscope', 'qwen-audio-3.0-tts-plus')
                    )
                )
                AND NOT EXISTS (
                    SELECT 1 FROM tts_voice_profiles p
                    WHERE p.provider = $1 AND p.model = $2 AND p.voice_id = a.tts_voice_id
                )
            )
        )
        RETURNING a.tts_voice_id
        """,
        TTS_PROVIDER, TTS_MODEL, gender_key, agent_id,
    )
    if not rows:
        # A concurrent winner may have committed after the UPDATE's snapshot.
        rows = await db.query_raw(
            """
            SELECT v.voice_id AS tts_voice_id, a.tts_voice_id AS stored_id
            FROM ai_agents a LEFT JOIN tts_voice_profiles v
              ON v.voice_id = a.tts_voice_id AND v.provider = $2 AND v.model = $3
            WHERE a.id = $1
            """,
            agent_id, TTS_PROVIDER, TTS_MODEL,
        )
    if not rows:
        raise LookupError("Agent not found")
    if not str(rows[0].get("tts_voice_id") or "").strip():
        if str(rows[0].get("stored_id") or "").strip():
            raise LookupError("Bound voice unavailable; select a replacement in agent settings")
        raise LookupError(f"No enabled {gender_key} voice for this agent")
    voice_id = str(rows[0]["tts_voice_id"])
    if agent is not None:
        _cache_voice_on_agent(agent, voice_id)
    return voice_id


async def ensure_agent_voice(agent: Any) -> str:
    """Return a library voice, lazily replacing ids from a retired provider."""
    agent_id = str(getattr(agent, "id"))
    rows = await db.query_raw(
        """
        SELECT v.voice_id AS tts_voice_id, a.gender
        FROM ai_agents a LEFT JOIN tts_voice_profiles v
          ON v.voice_id = a.tts_voice_id AND v.provider = $2 AND v.model = $3
        WHERE a.id = $1
        """,
        agent_id, TTS_PROVIDER, TTS_MODEL,
    )
    if not rows:
        raise LookupError("Agent not found")
    current = str(rows[0].get("tts_voice_id") or "")
    if current.strip():
        _cache_voice_on_agent(agent, current)
        return current
    return await assign_random_voice(
        agent_id=agent_id, gender=rows[0].get("gender"), agent=agent,
    )


async def _agent_voice_row(agent_id: str) -> dict:
    # Do not filter on enabled: disabling only affects new draws. Fetch the
    # identity and expression settings in one snapshot on both audio paths.
    rows = await db.query_raw(
        """
        SELECT v.voice_id AS tts_voice_id, a.gender, a.tts_rate, a.tts_volume,
               a.tts_instruction, a.tts_auto_emotion, a.tts_emotion_scale
        FROM ai_agents a LEFT JOIN tts_voice_profiles v
          ON v.voice_id = a.tts_voice_id AND v.provider = $2 AND v.model = $3
        WHERE a.id = $1
        """,
        agent_id, TTS_PROVIDER, TTS_MODEL,
    )
    if not rows:
        raise LookupError("Agent not found")
    return rows[0]


async def get_agent_tts_settings(agent_id: str) -> AgentTtsSettings:
    """Load the latest DB values so admin edits cross workers immediately."""
    row = await _agent_voice_row(agent_id)
    if not str(row.get("tts_voice_id") or "").strip():
        await assign_random_voice(agent_id=agent_id, gender=row.get("gender"))
        # A concurrent administrator may have assigned another voice *and*
        # changed its style; do not pair the new voice with the stale style.
        row = await _agent_voice_row(agent_id)
    voice_id = str(row.get("tts_voice_id") or "")
    if not voice_id.strip():
        raise LookupError("Agent voice assignment failed")
    return AgentTtsSettings(
        voice_id=voice_id,
        rate=float(row.get("tts_rate") or DEFAULT_SPEECH_RATE),
        volume=int(row.get("tts_volume") if row.get("tts_volume") is not None else 50),
        instruction=(
            str(row.get("tts_instruction")).strip()
            if row.get("tts_instruction")
            else None
        ),
        auto_emotion=bool(
            row.get("tts_auto_emotion")
            if row.get("tts_auto_emotion") is not None
            else True
        ),
        emotion_scale=float(
            row.get("tts_emotion_scale")
            if row.get("tts_emotion_scale") is not None
            else 1.0
        ),
    )
