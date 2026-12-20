"""Cross-worker voice identity invariants. Never contact a real provider."""
import asyncio
from datetime import timedelta
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from fastapi import HTTPException
from prisma import Prisma
import pytest

from app.api.admin import tts
from app.services.speech_output import voices


@pytest.fixture
async def library(monkeypatch):
    url = os.getenv("TTS_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Provide disposable local PostgreSQL in TTS_TEST_DATABASE_URL")
    parsed = urlsplit(url)
    assert parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    # Separate connections are required to observe lock ordering. Keep the test
    # inside a uniquely named schema, even on a shared local test database.
    schema = "voice_identity_" + uuid4().hex
    base = Prisma(datasource={"url": url}, http={"trust_env": False})
    scoped = urlunsplit(parsed._replace(query=f"schema={schema}&connection_limit=5"))
    pool = Prisma(datasource={"url": scoped}, http={"trust_env": False})
    await base.connect()
    try:
        await base.execute_raw(f'CREATE SCHEMA "{schema}"')
        await pool.connect()
        assert await pool.query_raw("SELECT current_schema() AS name") == [{"name": schema}]
        await pool.execute_raw("""
            CREATE TABLE tts_voice_profiles (
                id TEXT PRIMARY KEY, voice_id TEXT UNIQUE, gender TEXT, enabled BOOLEAN,
                is_default BOOLEAN DEFAULT false, source TEXT DEFAULT 'cloned',
                provider TEXT DEFAULT 'dashscope', model TEXT DEFAULT 'qwen3.8-omni-flash-realtime',
                display_name TEXT DEFAULT 'name', provider_request_id TEXT, consent_confirmed_at TIMESTAMP,
                consent_confirmed_by TEXT, created_at TIMESTAMP, updated_at TIMESTAMP
            )
        """)
        await pool.execute_raw("""
            CREATE UNIQUE INDEX ON tts_voice_profiles (provider,model,gender) WHERE is_default
        """)
        await pool.execute_raw("""
            CREATE TABLE ai_agents (
                id TEXT PRIMARY KEY, gender TEXT DEFAULT 'female', tts_voice_id TEXT,
                name TEXT DEFAULT 'name', user_id TEXT DEFAULT 'owner',
                tts_rate DOUBLE PRECISION DEFAULT 0.9, tts_volume INTEGER DEFAULT 50,
                tts_instruction TEXT, tts_auto_emotion BOOLEAN DEFAULT true,
                tts_emotion_scale DOUBLE PRECISION DEFAULT 1, tts_output_probability INTEGER,
                updated_at TIMESTAMP
            )
        """)
        await pool.execute_raw("""
            INSERT INTO tts_voice_profiles(id, voice_id, gender, enabled)
            VALUES ('a','voice-a','female',true),('b','voice-b','female',true),
                   ('old','retired','female',false),('m','voice-m','male',true)
        """)
        await pool.execute_raw("""
            INSERT INTO tts_voice_profiles(id, voice_id, gender, enabled, provider, model)
            VALUES ('history', 'old-library', 'female', false, 'stepfun', 'stepaudio-2.5-tts')
        """)
        await pool.execute_raw("""
            INSERT INTO ai_agents(id, tts_voice_id)
            VALUES ('new', NULL), ('existing', 'retired'), ('legacy', 'old-library'),
                   ('missing', 'lost-clone')
        """)
        monkeypatch.setattr(voices, "db", pool)
        monkeypatch.setattr(tts, "db", pool)
        monkeypatch.setattr(tts, "effective_tts_probability", AsyncMock(return_value=30))
        monkeypatch.setattr(tts, "delete_cloned_voice", AsyncMock())
        yield pool
    finally:
        if pool.is_connected():
            await pool.disconnect()
        await base.execute_raw(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        await base.disconnect()


def _settings(profile_id):
    return tts.AgentTtsPayload(
        voice_profile_id=profile_id, rate=1.1, volume=45, instruction="轻声",
        auto_emotion=False, emotion_scale=0,
    )


async def test_disabled_is_retained_only_by_its_owner(library, monkeypatch):
    response = await tts.update_agent_tts_config("existing", _settings("old"))
    assert response["voice_profile_id"] == "old"
    settings = await voices.get_agent_tts_settings("existing")
    assert (settings.voice_id, settings.instruction, settings.emotion_scale) == ("retired", "轻声", 0)
    with pytest.raises(HTTPException) as rejected:
        await tts.update_agent_tts_config("new", _settings("old"))
    assert rejected.value.status_code == 422
    assert await library.query_raw("SELECT tts_voice_id FROM ai_agents WHERE id='new'") == [{"tts_voice_id": None}]
    payload = tts.AgentTtsPreviewPayload(**_settings("old").model_dump(), text="喂")
    speech = SimpleNamespace(audio=b"wav", mime="audio/wav", duration_milliseconds=123,
                             billable_characters=1, cost_cny=0.01)
    synthesize = AsyncMock(return_value=speech)
    monkeypatch.setattr(tts, "synthesize_speech", synthesize)
    monkeypatch.setattr(tts, "record_tts_usage", AsyncMock())
    monkeypatch.setattr(tts, "resolve_agent_tts_model", AsyncMock(return_value=voices.TTS_MODEL))
    with pytest.raises(HTTPException) as denied:
        await tts.preview_agent_tts("new", payload)
    assert denied.value.status_code == 422
    assert (await tts.preview_agent_tts("existing", payload)).body == b"wav"
    synthesize.assert_awaited_once()
    assert synthesize.await_args.kwargs["voice_id"] == "retired"


async def test_concurrent_lazy_repairs_share_one_persisted_voice(library):
    jobs = [
        voices.get_agent_tts_settings("legacy") if index % 2
        else voices.ensure_agent_voice(SimpleNamespace(id="legacy"))
        for index in range(10)
    ]
    results = await asyncio.gather(*jobs)
    stored = (await library.query_raw("SELECT tts_voice_id FROM ai_agents WHERE id='legacy'"))[0]["tts_voice_id"]
    assert stored in {"voice-a", "voice-b"}
    assert {getattr(result, "voice_id", result) for result in results} == {stored}


async def test_concurrent_admin_pool_changes_keep_one_voice(library):
    results = await asyncio.gather(
        *(tts.update_voice_profile(profile, tts.VoiceProfilePatch(enabled=False)) for profile in ("a", "b")),
        return_exceptions=True,
    )
    assert [r.status_code for r in results if isinstance(r, HTTPException)] == [409]
    assert len(await library.query_raw("SELECT id FROM tts_voice_profiles WHERE gender='female' AND enabled")) == 1
    with pytest.raises(HTTPException) as last:
        await tts.delete_voice_profile("m")
    assert last.value.status_code == 409
    tts.delete_cloned_voice.assert_not_awaited()


async def test_deletion_sees_a_concurrent_new_owner(library, monkeypatch):
    # Simulate a different backend worker that holds an uncommitted selection.
    async with library.tx(timeout=timedelta(seconds=10)) as tx:
        monkeypatch.setattr(voices, "db", tx)
        chosen = await voices.assign_random_voice(agent_id="new", gender="female")
        deleting = asyncio.create_task(tts.delete_voice_profile(chosen.removeprefix("voice-")))
        await asyncio.sleep(0.05)
        assert not deleting.done()
    with pytest.raises(HTTPException) as in_use:
        await deleting
    assert in_use.value.status_code == 409
    tts.delete_cloned_voice.assert_not_awaited()


async def test_pending_provider_deletion_stays_out_of_draws_and_can_retry(library, monkeypatch):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def uncertain(voice_id):
        entered.set()
        await finish.wait()
        raise tts.SpeechSynthesisError("network failure")

    monkeypatch.setattr(tts, "delete_cloned_voice", uncertain)
    deleting = asyncio.create_task(tts.delete_voice_profile("a"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        assert await voices.assign_random_voice(agent_id="new", gender="female") == "voice-b"
        with pytest.raises(HTTPException) as denied:
            await tts.update_agent_tts_config("new", _settings("a"))
        assert denied.value.status_code == 422
    finally:
        finish.set()
        with pytest.raises(HTTPException) as failed:
            await deleting
        assert failed.value.status_code == 502
    assert await library.query_raw("SELECT enabled FROM tts_voice_profiles WHERE id='a'") == [{"enabled": False}]
    monkeypatch.setattr(tts, "delete_cloned_voice", AsyncMock())
    assert await tts.delete_voice_profile("a") == {"status": "ok"}
    assert not await library.query_raw("SELECT id FROM tts_voice_profiles WHERE id='a'")


async def test_missing_voice_never_silently_changes_speaker(library):
    with pytest.raises(LookupError, match="Bound voice unavailable"):
        await voices.get_agent_tts_settings("missing")
    with pytest.raises(LookupError, match="Bound voice unavailable"):
        await voices.ensure_agent_voice(SimpleNamespace(id="missing"))
    with pytest.raises(LookupError, match="Bound voice unavailable"):
        await voices.assign_random_voice(agent_id="missing", gender="female")
    editor = await tts.get_agent_tts_config("missing")
    assert editor["voice_id"] == "lost-clone" and editor["voice_profile_id"] is None
    await tts.update_agent_tts_config("missing", _settings("a"))
    assert (await voices.get_agent_tts_settings("missing")).voice_id == "voice-a"
