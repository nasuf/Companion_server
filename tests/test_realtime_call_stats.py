"""VOICE01.01: per-call diagnostics counters and summary (no transcript text)."""
import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.admin import realtime_calls as admin
from app.services.realtime_voice import call_stats as cs
from app.services.realtime_voice.call_stats import CallStats, percentiles
from tests import test_service_health_postgres


def test_percentiles_use_nearest_rank_and_report_none_when_empty():
    assert percentiles([]) is None
    assert percentiles([5]) == {"p50": 5, "p90": 5, "max": 5, "n": 1}
    p = percentiles([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    assert p == {"p50": 50, "p90": 90, "max": 100, "n": 10}


def test_first_audio_only_counts_after_a_user_turn_ended():
    s = CallStats()
    s.first_audio(at=5.0)  # greeting before any user turn: ignored
    assert s.first_audio_ms == []
    s.turn_ended(at=10.0)
    s.first_audio(at=10.4)
    s.first_audio(at=10.9)  # same turn, second reply chunk: ignored until next turn_ended
    assert s.first_audio_ms == [400]


def test_retrieval_and_injection_counts_feed_the_summary():
    s = CallStats(platform="ios", model="qwen-omni", vad_threshold=0.5, silence_ms=600)
    s.retrieval(0.25)
    s.retrieval(1.5, timed_out=True)
    s.retrieval_result(candidates=30, selected=4)
    s.retrieval_result(candidates=18, selected=5)
    s.reply_note(4)
    s.reply_note(0)  # small-talk reply carried no memories
    s.barge_ins = 2
    out = s.summary(turns=6, speech_turns=8, echo_dropped=1, memory_skipped=2,
                    mic={"seconds": 40.0, "peak_dbfs": -6.0}, usage={"responses": 6})
    assert out["environment"]["platform"] == "ios" and out["environment"]["vad_threshold"] == 0.5
    assert out["retrieval"]["timeouts"] == 1 and out["retrieval"]["count"] == 2
    assert out["retrieval"]["candidates"]["max"] == 30 and out["retrieval"]["selected"]["max"] == 5
    assert out["retrieval"]["rejected_total"] == (30 - 4) + (18 - 5)
    assert out["injection"]["replies"] == 2 and out["injection"]["replies_with_memories"] == 1
    assert out["injection"]["small_talk_skipped"] == 2
    assert out["turns"] == {"answered": 6, "speech_segments": 8, "echo_dropped": 1,
                            "barge_ins": 2, "client_interrupts": 0, "repeats": 0, "tool_calls": 0}
    assert out["samples"]["retrieval_ms"] == [250, 1500]


def test_metrics_never_collected_report_none_not_zero():
    out = CallStats().summary(turns=0, speech_turns=0, echo_dropped=0, memory_skipped=0, mic=None, usage=None)
    assert out["first_audio_ms"] is None and out["retrieval"]["latency_ms"] is None
    assert out["retrieval"]["candidates"] is None and out["retrieval"]["rejected_total"] is None
    assert out["usage"] is None


def test_samples_are_bounded():
    s = CallStats()
    for i in range(cs._MAX_SAMPLES + 50):
        s.retrieval(0.01)
        s.retrieval_result(candidates=2, selected=1)
    assert len(s.candidates) == len(s.selected) == cs._MAX_SAMPLES
    assert len(s.retrieval_ms) == cs._MAX_SAMPLES


# ── 落库与基线: 真 PG ─────────────────────────────────────────────────
world = test_service_health_postgres.world


@pytest.fixture
async def calls_db(world, monkeypatch):
    database, conv, space, user, _ = world
    monkeypatch.setattr("app.db.db", database)
    try:
        yield database, conv, space, user
    finally:
        await database.execute_raw("DELETE FROM realtime_call_sessions WHERE user_id=$1", user)


async def _store(database, user, conv, space, *, first_audio, retrieval, started=None, platform="ios"):
    s = CallStats(platform=platform, model="qwen-omni")
    if started:
        s.started_at = started
    for ms in first_audio:
        s.turn_ended(at=0.0)
        s.first_audio(at=ms / 1000)
    for ms in retrieval:
        s.retrieval(ms / 1000)
    s.retrieval_result(candidates=20, selected=3)
    s.reply_note(3)
    summary = s.summary(turns=len(first_audio), speech_turns=len(first_audio), echo_dropped=0,
                        memory_skipped=0, mic=None, usage=None)
    await cs.persist(s, summary, user_id=user, workspace_id=space, conversation_id=conv, agent_id="agent")


async def test_calls_are_stored_and_merged_into_a_baseline(calls_db):
    database, conv, space, user = calls_db
    await _store(database, user, conv, space, first_audio=[400, 600], retrieval=[300])
    await _store(database, user, conv, space, first_audio=[800], retrieval=[500, 900], platform="android")
    await _store(database, user, conv, space, first_audio=[5000], retrieval=[100],
                 started=datetime.now(UTC) - timedelta(days=30))  # outside the 7-day window

    out = await cs.baseline(user_id=user, days=7)
    assert out["call_count"] == 2 and len(out["calls"]) == 2
    assert out["baseline"]["first_audio_ms"] == {"p50": 600, "p90": 800, "max": 800, "n": 3}
    assert out["baseline"]["retrieval_ms"]["n"] == 3 and out["baseline"]["injected"]["max"] == 3
    newest = out["calls"][0]
    assert newest["platform"] == "android" and newest["turns"] == 1
    assert newest["rejected_total"] == 17 and newest["injection"]["replies_with_memories"] == 1
    # no transcript text anywhere in the row
    rows = await database.query_raw("SELECT stats::text AS s FROM realtime_call_sessions WHERE user_id=$1", user)
    assert all("text" not in r["s"] and "transcript" not in r["s"] for r in rows)

    wide = await cs.baseline(user_id=user, days=90, limit=1)
    assert wide["call_count"] == 3 and len(wide["calls"]) == 1
    assert (await cs.baseline(user_id=user, days=9999))["window"]["days"] == 90


async def test_a_failed_insert_never_breaks_the_hang_up(monkeypatch, caplog):
    monkeypatch.setattr("app.db.db", SimpleNamespace(execute_raw=AsyncMock(side_effect=RuntimeError("db down"))))
    await cs.persist(CallStats(), {}, user_id="u", workspace_id=None, conversation_id="c", agent_id="a")
    assert "call stats not stored" in caplog.text


async def test_admin_baseline_endpoint_passes_filters(monkeypatch):
    fake = AsyncMock(return_value={"calls": []})
    monkeypatch.setattr(cs, "baseline", fake)
    assert await admin.call_baseline(user_id="u", days=30, limit=20, _={}) == {"calls": []}
    fake.assert_awaited_once_with(user_id="u", days=30, limit=20)


def _summary(stats):
    return stats.summary(turns=2, speech_turns=3, echo_dropped=1, memory_skipped=1, mic=None, usage=None)


def test_continuity_collection_has_closed_keys_and_distinguishes_zero():
    stats = CallStats()
    assert _summary(stats)["continuity"] is None
    stats.ensure_continuity()
    stats.continuity("unknown-payload")
    for invalid in (-1, True, "account info", 1.5):
        stats.continuity("history_text", invalid)
    stats.continuity("history_voice", 2)
    stats.continuity("final_received")
    stats.continuity("final_saved")
    stats.continuity("final_drained")
    stats.continuity("corrections")
    stats.continuity("stale_suppressed", 4)
    stats.continuity("echo_rejected")
    stats.extraction_done()
    stats.continuity("history_voice", 999)
    snapshot = _summary(stats)["continuity"]
    assert snapshot["history_text"] == snapshot["extraction_started"] == 0
    assert snapshot["history_voice"] == 2 and snapshot["final_drained"] == 1
    assert snapshot["corrections"] == snapshot["echo_rejected"] == 1
    assert snapshot["stale_suppressed"] == 4 and snapshot["extraction_ms"] is None
    assert "unknown-payload" not in json.dumps(snapshot)


def test_style_optional_extension_requires_a_complete_single_pickup_and_valid_counts():
    stats = CallStats()
    stats.continuity("history_text", 3)
    snapshot = _summary(stats)["continuity"]
    now = datetime.now(UTC)
    legacy = {k: v for k, v in snapshot.items() if k not in cs._STYLE_COUNTERS}
    observed = cs._continuity(legacy, now, now)
    assert observed["history_text"] == 3 and observed["style"] is None
    assert cs._continuity(snapshot, now, now) == observed
    stats.continuity("persona_disabled")
    stats.continuity("tone_other")
    stats.continuity("state_failed", True)
    active = _summary(stats)["continuity"]
    active["tone_forged"] = "SECRET"
    group = cs._continuity(active, now, now)["style"]
    assert group == {**dict.fromkeys(cs._STYLE_COUNTERS, 0), "persona_disabled": 1}
    for invalid in (None, "SECRET", False, -1, 2**31):
        assert cs._continuity({**active, "tone_soft": invalid}, now, now) == observed
    assert cs._continuity({**active, "persona_loaded": 1}, now, now) == observed
    del active["state_late"]
    assert cs._continuity(active, now, now) == observed


async def test_style_counters_reach_admin_http_only_for_the_selected_user(
    calls_db, world, auth_header,
):
    _database, conv, space, user = calls_db
    admin_id = world[-1]
    stats = CallStats(platform="macos")
    measured = {
        "persona_degraded": 1, "habit_lines": 2,
        "state_refreshed": 2, "state_failed": 1, "state_late": 1,
        "tone_calm": 2, "tone_bright": 1, "tone_soft": 1, "tone_steady": 1,
    }
    for key, count in measured.items():
        stats.continuity(key, count)
    stats.continuity("persona_SECRET")
    stats.extraction_done()
    await cs.persist(stats, _summary(stats), user_id=user, workspace_id=space,
                     conversation_id=conv, agent_id="agent")
    app = FastAPI()
    app.include_router(admin.router)
    path = "/admin-api/realtime-calls/baseline"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        headers = auth_header(admin_id, "admin")
        assert (await client.get(path, headers=auth_header(user, "admin"))).status_code == 403
        assert not (await client.get(path, headers=headers, params={"user_id": admin_id})).json()["calls"]
        response = await client.get(path, headers=headers, params={"user_id": user})
    assert response.status_code == 200 and "SECRET" not in response.text
    [call] = response.json()["calls"]
    assert call["continuity"]["style"] == {**dict.fromkeys(cs._STYLE_COUNTERS, 0), **measured}


@pytest.mark.parametrize("events, expected", [
    ([], "not_run"),
    (["started"], "incomplete"),
    (["started", "ok"], "completed"),
    (["started", "failed"], "failed"),
    (["started", "failed", "disabled"], "disabled"),
    (["started", "failed", "retries", "started", "failed", "exhausted"], "exhausted"),
    (["started", "failed", "retries", "started", "ok"], "retried"),
])
def test_extraction_outcomes_do_not_infer_completion_from_the_hang_up(events, expected):
    stats = CallStats()
    stats.ensure_continuity()
    for event in events:
        stats.continuity("extraction_" + event)
    ended = datetime.now(UTC)
    snapshot = _summary(stats)["continuity"]
    assert cs._continuity(snapshot, ended, ended)["extraction_state"] == "pending"
    assert cs._continuity(snapshot, ended.replace(tzinfo=None),
                          ended + timedelta(minutes=15))["extraction_state"] == "unconfirmed"
    stats.extraction_done()
    observed = cs._continuity(_summary(stats)["continuity"], ended, ended)
    assert observed["extraction_state"] == expected
    if observed["extraction_ms"]:
        assert observed["extraction_ms"]["n"] == events.count("failed") + events.count("ok")


@pytest.mark.parametrize("platform", ["desktop", "windows", "macos"])
async def test_late_extraction_receipt_is_scoped_idempotent_and_preserves_call_stats(calls_db, platform):
    database, conv, space, user = calls_db
    other = CallStats(platform="unknown", started_at=datetime.now(UTC)-timedelta(minutes=1))
    other.ensure_continuity()
    s = CallStats(platform=platform, model="synthetic")
    s.reply_note(2)
    s.continuity("persona_loaded")
    s.continuity("tone_disabled", 2)
    s.continuity("sync_media")
    s.continuity("extraction_started")
    for stats in (other, s):
        await cs.persist(stats, _summary(stats), user_id=user, workspace_id=space,
                         conversation_id=conv, agent_id="agent")
    before = await cs.baseline(user_id=user)
    assert before["calls"][0]["continuity"]["extraction_state"] == "pending"
    s.continuity("extraction_noise", 2)
    s.continuity("extraction_ok")
    from app.services.runtime.tasks import pending_background_tasks

    prior = set(pending_background_tasks())
    s.extraction_done()
    s.extraction_done()
    added = set(pending_background_tasks()) - prior
    assert len(added) == 1
    await asyncio.gather(*added)
    result = await cs.baseline(user_id=user)
    newest, untouched = result["calls"]
    assert newest["platform"] == platform and newest["injection"]["replies_with_memories"] == 1
    assert newest["continuity"]["extraction_state"] == "completed"
    style = newest["continuity"]["style"]
    assert style == before["calls"][0]["continuity"]["style"]
    assert style["persona_loaded"] == 1 and style["tone_disabled"] == 2
    assert untouched["continuity"]["style"] is None
    assert newest["continuity"]["extraction_noise"] == 2 and newest["continuity"]["sync_media"] == 1
    assert result["baseline"]["injected"]["n"] == 1
    assert untouched["continuity"]["extraction_state"] == "pending"
    assert not (await cs.baseline(user_id="different"))["calls"]
    await database.execute_raw("DELETE FROM realtime_call_sessions WHERE id=$1", newest["id"])
    await cs._update_receipt(newest["id"], s._snapshot())
    assert (await cs.baseline(user_id=user))["call_count"] == 1


async def test_worker_finishing_during_insert_is_not_lost(monkeypatch):
    stats = CallStats()
    stats.ensure_continuity()

    async def execute(statement, *_):
        if "INSERT" in statement:
            stats.continuity("extraction_started")
            stats.continuity("extraction_ok")
            stats.extraction_done()

    db = SimpleNamespace(execute_raw=AsyncMock(side_effect=execute))
    monkeypatch.setattr("app.db.db", db)
    await cs.persist(stats, _summary(stats), user_id="u", workspace_id=None, conversation_id="c", agent_id="a")
    insert, update = db.execute_raw.await_args_list
    assert insert.args[1] == update.args[1]
    assert json.loads(update.args[2])["extraction_finished"] is True
    assert json.loads(update.args[2])["extraction_ok"] == 1


async def test_failed_receipt_leaks_no_error_content(monkeypatch, caplog):
    db = SimpleNamespace(execute_raw=AsyncMock(side_effect=RuntimeError("SECRET")))
    monkeypatch.setattr("app.db.db", db)
    await cs._update_receipt("u", {})
    assert "extraction metrics not updated" in caplog.text and "SECRET" not in caplog.text


async def test_admin_read_is_bounded_and_filters_unexpected_nested_data(monkeypatch):
    s = CallStats()
    s.ensure_continuity()
    stats = _summary(s)
    stats["continuity"]["injected_content"] = "SECRET"
    stats["injection"]["content"] = "SECRET"
    stats["samples"]["injected"] = [7] * 1000
    stats["samples"]["first_audio_ms"] = ["SECRET", None, -1, False]
    stats["first_audio_ms"] = {"p50": 1, "p90": 2, "max": 3, "n": 4, "note": "SECRET"}
    now = datetime.now(UTC)
    row = {"id": "i", "started_at": now, "ended_at": now, "duration_s": 4, "platform": "macos", "model": "m", "stats": stats}
    old = dict(row, id="ii", stats={"continuity": {"extraction_finished": True, "invalid": "SECRET"}})
    db = SimpleNamespace(query_raw=AsyncMock(return_value=[row,old,row,row]))
    monkeypatch.setattr("app.db.db", db)
    monkeypatch.setattr(cs, "_MAX_CALLS", 3)
    out = await cs.baseline()
    assert out["call_count"] == 3 and out["call_limit_reached"]
    assert out["baseline"]["injected"]["n"] == 12 and out["baseline"]["first_audio_ms"] is None
    assert out["calls"][1]["continuity"] is None
    assert out["calls"][0]["continuity"]["history_voice"] == 0
    assert "SECRET" not in json.dumps(out)


async def test_http_endpoint_requires_current_admin_role_and_strict_query_bounds(
    monkeypatch, mock_current_accounts, auth_header,
):
    app = FastAPI()
    app.include_router(admin.router)
    query = AsyncMock(return_value={"calls":[]})
    monkeypatch.setattr(cs, "baseline", query)
    path = "/admin-api/realtime-calls/baseline"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get(path)).status_code == 401
        # An old admin claim must fail when the database role is ordinary.
        assert (await client.get(path, headers=auth_header("user", "admin"))).status_code == 403
        headers = auth_header("admin", "admin")
        for params in ({"days": 91}, {"limit": 201}, {"days": 0}, {"user_id":"x"*201}):
            assert (await client.get(path, params=params, headers=headers)).status_code == 422
        query.assert_not_awaited()
        response = await client.get(path, params={"user_id":"owner","days":7,"limit":10}, headers=headers)
        assert response.status_code == 200
        query.assert_awaited_once_with(user_id="owner", days=7, limit=10)


async def test_actual_hangup_worker_completes_after_snapshot(monkeypatch, calls_db):
    from app.services.realtime_voice import persist
    from app.services.runtime.tasks import pending_background_tasks

    _database, conv, space, user = calls_db
    s = CallStats()
    s.ensure_continuity()
    output = persist.CallMemoryBuffer(user_id=user, workspace_id=space, conversation_id=conv, agent_id="a")
    output.stats = s
    output.record("non-public-id", user=True)
    monkeypatch.setattr(persist, "_FINAL_RETRY_DELAYS_S", (0,))
    monkeypatch.setattr(persist, "_run_extraction", AsyncMock(side_effect=[False, True]))
    await cs.persist(s, _summary(s), user_id=user, workspace_id=space, conversation_id=conv, agent_id="a")
    prior = set(pending_background_tasks())
    output.finish()
    # The serial extraction consumer schedules one independent receipt update.
    for _ in range(2):
        await asyncio.gather(*(set(pending_background_tasks()) - prior))
    payload = await cs.baseline(user_id=user)
    assert "non-public-id" not in json.dumps(payload)
    counters = payload["calls"][0]["continuity"]
    assert counters["extraction_state"] == "retried"
    assert counters["extraction_retries"] == counters["extraction_ok"] == counters["extraction_failed"] == 1
    assert counters["extraction_started"] == counters["extraction_ms"]["n"] == 2
