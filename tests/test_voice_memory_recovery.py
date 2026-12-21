"""Voice/text provenance, checkpoint recovery, and the existing SQL/Redis guards."""

import asyncio
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.chat import post_process as post
from app.services.memory.recording import call_noise, pipeline, watermark
from app.services.memory.recording.outcomes import (
    MemorySideOutcome,
    active_checkpoint,
    observe_checkpoint,
)
from app.services.realtime_voice import persist
from app.services.realtime_voice.call_stats import CallStats
from app.services.runtime.user_erasure import conversation_write_scope
from prisma import Json

# ruff: noqa: F811 -- pytest fixtures are imported by name
from tests.test_memory_chat_sources import chat, observations, redis  # noqa: F401
from tests.test_memory_receipts_postgres import ledger, origins  # noqa: F401


def _fact(content, indices):
    return {
        "content": content,
        "source_indices": indices,
        "importance": 0.6,
        "main_category": "生活",
        "sub_category": "其他",
    }


@pytest.mark.parametrize(
    "indices,applies",
    [
        ([1], False),
        ([2], True),
        ([2, 1], True),
        ([1, 2], True),
        (None, True),
        ([], True),
        ([1, 1], True),
        ([False], True),
        ([0], True),
        ([-1], True),
        ([3], True),
        (["1"], True),
    ],
)
def test_mixed_provenance_does_not_bypass_noise_filter(indices, applies):
    text = {"metadata": None}
    voice = {"metadata": {"channel": "realtime_voice"}}
    mixed = call_noise.call_sources([text, voice])
    assert call_noise.uses_call_source(mixed, indices) == applies
    assert call_noise.uses_call_source(call_noise.call_sources([voice]), indices)
    assert not call_noise.uses_call_source(call_noise.call_sources([text]), indices)


async def test_mixed_fact_skip_and_text_fact_are_durable_in_original_order(ledger):
    db, _, _, msg, args, extract = ledger
    # A SQL ORDER BY id returns these in the opposite order. Proposals must
    # still be resolved in the order presented to the extractor.
    voice = await db.message.create(
        data={
            "id": "00-" + msg.id,
            "role": "user",
            "conversationId": msg.conversationId,
            "content": "我这边听得清",
            "hiddenFromTimeline": True,
            "metadata": Json({"channel": "realtime_voice"}),
        }
    )
    extract.return_value = {
        "memories": [
            _fact("用户询问下次展览定在什么地方", [1]),
            _fact("用户说自己这边听得清", [2]),
            _fact("用户测试信号", [1, 2]),
            _fact("用户听到了声音", []),
            _fact("用户计划周日给妈妈打电话", [2]),
        ]
    }
    args.update(
        evidence_message_ids=[msg.id, voice.id],
        new_conversation=args["new_conversation"] + "\nuser: " + voice.content,
    )
    with observe_checkpoint() as count:
        ids = await pipeline.process_memory_pipeline(**args)
    assert count.skipped == 3
    assert len(ids) == 2
    with observe_checkpoint() as replay:
        again = await pipeline.process_memory_pipeline(**args)
    assert set(again) == set(ids) and replay.skipped == 0
    extract.assert_awaited_once()
    rows = await db.query_raw(
        """
        SELECT w.fact_index,w.status FROM memory_write_receipts w
        JOIN memory_extraction_batches b ON b.id=w.batch_id
        WHERE b.conversation_id=$1 ORDER BY w.fact_index""",
        msg.conversationId,
    )
    assert [r["status"] for r in rows] == [
        "written",
        "skipped",
        "skipped",
        "skipped",
        "written",
    ]


async def test_pending_voice_plan_uses_own_sources_when_resumed_from_text(ledger):
    db, _, _, msg, args, extract = ledger
    voice = await db.message.create(
        data={
            "role": "user",
            "conversationId": msg.conversationId,
            "content": "能听见",
            "hiddenFromTimeline": True,
            "metadata": Json({"channel": "realtime_voice"}),
        }
    )
    extract.side_effect = [
        {"_extraction_error": True},
        {"memories": [_fact("用户听到了声音", [1])]},
        {"memories": [_fact("用户询问下次展览时间", [1])]},
    ]
    with pytest.raises(pipeline.MemoryExtractionError):
        await pipeline.process_memory_pipeline(
            **dict(
                args, evidence_message_ids=[voice.id], new_conversation="user: 能听见"
            )
        )
    with observe_checkpoint() as count:
        result = await pipeline.process_memory_pipeline(**args)
    assert count.skipped == 1 and len(result) == 1
    statuses = await db.query_raw(
        """
        SELECT s.message_id,w.status FROM memory_write_receipts w
        JOIN memory_extraction_sources s ON s.batch_id=w.batch_id
        WHERE s.message_id=ANY($1::text[])""",
        [msg.id, voice.id],
    )
    assert {r["message_id"]: r["status"] for r in statuses} == {
        voice.id: "skipped",
        msg.id: "written",
    }


async def test_earlier_explicit_checkpoint_survives_first_text_admission(chat):
    db, uid, wid, msg = chat
    conv = msg.conversationId

    async def add(text, n, **metadata):
        return await db.message.create(
            data={
                "role": "user",
                "conversationId": conv,
                "content": text,
                "createdAt": msg.createdAt + timedelta(seconds=n),
                "metadata": Json(metadata),
                "hiddenFromTimeline": bool(metadata),
            }
        )

    older = await add("周六南门", 1, channel="realtime_voice")
    change = await add("现在是周日东门", 2, channel="realtime_voice")
    typed = await add("所以约在哪里？", 3)
    # Simulate immediate text engagement before the call's last worker runs.
    await post._bg_memory_pipeline(uid, [], conv, wid, source_message_ids=[typed.id])
    before = await watermark.get_watermark(conv, "user")
    assert watermark.progress_time(before) == typed.createdAt
    pipeline.extract_memories.reset_mock()

    async def retry():
        return await post._bg_memory_pipeline(
            uid, [], conv, wid, source_message_ids=[change.id]
        )

    left, right = await asyncio.gather(retry(), retry())
    assert sorted(x[0].status for x in (left, right)) == [
        "completed",
        "no_new_messages",
    ]
    assert all(x[0].progress == "unchanged" for x in (left, right))
    assert (await watermark.get_watermark(conv, "user")).raw == before.raw
    pipeline.extract_memories.assert_awaited_once()
    assert pipeline.extract_memories.await_args.args[0] == "user: " + change.content
    assert (
        older.content
        in pipeline.extract_memories.await_args.kwargs["context_conversation"]
    )
    rows = await db.query_raw(
        "SELECT message_id FROM memory_extraction_sources WHERE message_id=ANY($1::text[])",
        [older.id, change.id, typed.id],
    )
    assert {r["message_id"] for r in rows} == {typed.id, change.id}


async def test_late_admission_lookup_failure_never_advances_progress(chat, monkeypatch):
    _, uid, wid, msg = chat
    await watermark.set_watermark(msg.conversationId, "user", msg.createdAt)
    monkeypatch.setattr(post, "_fetch_new_side_messages", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        post, "db", SimpleNamespace(query_raw=AsyncMock(side_effect=OSError("private")))
    )
    recent = [
        {
            "role": "user",
            "id": msg.id,
            "_explicit_source": True,
            "createdAt": msg.createdAt,
        }
    ]
    result = await post._run_memory_side(
        uid, recent, msg.conversationId, side="user", workspace_id=wid
    )
    assert result.reason == "backlog_unavailable" and result.progress == "unchanged"
    pipeline.extract_memories.assert_not_called()


def _buffer():
    buf = persist.CallMemoryBuffer(
        user_id="u", workspace_id="w", conversation_id="c", agent_id="a"
    )
    buf.stats = CallStats()
    buf.stats.ensure_continuity()
    return buf


def _stats(buf):
    return buf.stats.summary(
        turns=0, speech_turns=0, echo_dropped=0, memory_skipped=0, mic=None, usage=None
    )["continuity"]


async def test_retry_without_new_speech_and_continue_in_same_call(monkeypatch):
    monkeypatch.setattr(persist, "_RETRY_DELAYS_S", (0.001,))

    async def run(**kwargs):
        active_checkpoint().skipped += 1
        return extractor.await_count > 1

    extractor = AsyncMock(side_effect=run)
    monkeypatch.setattr(persist, "_run_extraction", extractor)
    buf = _buffer()
    buf.record("m1", user=True)
    buf._checkpoint()
    await asyncio.wait_for(buf._worker, 1)
    assert not buf._pending
    buf.record("m1", user=True)
    buf.record("m2", user=True)
    buf.finish()
    await buf._worker
    assert [c.kwargs["message_ids"] for c in extractor.await_args_list] == [
        ["m1"],
        ["m1"],
        ["m2"],
    ]
    stats = _stats(buf)
    assert (
        stats["extraction_started"],
        stats["extraction_ok"],
        stats["extraction_failed"],
        stats["extraction_retries"],
        stats["extraction_noise"],
    ) == (3, 2, 1, 1, 3)
    assert stats["extraction_finished"] is True


async def test_hangup_wakes_backoff_and_rechecks_ids_once(monkeypatch):
    monkeypatch.setattr(persist, "_RETRY_DELAYS_S", (300.0,))
    extractor = AsyncMock(side_effect=[False, True])
    monkeypatch.setattr(persist, "_run_extraction", extractor)
    buf = _buffer()
    buf.record("m1", user=True)
    buf._checkpoint()
    await asyncio.sleep(0)
    buf.record("m2", user=True)
    buf.finish()
    await asyncio.wait_for(buf._worker, 1)
    assert extractor.await_args.kwargs["message_ids"] == ["m1", "m2"]
    assert _stats(buf)["extraction_retries"] == 1


async def test_retries_exhaust_bounded_budget_then_recover_on_hangup(monkeypatch):
    monkeypatch.setattr(persist, "_RETRY_DELAYS_S", (0.001,))
    monkeypatch.setattr(persist, "_FINAL_RETRY_DELAYS_S", (0.001,))
    monkeypatch.setattr(persist, "_ATTEMPT_TIMEOUT_S", 0.05)

    async def stalled(**kw):
        await asyncio.Event().wait()

    extractor = AsyncMock(side_effect=stalled)
    monkeypatch.setattr(persist, "_run_extraction", extractor)
    buf = _buffer()
    buf.record("a", user=True)
    buf._checkpoint()
    await asyncio.wait_for(buf._worker, 1)
    assert extractor.await_count == 2
    assert _stats(buf)["extraction_exhausted"] == 1
    buf.record("b", user=True)
    assert buf._timer is not None
    extractor.side_effect = [False, True]
    buf.finish()
    await asyncio.wait_for(buf._worker, 1)
    assert extractor.await_count == 4 and not buf._pending
    assert _stats(buf)["extraction_retries"] == 3
    assert _stats(buf)["extraction_finished"]


async def test_empty_close_and_disabled_prompt_are_terminal(monkeypatch):
    buf = _buffer()
    buf.finish()
    assert _stats(buf)["extraction_finished"]
    buf = _buffer()
    disabled = AsyncMock(
        return_value=[
            MemorySideOutcome("user", "disabled", "prompt_disabled"),
            MemorySideOutcome("ai", "no_new_messages", "no_new_messages", 0),
        ]
    )
    monkeypatch.setattr(post, "_bg_memory_pipeline", disabled)
    buf.record("a", user=True)
    buf.finish()
    await asyncio.wait_for(buf._worker, 1)
    disabled.assert_awaited_once()
    stats = _stats(buf)
    assert stats["extraction_disabled"] == stats["extraction_failed"] == 1
    assert stats["extraction_ok"] == stats["extraction_retries"] == 0


async def test_hangup_while_failing_skips_wait_and_starts_separate_final_budget(
    monkeypatch,
):
    monkeypatch.setattr(persist, "_RETRY_DELAYS_S", (300.0,))
    monkeypatch.setattr(persist, "_FINAL_RETRY_DELAYS_S", (0.001,))
    started = asyncio.Event()
    fail_now = asyncio.Event()

    async def run(**kwargs):
        started.set()
        await fail_now.wait()
        return extractor.await_count == 3

    extractor = AsyncMock(side_effect=run)
    monkeypatch.setattr(persist, "_run_extraction", extractor)
    buf = _buffer()
    buf.record("first", user=True)
    buf._checkpoint()
    await asyncio.wait_for(started.wait(), 1)
    buf.finish()
    fail_now.set()
    await asyncio.wait_for(buf._worker, 1)
    assert extractor.await_count == 3 and not buf._pending
    assert _stats(buf)["extraction_retries"] == 2


async def test_more_input_before_exhaustion_gets_one_cooldown_and_no_infinite_loop(
    monkeypatch,
):
    monkeypatch.setattr(persist, "_RETRY_DELAYS_S", ())
    monkeypatch.setattr(persist, "_FINAL_RETRY_DELAYS_S", ())
    monkeypatch.setattr(persist, "_CHECKPOINT_DELAY_S", 0.02)
    monkeypatch.setattr(persist, "_EXTRACTION_BATCH", 1)
    buf = _buffer()

    async def run(**kwargs):
        if extractor.await_count == 1:
            buf.record("later", user=True)
        return False

    extractor = AsyncMock(side_effect=run)
    monkeypatch.setattr(persist, "_run_extraction", extractor)
    buf.record("first", user=True)
    await asyncio.wait_for(buf._worker, 1)
    assert buf._timer is not None
    await asyncio.sleep(0.08)
    assert extractor.await_count == 2 and buf._timer is None
    buf.finish()
    await asyncio.wait_for(buf._worker, 1)
    assert extractor.await_count == 3
    assert _stats(buf)["extraction_exhausted"] == 3
    assert _stats(buf)["extraction_ok"] == 0


async def test_bounded_backlog_round_retries_then_reports_completion(monkeypatch):
    monkeypatch.setattr(persist, "_MAX_EXTRACTION_ROUNDS", 1)
    monkeypatch.setattr(persist, "_FINAL_RETRY_DELAYS_S", (0.001,))
    outcomes = [
        [
            MemorySideOutcome(side, "completed", "processed", 0, has_more=more)
            for side in ("user", "ai")
        ]
        for more in [True, False]
    ]
    process = AsyncMock(side_effect=outcomes)
    monkeypatch.setattr(post, "_bg_memory_pipeline", process)
    buf = _buffer()
    buf.record("first", user=True)
    buf.finish()
    await asyncio.wait_for(buf._worker, 2)
    stats = _stats(buf)
    assert process.await_count == 2 and not buf._pending
    assert (
        stats["extraction_exhausted"]
        == stats["extraction_ok"]
        == stats["extraction_failed"]
        == 1
    )


async def test_first_call_admission_does_not_skip_later_text_worker(chat):
    db, uid, wid, msg = chat
    conv = msg.conversationId
    reply = await db.message.create(
        data={
            "conversationId": conv,
            "role": "assistant",
            "content": "那我带一把蓝伞。",
            "createdAt": msg.createdAt + timedelta(seconds=1),
            "metadata": Json({"achievement_turn_id": "original"}),
        }
    )
    voice = []
    for i, role in enumerate(("user", "assistant")):
        voice.append(
            await db.message.create(
                data={
                    "conversationId": conv,
                    "role": role,
                    "content": "东门见",
                    "createdAt": msg.createdAt + timedelta(seconds=2 + i),
                    "metadata": Json({"channel": "realtime_voice"}),
                    "hiddenFromTimeline": True,
                }
            )
        )
    await post._bg_memory_pipeline(
        uid, [], conv, wid, source_message_ids=[v.id for v in voice]
    )
    pipeline.extract_memories.reset_mock()
    done = await post._bg_memory_pipeline(
        uid,
        [{"id": msg.id, "role": "user"}],
        conv,
        wid,
        source_message_ids=[msg.id],
        reply_turn_id="original",
    )
    assert all(r.status == "completed" and r.progress == "unchanged" for r in done)
    assert {c.args[0] for c in pipeline.extract_memories.await_args_list} == {
        "user: " + msg.content,
        "assistant: " + reply.content,
    }
    for i, side in enumerate(("user", "ai")):
        assert (
            watermark.progress_time(await watermark.get_watermark(conv, side))
            == voice[i].createdAt
        )


async def test_prior_mixed_policy_commit_can_finish_without_duplicate_writes(
    ledger, monkeypatch
):
    from app.services.memory.recording import receipt_followups

    db, _, _, msg, args, extract = ledger
    voice = await db.message.create(
        data={
            "role": "user",
            "conversationId": msg.conversationId,
            "content": "我能听清",
            "metadata": Json({"channel": "realtime_voice"}),
        }
    )
    args.update(
        evidence_message_ids=[msg.id, voice.id],
        new_conversation=args["new_conversation"] + "\nuser: " + voice.content,
    )
    extract.return_value = {
        "memories": [_fact("用户听到了声音", [2]), _fact("用户下周会到东门", [1])]
    }
    # Simulate a frozen plan left mid-commit by the previous policy: its
    # first receipt is immutable even though new admissions now skip noise.
    with monkeypatch.context() as old:
        old.setattr(pipeline, "uses_call_source", lambda *args: False)
        old.setattr(
            receipt_followups,
            "finish_followups",
            AsyncMock(side_effect=OSError("interrupted")),
        )
        with pytest.raises(pipeline.MemoryExtractionError):
            await pipeline.process_memory_pipeline(**args)
    before = await db.query_raw(
        "SELECT memory_id FROM memory_write_receipts WHERE status='written'"
    )
    assert len(before) == 1
    result = await pipeline.process_memory_pipeline(**args)
    assert before[0]["memory_id"] in result
    assert len(set(result)) == 2
    extract.assert_awaited_once()


async def test_presence_update_error_redacts_provider_content(monkeypatch, caplog):
    from app.services.proactive import state

    monkeypatch.setattr(
        state,
        "mark_user_replied_for_conversation",
        AsyncMock(side_effect=OSError("PRIVATE")),
    )
    await persist._mark_present("synthetic")
    assert "PRIVATE" not in caplog.text and "OSError" in caplog.text


async def test_pre_restore_checkpoint_cannot_rebind_or_advance_current_cursor(
    chat, monkeypatch
):
    from app.services.memory.recording import receipts
    from app.services.memory.recording.outcomes import MemoryProgressError

    db, uid, wid, msg = chat
    conv = msg.conversationId
    # The generic Redis test fixture substitutes a no-op owner scope.
    # This test needs the real short transaction for the CAS generation fence.
    monkeypatch.setattr(
        watermark.user_erasure,
        "conversation_write_scope",
        partial(conversation_write_scope, database=db),
    )
    old = await db.conversation.find_unique(where={"id": conv})
    buf = persist.CallMemoryBuffer(
        user_id=uid,
        workspace_id=wid,
        conversation_id=conv,
        agent_id=old.agentId,
        conversation_generation=old.executionGeneration,
    )
    buf.stats = CallStats()
    buf.record(msg.id, user=True)
    await db.conversation.update(where={"id": conv}, data={"isDeleted": True})
    new = await db.conversation.update(where={"id": conv}, data={"isDeleted": False})
    assert old.executionGeneration != new.executionGeneration
    buf.finish()
    await asyncio.wait_for(buf._worker, 3)
    assert (
        _stats(buf)["extraction_failed"] == 1 and _stats(buf)["extraction_retries"] == 0
    )
    pipeline.extract_memories.assert_not_called()
    with observe_checkpoint(
        conversation_generation=old.executionGeneration, agent_id=old.agentId
    ):
        with pytest.raises(MemoryProgressError, match="scope_invalid"):
            await watermark.set_watermark(conv, "user", msg.createdAt)
        with pytest.raises(receipts.ExecutionScopeExpired):
            await receipts.record_policy_skips(
                user_id=uid,
                workspace_id=wid,
                conversation_id=conv,
                side="user",
                message_ids=[msg.id],
            )
        with pytest.raises(pipeline.MemoryExtractionError) as error:
            await pipeline.process_memory_pipeline(
                user_id=uid,
                workspace_id=wid,
                side="user",
                evidence_conversation_id=conv,
                evidence_message_ids=[msg.id],
                new_conversation="user: " + msg.content,
            )
        assert error.value.kind == "source_invalid"
    assert await watermark.get_watermark(conv, "user") is None
    # A fresh checkpoint still operates normally.
    with observe_checkpoint(
        conversation_generation=new.executionGeneration, agent_id=new.agentId
    ):
        done = await post._bg_memory_pipeline(
            uid, [], conv, wid, source_message_ids=[msg.id]
        )
    assert done[0].status == "completed" and done[0].progress == "advanced"


async def test_same_timestamp_late_voice_is_processed_once_without_rolling_back(chat):
    db, uid, wid, msg = chat
    voice = await db.message.create(
        data={
            "id": "00-" + msg.id,
            "role": "user",
            "conversationId": msg.conversationId,
            "createdAt": msg.createdAt,
            "content": "改为下午三点",
            "metadata": Json({"channel": "realtime_voice"}),
        }
    )
    await post._bg_memory_pipeline(
        uid, [], msg.conversationId, wid, source_message_ids=[msg.id]
    )
    before = await watermark.get_watermark(msg.conversationId, "user")
    pipeline.extract_memories.reset_mock()
    for state in ["completed", "no_new_messages"]:
        done = await post._bg_memory_pipeline(
            uid, [], msg.conversationId, wid, source_message_ids=[voice.id]
        )
        assert done[0].status == state and done[0].progress == "unchanged"
    assert (await watermark.get_watermark(msg.conversationId, "user")).raw == before.raw
    pipeline.extract_memories.assert_awaited_once()


async def test_late_checkpoint_retry_after_forget_cannot_resurrect_the_old_fact(
    chat, ledger, monkeypatch
):
    from app.services.memory.recording import receipt_followups
    from tests.test_memory_receipts_postgres import _forget

    db, uid, wid, msg, _, extract = ledger
    conv = await db.conversation.find_unique(where={"id": msg.conversationId})
    await db.message.update(
        where={"id": msg.id},
        data={
            "metadata": Json({"channel": "realtime_voice"}),
            "hiddenFromTimeline": True,
        },
    )
    monkeypatch.setattr(
        watermark.user_erasure,
        "conversation_write_scope",
        partial(conversation_write_scope, database=db),
    )
    monkeypatch.setattr(pipeline, "extract_memories", extract)
    monkeypatch.setattr(persist, "_FINAL_RETRY_DELAYS_S", (0.005,))
    committed = asyncio.Event()
    resume = asyncio.Event()
    original = receipt_followups.finish_followups

    async def fail_first(*args, **kwargs):
        if not committed.is_set():
            committed.set()
            await resume.wait()
            raise OSError("simulated followup outage")
        await original(*args, **kwargs)

    monkeypatch.setattr(receipt_followups, "finish_followups", fail_first)
    buf = persist.CallMemoryBuffer(
        user_id=uid,
        workspace_id=wid,
        conversation_id=conv.id,
        agent_id=conv.agentId,
        conversation_generation=conv.executionGeneration,
    )
    buf.stats = CallStats()
    buf.record(msg.id, user=True)
    buf.finish()
    try:
        await asyncio.wait_for(committed.wait(), 5)
        rows = await db.query_raw(
            """SELECT w.memory_id FROM memory_write_receipts w
            JOIN memory_extraction_batches b ON w.batch_id=b.id WHERE b.conversation_id=$1""",
            conv.id,
        )
        assert len(rows) == 1
        assert await _forget(db, monkeypatch, uid, [rows[0]["memory_id"]]) == 1
        assert await watermark.get_watermark(conv.id, "user") is None
    finally:
        resume.set()
        await asyncio.wait_for(buf._worker, 5)
    assert _stats(buf)["extraction_failed"] == _stats(buf)["extraction_ok"] == 1
    assert _stats(buf)["extraction_retries"] == 1
    assert (
        watermark.progress_time(await watermark.get_watermark(conv.id, "user"))
        == msg.createdAt
    )
    live = await db.usermemory.find_many(
        where={"userId": uid, "isArchived": False, "content": {"startswith": "用户"}}
    )
    assert [m.content for m in live] == ["用户参加了合成读书活动"]
    extract.assert_awaited_once()


async def test_failed_cas_after_sql_commit_only_retries_acknowledgement(
    chat, ledger, monkeypatch
):
    from app.services.memory.recording.outcomes import MemoryProgressError

    db, uid, wid, msg, _, extract = ledger
    conv = await db.conversation.find_unique(where={"id": msg.conversationId})
    await db.message.update(
        where={"id": msg.id},
        data={
            "metadata": Json({"channel": "realtime_voice"}),
            "hiddenFromTimeline": True,
        },
    )
    monkeypatch.setattr(pipeline, "extract_memories", extract)
    monkeypatch.setattr(
        watermark.user_erasure,
        "conversation_write_scope",
        partial(conversation_write_scope, database=db),
    )
    monkeypatch.setattr(persist, "_FINAL_RETRY_DELAYS_S", (0.005,))
    original = post.set_watermark
    calls = 0

    async def transient(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise MemoryProgressError("watermark_write_unavailable")
        await original(*args, **kwargs)

    monkeypatch.setattr(post, "set_watermark", transient)
    buf = persist.CallMemoryBuffer(
        user_id=uid,
        workspace_id=wid,
        conversation_id=conv.id,
        agent_id=conv.agentId,
        conversation_generation=conv.executionGeneration,
    )
    buf.stats = CallStats()
    buf.record(msg.id, user=True)
    buf.finish()
    await asyncio.wait_for(buf._worker, 5)
    assert calls == 2 and _stats(buf)["extraction_retries"] == 1
    extract.assert_awaited_once()
    assert (
        watermark.progress_time(await watermark.get_watermark(conv.id, "user"))
        == msg.createdAt
    )
    rows = await db.query_raw(
        """SELECT w.fact_index,w.status FROM memory_write_receipts w
        JOIN memory_extraction_batches b ON b.id=w.batch_id
        WHERE b.conversation_id=$1 ORDER BY w.fact_index""",
        conv.id,
    )
    assert rows == [
        {"fact_index": 0, "status": "written"},
        {"fact_index": 1, "status": "written"},
    ]
    assert (
        await db.memorychangelog.count(where={"userId": uid, "operation": "insert"})
        == 2
    )


async def test_scoped_transcript_writes_lock_lifecycle_and_preserve_spoken_time(
    origins, monkeypatch
):
    db, uid, wid, _, msg, _, _, users, agents, spaces, convs = origins
    monkeypatch.setattr(persist, "db", db)
    monkeypatch.setattr(persist, "_mark_present", AsyncMock())
    conv = await db.conversation.find_unique(where={"id": msg.conversationId})
    options = {
        "user_id": uid,
        "workspace_id": wid,
        "conversation_id": conv.id,
        "agent_id": conv.agentId,
        "conversation_generation": conv.executionGeneration,
        "model": "synthetic",
    }
    spoken = msg.createdAt - timedelta(seconds=35)
    user = await persist.save_user_transcript(
        **options, text="周六去看展", spoken_at=spoken
    )
    reply = await persist.save_assistant_transcript(
        **options,
        text="东门见",
        user_message_id=user,
        interrupted=False,
        spoken_at=spoken + timedelta(seconds=1),
    )
    rows = await db.message.find_many(
        where={"id": {"in": [user, reply]}}, order={"createdAt": "asc"}
    )
    assert [(m.role, m.createdAt, m.hiddenFromTimeline) for m in rows] == [
        ("user", spoken, True),
        ("assistant", spoken + timedelta(seconds=1), True),
    ]
    assert rows[1].metadata["reply_to"] == user
    other = await db.message.create(
        data={"role": "user", "content": "foreign", "conversationId": convs[-1]}
    )
    for change in [
        {"agent_id": agents[-1]},
        {"user_id": users[-1]},
        {"workspace_id": spaces[-1]},
        {"workspace_id": None},
        {"conversation_id": convs[-1]},
        {"conversation_generation": None},
    ]:
        with pytest.raises(persist.ExecutionScopeExpired):
            await persist.save_user_transcript(
                **(options | change), text="不属于当前会话"
            )
    with pytest.raises(persist.ExecutionScopeExpired):
        await persist.save_assistant_transcript(
            **options, text="不应链接", user_message_id=other.id, interrupted=False
        )

    await db.chatworkspace.update(where={"id": wid}, data={"status": "archived"})
    with pytest.raises(persist.ExecutionScopeExpired):
        await persist.save_user_transcript(**options, text="工作区已归档")
    await db.chatworkspace.update(where={"id": wid}, data={"status": "active"})
    await db.conversation.update(where={"id": conv.id}, data={"isDeleted": True})
    with pytest.raises(persist.ExecutionScopeExpired):
        await persist.save_user_transcript(**options, text="已撤销")
    restored = await db.conversation.update(
        where={"id": conv.id}, data={"isDeleted": False}
    )
    with pytest.raises(persist.ExecutionScopeExpired):
        await persist.save_assistant_transcript(
            **options, text="迟到回复", user_message_id=user, interrupted=False
        )
    fresh = await persist.save_user_transcript(
        **(options | {"conversation_generation": restored.executionGeneration}),
        text="新通话",
    )
    assert fresh
    assert (
        await db.message.count(
            where={"conversationId": conv.id, "hiddenFromTimeline": True}
        )
        == 3
    )


async def test_production_never_falls_back_to_unbound_writes(monkeypatch):
    monkeypatch.setattr(
        persist, "settings", SimpleNamespace(is_production=lambda: True)
    )
    monkeypatch.setattr(persist, "db", SimpleNamespace())
    with pytest.raises(persist.ExecutionScopeExpired):
        await persist.save_user_transcript(
            conversation_id="legacy",
            workspace_id=None,
            user_id="u",
            model="m",
            text="拒绝",
        )


async def test_transcript_lock_contention_fails_closed_and_releases_writer(
    origins, monkeypatch
):
    from prisma.errors import RawQueryError

    db, uid, wid, _, msg, *_ = origins
    monkeypatch.setattr(persist, "db", db)
    monkeypatch.setattr(persist, "_mark_present", AsyncMock())
    conv = await db.conversation.find_unique(where={"id": msg.conversationId})
    options = {
        "user_id": uid,
        "workspace_id": wid,
        "conversation_id": conv.id,
        "agent_id": conv.agentId,
        "conversation_generation": conv.executionGeneration,
        "model": "synthetic",
    }
    async with db.tx() as held:
        await held.query_raw(
            "SELECT id FROM conversations WHERE id=$1 FOR UPDATE", conv.id
        )
        with pytest.raises((RawQueryError, TimeoutError)):
            await persist.save_user_transcript(**options, text="不能绕过当前归属锁")
    assert not await db.message.count(
        where={"conversationId": conv.id, "hiddenFromTimeline": True}
    )
    assert await persist.save_user_transcript(**options, text="解除冲突后的新发言")
    assert (
        await db.message.count(
            where={"conversationId": conv.id, "hiddenFromTimeline": True}
        )
        == 1
    )
