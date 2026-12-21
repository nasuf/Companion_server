"""Cross-channel assertions on actual messages and model inputs, using synthetic conversations."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from app.api.realtime import voice
from app.services.chat import context_policy, graph_phases, orchestrator, prompt_builder
from app.services.chat.dialogue_context import render_dialogue
from app.services.chat.live_dialogue import (
    LiveDialogue,
    clip_dialogue,
    current_evidence,
    current_memories,
    revision,
)
from app.services.realtime_voice import (
    context,
    dialogue_sync,
    instructions,
    lock,
    persist,
)
from app.services.realtime_voice.call_stats import CallStats
from app.services.realtime_voice.dialogue_sync import DialogueSync, spoken_row
from app.services.time_domain import topic_store
from prisma import Json
from tests import test_memory_processing_diagnostics, test_service_health_postgres
from tests.test_realtime_voice_memory import (
    _bridge,
    _memory,
    _notes,
    _reply_done,
    _user_says,
)

redis = test_memory_processing_diagnostics.redis
world = test_service_health_postgres.world


def test_latest_claim_is_bounded_and_does_not_erase_history():
    state = LiveDialogue()
    assert not state.observe("assistant", "改到西门")
    assert not state.observe("user", "如果排练改到西门可以吗？")
    assert not state.observe("user", "改成")
    assert state.observe("user", "排练改到周六下午两点在东门见")
    assert state.blocks("上次排练在北门")
    assert not state.blocks("上次看病约好周一去南门")
    assert not state.blocks("周五我喜欢跑步")
    assert not state.blocks("排练定在周六下午两点东门见")
    assert state.observe("user", "排练改到周日下午三点南门")
    assert state.blocks("排练是周六两点东门")
    assert not state.blocks("排练在周日南门")
    assert len(state.changes) == 1
    assert not state.observe("user", "你还记得以前排练在北门吗？")
    assert not state.blocks("上次排练在北门")
    state.observe("user", "那我们今天几点碰头？")
    assert state.blocks("上次排练在北门")
    assert state.observe("user", "我不是在杭州，是在苏州")
    assert state.blocks("用户目前在杭州")
    assert not state.blocks("我喜欢吃甜的")
    assert state.observe("user", "以后叫我阿南")
    assert state.blocks("喜欢别人叫我小北")
    assert not state.blocks("用户昵称叫我阿南")
    assert clip_dialogue("完整", 3) == "完整"
    assert clip_dialogue("地址很重要", 2) == "重要"
    assert clip_dialogue("地址很重要", 0) == ""


def test_latest_evidence_keeps_other_facts_and_explicit_as_of():
    now = datetime.now(UTC)
    rows = [
        {"role": "user", "content": "改到南门", "createdAt": now - timedelta(hours=4)},
        {"role": "user", "content": "改到西门", "metadata": {"human_takeover": True}},
        {
            "role": "user",
            "content": "改到周日下午三点东门",
            "metadata": {"channel": "realtime_voice"},
        },
    ]
    facts = current_evidence(rows)
    assert len(facts.changes) == 1 and facts.changes[0].channel == "realtime_voice"
    stale = NS(text="周六下午两点南门见")
    keep = {"content": "我喜欢橘猫"}
    assert current_memories(facts, [stale, keep]) == [keep]
    assert current_memories(current_evidence(rows, historical=True), [stale]) == [stale]
    assert current_memories(facts, None) is None
    assert not current_evidence(rows[:2]).changes


async def test_correction_evicts_previous_slot_and_blocks_fresh_retrieval_until_history_requested():
    old = _memory("old", "周五下午三点在南门见")
    cat = _memory("pet", "我家猫叫泡芙")
    b, upstream, _ = _bridge(AsyncMock(return_value=[old, cat]))
    for text, allow in [
        ("还记得之前约在什么地点吗？", True),
        ("改成周六下午两点在东门见", False),
        ("那我们需要带什么？", False),
        ("之前约的是哪一天？", True),
        ("现在几点集合？", False),
    ]:
        upstream.clear()
        await _user_says(b, text)
        assert ("南门" in str(_notes(upstream))) == allow
        if "需要带" in text:
            assert "泡芙" in str(_notes(upstream))
        await _reply_done(b, "好的")
    assert b.stats._snapshot()["corrections"] == 1
    assert b.stats._snapshot()["stale_suppressed"] >= 2
    await b.aclose()


def test_long_speech_correction_and_main_token_pressure():
    past = [
        {
            "role": "user",
            "content": "周五" + "其他细节" * 300,
            "metadata": {"channel": "realtime_voice"},
        },
        {
            "role": "user",
            "content": "改成周日东门。",
            "metadata": {"channel": "realtime_voice"},
        },
    ]
    assert "改成周日东门" in render_dialogue(past).text
    assert "改成周日东门" in render_dialogue(past, max_chars=65).text
    assert "【通话】" in str(prompt_builder.build_chat_messages("sys", past))
    rows = [past[-1], {"role": "assistant", "content": "好"}]
    for i in range(9):
        rows.extend(
            [
                {"role": "user", "content": "接着说一下细节" * 12},
                {"role": "assistant", "content": "好" * 130},
            ]
        )
    rows.append({"role": "user", "content": "那在哪儿？"})
    tier = render_dialogue(rows[:-1], purpose="tier")
    assert "周日东门" in tier.text and len(tier.text) <= context_policy.current().max_chars
    main = prompt_builder.build_chat_messages("system", rows, token_budget=490)
    assert "周日东门" in str(main) and main[-1]["content"] == "那在哪儿？"
    assert "周日东门" not in str(prompt_builder.build_chat_messages("system", rows, token_budget=12))
    assert "周日东门" not in render_dialogue(rows, purpose="tier", max_chars=7).text
    assert revision("这次决定改到东门") is not None


async def test_call_seed_expands_window_keeps_recent_edits_and_dates_old_single_user_row(
    monkeypatch,
):
    now = datetime.now(UTC)
    recent = [
        {
            "id": "u",
            "role": "user",
            "content": "改到周六东门",
            "createdAt": now,
            "channel": "realtime_voice",
        }
    ]
    recent.extend(
        {
            "id": str(n),
            "role": ("assistant" if n % 2 == 0 else "user"),
            "content": f"继续讨论这第{n}件事情",
            "createdAt": now,
        }
        for n in range(24)
    )

    async def gather(**_):
        return (
            [("生活", "上次约好周五在南门见")],
            [],
            recent,
            instructions.DynamicContext(),
            [],
        )

    monkeypatch.setattr(context, "_gather_all", gather)

    async def load():
        sync = DialogueSync("c", "u", "a", "w")
        _, prompt, hist, _ = await context.load_call_context(
            agent=NS(name="阿舟", gender="female"),
            user_id="u",
            workspace_id="w",
            conversation_id="c",
            sync=sync,
        )
        return sync, prompt, hist

    sync, prompt, hist = await load()
    assert len(hist) == 17 and sync.channels[0] == "realtime_voice" and "周六东门" in hist[0]["text"]
    assert "南门" not in prompt
    recent[:] = [
        {
            "id": "one",
            "role": "user",
            "content": "明天下午三点要去东门。",
            "createdAt": now - timedelta(hours=3, seconds=2),
        }
    ]
    sync, prompt, hist = await load()
    assert hist[0]["role"] == "system" and "东门" not in hist[0]["text"] + prompt
    assert "历史发言" in hist[1]["text"] and "东门" in hist[1]["text"]
    assert hist[1]["role"] == "user" and sync.channels == ["text"]
    recent[0]["content"] = "嗯"
    assert len((await load())[2]) == 1


async def test_cross_worker_drain_has_a_deadline_and_does_not_release_another_call(redis, monkeypatch):
    monkeypatch.setattr(lock, "get_redis", AsyncMock(return_value=redis))
    c = "handoff-fixture"
    assert await lock.wait_for_transcripts(c) == "idle"
    token = await lock.acquire_call(c)
    assert await lock.wait_for_transcripts(c) == "active"
    async with lock.draining(c, token):
        reader = asyncio.create_task(lock.wait_for_transcripts(c))
        await asyncio.sleep(0.05)
        assert not reader.done()
    assert await reader == "drained"
    async with lock.draining(c, "wrong"):
        assert await lock.wait_for_transcripts(c) == "active"
    await lock.release_call(c, token)
    monkeypatch.setattr(lock, "get_redis", AsyncMock(side_effect=ConnectionError()))
    async with lock.draining(c, token):
        assert await lock.wait_for_transcripts(c) == "unavailable"
    monkeypatch.setattr(lock, "get_redis", AsyncMock(side_effect=TimeoutError()))
    assert await lock.wait_for_transcripts(c) == "timeout"


@pytest.mark.parametrize("platform", ["windows", "macos"])
def test_only_verified_desktop_tickets_can_claim_desktop_platform(platform):
    query = NS(query_params={"platform": platform})
    assert voice._client_platform(query, desktop=True) == platform
    assert voice._client_platform(query) == "unknown"


def test_live_source_redaction_and_role_boundaries():
    for meta in (
        {"component_card": 1},
        {"memory_confirmation": 1},
        {"human_takeover": 1},
        {"channel": "realtime_voice", "interrupted": True},
    ):
        assert not spoken_row({"role": "assistant", "content": "private", "metadata": meta})
    assert not spoken_row({"role": "tool", "content": "private"})
    assert not spoken_row({"role": "user", "content": "private", "hiddenFromTimeline": True})
    assert not spoken_row({"role": "user", "content": ""})
    assert (
        spoken_row(
            {
                "role": "user",
                "content": "",
                "metadata": {"attachments": [1, {"kind": "audio", "transcription_text": "晚安"}]},
            }
        )["content"]
        == "晚安"
    )


async def test_chat_changes_and_redial_real_pg(world, monkeypatch):
    database, conv, workspace, uid, other = world
    for module in [dialogue_sync, persist, context, orchestrator]:
        monkeypatch.setattr(module, "db", database)
    monkeypatch.setattr(persist, "_mark_present", AsyncMock())
    monkeypatch.setattr(context, "load_core_memory_strings", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        context,
        "load_dynamic_context",
        AsyncMock(return_value=instructions.DynamicContext()),
    )
    monkeypatch.setattr(context, "_activity_history", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        topic_store,
        "record_turn_preferences",
        AsyncMock(return_value={"status": "not_requested"}),
    )
    row = await database.conversation.find_unique(where={"id": conv}, include={"agent": True})
    opts = {"user_id": uid, "conversation_id": conv, "workspace_id": workspace}

    async def insert(role, content, **meta):
        return await database.message.create(
            data={"conversationId": conv, "role": role, "content": content, "metadata": Json(meta)}
        )

    await insert("user", "周六下午两点南门碰头。")
    await insert("assistant", "那我给你带把伞。")
    change = DialogueSync(conv, uid, row.agentId, workspace, generation=row.executionGeneration)
    _, base, history, _ = await context.load_call_context(agent=row.agent, sync=change, **opts)
    assert change.channels == ["text", "text"] and "南门" in history[0]["text"]
    events = []

    async def upstream(e):
        events.append(e)

    line = voice._bridge(
        sock=NS(send_event=upstream),
        websocket=NS(send_json=AsyncMock()),
        model="fixture",
        sync=change,
        instructions=base,
        **opts,
    )
    line._retrieve_memories = AsyncMock(return_value=[])
    await insert(
        "user",
        "图片在这里",
        attachments=[{"kind": "image", "vision_summary": "蓝色的伞", "url": "secret1"}],
    )
    await insert(
        "user",
        "",
        attachments=[{"kind": "audio", "transcription_text": "红色的包", "url": "secret2"}],
    )
    await insert("user", "看公告", link_card={"title": "排练日程", "url": "secret3"})
    await insert("assistant", "我看到啦")
    await insert("user", "不发给模型", memory_confirmation=True)
    for scope in [
        (conv, other, row.agentId, workspace),
        (conv, uid, "wrong", workspace),
        (conv, uid, row.agentId, None),
    ]:
        isolated = DialogueSync(*scope)
        assert not await isolated.poll(line.stats)
    await line.sync_dialogue()
    assert not line.stats._snapshot()["sync_failed"]
    assert len(events) == 4 and all(event["type"] == "conversation.item.create" for event in events)
    assert all(value in str(events) for value in ["蓝色的伞", "红色的包", "排练日程", "我看到啦"])
    assert all(value not in str(events) for value in ["南门", "secret", "不发给模型"])
    assert line.stats._snapshot()["sync_media"] == 3 and line.stats._snapshot()["sync_text"] == 1
    assert line.stats._snapshot()["sync_skipped"] == 1
    change.last_poll = 0
    await line.sync_dialogue()
    assert len(events) == 4
    await _user_says(line, "改到周日下午三点，在东门见。")
    await _reply_done(line, "好，东门见，我带蓝伞。")
    change.last_poll = 0
    await line.sync_dialogue()
    assert line.stats._snapshot()["sync_text"] == 1
    await line.aclose()
    current = await insert("user", "那到底几点在哪见，你带什么？")
    ctx = NS(
        services=orchestrator,
        user_id=uid,
        conversation_id=conv,
        user_message=current.content,
        user_message_id=current.id,
        reply_context={},
        response_diagnostics={},
        sub_intent_mode=True,
        completed=lambda x: x,
        needs_web_search=False,
    )
    [x async for x in graph_phases.load_turn(ctx)]
    tier = render_dialogue(ctx.messages_dicts, exclude_ids={current.id}, purpose="tier")
    main = graph_phases._finish_main_messages(ctx, orchestrator, "stable", ctx.messages_dicts)
    assert ctx.response_diagnostics["channel_handoff"]["history_voice_rows"] == 2
    for result in (tier.text, str(main)):
        assert all(item in result for item in ["周日下午三点", "蓝伞", "【通话】"])
    assert "周日下午三点" in str((await context.load_call_context(agent=row.agent, **opts))[2])
    assert len([m for m in ctx.recent_messages if m.hiddenFromTimeline]) == 2


async def test_chat_during_response_is_passive_and_errors_do_not_poison_cursor(
    monkeypatch,
):
    sync = DialogueSync("c", "u", "a", "w")
    db = NS(
        query_raw=AsyncMock(
            side_effect=[
                TimeoutError(),
                [
                    {
                        "id": "1",
                        "role": "user",
                        "content": "改到东门",
                        "metadata": {},
                        "createdAt": datetime.now(UTC),
                    }
                ],
            ]
        )
    )
    monkeypatch.setattr(dialogue_sync, "db", db)
    send = AsyncMock(side_effect=[RuntimeError("closed"), None])
    b = voice._bridge(
        sock=NS(send_event=send),
        websocket=NS(send_json=AsyncMock()),
        conversation_id="c",
        user_id="u",
        workspace_id="w",
        model="fixture",
        sync=sync,
    )
    await b.sync_dialogue()
    assert b.stats._snapshot()["sync_failed"] == 1 and not sync.seen
    b._responding = True
    await b.sync_dialogue()
    assert not sync.seen
    send.assert_not_awaited()
    b._responding = False
    with pytest.raises(RuntimeError):
        await b.sync_dialogue()
    assert not sync.seen and b.stats._snapshot()["sync_failed"] == 2
    sync.last_poll = 0
    db.query_raw.side_effect = None
    db.query_raw.return_value = [
        {"id": "1", "role": "user", "content": "改到东门", "metadata": {}, "createdAt": datetime.now(UTC)}
    ]
    await b.sync_dialogue()
    assert list(sync.seen) == ["1"] and send.await_count == 2
    assert b.stats._snapshot()["sync_text"] == 1
    await b.aclose()


async def test_late_transcript_keeps_speech_order_across_hangup(world, monkeypatch):
    db, c, w, u, _ = world
    monkeypatch.setattr(persist, "db", db)
    monkeypatch.setattr(persist, "_mark_present", AsyncMock())
    room = await db.conversation.find_unique(where={"id": c})
    sync = DialogueSync(c, u, room.agentId, w, generation=room.executionGeneration)
    b = voice._bridge(
        sock=NS(send_event=AsyncMock()),
        websocket=NS(send_json=AsyncMock()),
        model="test",
        conversation_id=c,
        user_id=u,
        workspace_id=w,
        sync=sync,
    )
    for item in ("first", "final"):
        for kind in ("speech_started", "speech_stopped"):
            await b.feed_provider_event({"type": "input_audio_buffer." + kind, "item_id": item})
    await b.feed_provider_event(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "final",
            "transcript": "改到周日东门。",
        }
    )
    await asyncio.sleep(0.015)
    await db.message.create(data={"conversationId": c, "role": "user", "content": "在哪？"})
    await b.aclose()
    rows = await db.message.find_many(where={"conversationId": c}, order={"createdAt": "asc"})
    assert [m.content for m in rows] == ["改到周日东门。", "在哪？"]
    assert rows[0].hiddenFromTimeline and not rows[1].hiddenFromTimeline


def test_scope_negation_and_cancellation_are_not_name_or_date_collisions():
    focus = LiveDialogue()
    assert focus.observe("user", "以后叫我小林")
    assert not focus.blocks("我家猫的名字叫小咪")
    assert focus.observe("user", "改到周日下午三点东门")
    assert not focus.blocks("用户周六下午两点去复诊")
    assert focus.observe("user", "现在不喜欢喝咖啡了")
    assert focus.blocks("用户喜欢喝咖啡")
    assert not focus.blocks("用户不喜欢喝咖啡了")
    assert focus.observe("user", "周五的聚会取消了")
    assert focus.blocks("周五的聚会在南门举行")
    assert not focus.blocks("周六的聚会在东门举行")
    assert not focus.blocks("周五的聚会取消了")


async def test_cross_device_revision_order_and_media_cannot_replace_owner_facts(monkeypatch):
    src = {
        "id": "prior",
        "role": "user",
        "content": "排练改到周六南门见",
        "metadata": {},
        "createdAt": datetime.now(UTC) - timedelta(seconds=1),
    }
    sync = DialogueSync("c", "u", "a", "w")
    monkeypatch.setattr(dialogue_sync, "db", NS(query_raw=AsyncMock(return_value=[src])))
    b, p, _ = _bridge(AsyncMock(return_value=[]))
    b._sync = sync
    await _user_says(b, "排练改到周日东门见")
    assert b._focus.blocks("排练约在周六南门")
    assert not b._focus.blocks("排练约在周日东门")
    assert "先前聊天消息" in str(p)
    await b.aclose()
    foreign = spoken_row(
        dict(src, content="看一下新闻", metadata={"link_card": {"title": "排练改到周六南门见"}})
    )
    assert "南门" in foreign["content"] and not LiveDialogue.from_rows([foreign]).changes


async def test_chat_correction_arriving_during_memory_tool_suppresses_old_output(monkeypatch):
    src = {
        "id": "next",
        "role": "user",
        "content": "排练改到周日东门",
        "metadata": {},
        "createdAt": datetime.now(UTC),
    }
    sync = DialogueSync("c", "u", "a", "w")
    monkeypatch.setattr(dialogue_sync, "db", NS(query_raw=AsyncMock(return_value=[src])))
    b, p, _ = _bridge(AsyncMock(return_value=[_memory("old", "排练定在周六南门")]))
    b._sync = sync
    b._tool_running = True
    await b._run_tools(
        [{"name": "recall_memory", "arguments": '{"query":"排练"}', "call_id": "request"}], b._turn, "turn"
    )
    assert "南门" not in str(p) and "周日东门" in str(p)
    assert p[0]["item"]["type"] == "function_call_output"
    assert p[-1]["type"] == "response.create"
    await b.aclose()


def test_text_continuation_after_gap_retains_only_a_dated_user_reference():
    now = datetime.now(UTC)
    past = now - timedelta(hours=4)
    messages = [
        {"role": "user", "content": "周日下午三点东门", "createdAt": past},
        {"role": "assistant", "content": "不要重复本句", "createdAt": past},
        {"role": "user", "content": "今天是什么天气？", "createdAt": now},
    ]

    def run():
        return prompt_builder.build_chat_messages("sys", messages, drop_older_than_seconds=10800)

    assert "东门" not in str(run())
    messages[-1]["content"] = "电话里约在哪里来着？"
    result = run()
    assert "不要重复本句" not in str(result)
    assert (
        result[1]["role"] == "user" and "历史发言" in result[1]["content"] and "东门" in result[1]["content"]
    )
    messages[0]["metadata"] = {"human_takeover": True}
    assert "东门" not in str(run())
    messages[0]["metadata"] = {}
    messages[0]["createdAt"] = now - timedelta(days=3)
    assert "东门" not in str(run())


async def test_recheck_role_and_generation_during_poll(world, monkeypatch):
    db, c, w, u, _ = world
    monkeypatch.setattr(dialogue_sync, "db", db)
    room = await db.conversation.find_unique(where={"id": c})
    sync = DialogueSync(c, u, room.agentId, w, generation=room.executionGeneration)
    stats = CallStats()
    await db.message.create(data={"conversationId": c, "role": "user", "content": "仅原会话可见"})
    assert len(await sync.poll(stats)) == 1
    await db.conversation.update(where={"id": c}, data={"isDeleted": True})
    await db.conversation.update(where={"id": c}, data={"isDeleted": False})
    assert await sync.poll(stats, force=True) == []
    assert not stats._snapshot()


async def test_sync_page_uses_tie_breaker_and_never_replays_rows(world, monkeypatch):
    db, c, w, u, _ = world
    monkeypatch.setattr(dialogue_sync, "db", db)
    room = await db.conversation.find_unique(where={"id": c})
    sync = DialogueSync(c, u, room.agentId, w, generation=room.executionGeneration)
    at = datetime.now(UTC)
    await db.message.create_many(
        data=[
            {"conversationId": c, "role": "user", "content": "同一毫秒" + str(i), "createdAt": at}
            for i in range(27)
        ]
    )
    sent = AsyncMock()
    b = voice._bridge(
        sock=NS(send_event=sent),
        websocket=NS(send_json=AsyncMock()),
        model="test",
        conversation_id=c,
        user_id=u,
        workspace_id=w,
        sync=sync,
    )
    for count in [24, 27, 27]:
        await b.sync_dialogue(force=True)
        assert sent.await_count == count
    await b.aclose()
