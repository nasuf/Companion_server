"""The phone call, text conversation and memory receipts belong to one dialogue."""
import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.realtime_voice import context, instructions, persist
from app.services.speech_output import style


@pytest.mark.parametrize("last_role", ["user", "assistant"])
async def test_active_handoff_preserves_corrections_and_skips_the_old_recap(monkeypatch, last_role):
    now = datetime.now(UTC)
    rows = [
        {"role": "user", "content": "之前无关的事", "createdAt": now - timedelta(days=1)},
        {"role": "user", "content": "排练约在南门。" + "前情很长。" * 100, "createdAt": now},
        {"role": "user", "content": "改了，周日下午两点东门。", "createdAt": now},
    ]
    if last_role == "assistant":
        rows.append({"role": last_role, "content": "那我带伞吗？", "createdAt": now})
    gather = AsyncMock(return_value=([], [], rows, instructions.DynamicContext(), []))
    monkeypatch.setattr(context, "_gather_all", gather)
    monkeypatch.setattr(context, "_earlier_recap", AsyncMock())
    _, prompt, history, cue = await context.load_call_context(
        agent=SimpleNamespace(name="小安", gender="female"), user_id="u", workspace_id="w",
        conversation_id="c",
    )
    context._earlier_recap.assert_not_awaited()
    assert history[0]["role"] == "user" and len(history[0]["text"]) <= 300
    assert history[0]["text"].startswith("排练") and history[0]["text"].endswith("两点东门。")
    assert "东门" not in cue + prompt and "无关" not in str(history)
    assert ("上条是你说的" if last_role == "assistant" else "上条是对方说的") in cue
    assert len(prompt) <= instructions.INSTRUCTION_BUDGET


async def test_records_only_what_belongs_in_spoken_history(monkeypatch):
    def row(i, role, content, **metadata):
        return SimpleNamespace(id=str(i), role=role, content=content,
                               metadata=metadata, createdAt=datetime.now(UTC))

    rows = [
        row(1, "user", "看这个", attachments=[{"kind": "image", "vision_summary": "一把蓝伞"}]),
        row(2, "assistant", "没说完的尾句", interrupted=True, channel="realtime_voice"),
        row(3, "assistant", "代聊", human_takeover=True),
        row(4, "user", "", attachments=[{"kind": "audio", "transcription_text": "周日东门"}]),
        row(5, "user", "你觉得呢", link_card={"title": "排练公告", "source_url": "private-url"}),
        row(6, "assistant", "通知", offering_received=True),
    ]
    db = SimpleNamespace(message=SimpleNamespace(find_many=AsyncMock(return_value=rows[::-1])))
    monkeypatch.setattr(context, "db", db)
    history = await context._recent_messages("c")
    assert [m["id"] for m in history] == ["1", "4", "5"]
    assert "蓝伞" in history[0]["content"] and "东门" in history[1]["content"]
    assert "排练公告" in history[2]["content"] and "private-url" not in str(history)
    assert db.message.find_many.await_args.kwargs["where"] == {"conversationId": "c"}


def _buffer():
    return persist.CallMemoryBuffer(user_id="u", workspace_id="w", conversation_id="c", agent_id="a")


async def test_history_read_error_is_not_a_first_call(monkeypatch):
    from app.services.realtime_voice.provider import RealtimeSetupError

    monkeypatch.setattr(context, "load_core_memory_strings", AsyncMock(return_value=[]))
    monkeypatch.setattr(context, "load_dynamic_context", AsyncMock(return_value=instructions.DynamicContext()))
    monkeypatch.setattr(context, "_activity_history", AsyncMock(return_value=[]))
    monkeypatch.setattr(context, "_recent_messages", AsyncMock(side_effect=RuntimeError("unavailable")))
    with pytest.raises(RealtimeSetupError, match="history unavailable"):
        await context.load_call_context(
            agent=SimpleNamespace(id="a"), user_id="u", workspace_id="w", conversation_id="c",
        )


async def test_playback_never_waits_for_storage_and_hangup_drains_tail(monkeypatch):
    gate = asyncio.Event()
    seen = []

    async def extract(**kw):
        seen.append(kw["message_ids"])
        await gate.wait()
        return True

    monkeypatch.setattr(persist, "_run_extraction", extract)
    buf = _buffer()
    for i in range(3):
        buf.record(f"u{i}", user=True)
        buf.record(f"a{i}", user=False)
    await asyncio.sleep(0)
    assert seen == [["u0", "a0", "u1", "a1", "u2", "a2"]]
    buf.record("last", user=True)
    buf.finish()
    buf.finish()
    assert len(seen) == 1
    gate.set()
    await buf._worker
    assert seen[1:] == [["last"]] and buf._timer is None


async def test_sparse_call_and_failed_checkpoint_have_bounded_flush(monkeypatch):
    monkeypatch.setattr(persist, "_CHECKPOINT_DELAY_S", 0.001)
    extract = AsyncMock(side_effect=[False, True])
    monkeypatch.setattr(persist, "_run_extraction", extract)
    buf = _buffer()
    buf.record("first", user=True)
    await asyncio.sleep(0.02)
    assert extract.await_count == 1
    buf.record("last", user=True)
    buf.finish()
    await buf._worker
    assert [c.kwargs["message_ids"] for c in extract.await_args_list] == [["first"], ["first", "last"]]


async def test_no_pending_work_for_empty_or_interrupted_reply(monkeypatch):
    database = SimpleNamespace(message=SimpleNamespace(create=AsyncMock()))
    monkeypatch.setattr(persist, "db", database)
    assert await persist.save_assistant_transcript(
        conversation_id="c", user_id="u", workspace_id="w", model="m", text="听不到的结尾",
        user_message_id="user", interrupted=True,
    ) is None
    database.message.create.assert_not_awaited()
    buf = _buffer()
    buf.record(None, user=False)
    buf.finish()
    assert buf._worker is None


def test_call_expression_never_inherits_a_read_aloud_task():
    opts = dict(instruction=None, rate=0.9, enabled=True, scale=1.0)
    hint = style.build_call_delivery_hint(**opts)
    assert "自然连读" in hint and "保持原文" not in hint and "语速稍慢" in hint
    assert "别带哭腔" in hint
    for override in (dict(enabled=False), dict(scale=0), dict(scale=float("nan"))):
        assert "情绪平稳" in style.build_call_delivery_hint(**{**opts, **override})
    assert "鲜明" in style.build_call_delivery_hint(**{**opts, "scale": 1.8})
    assert "只流露一点" in style.build_call_delivery_hint(**{**opts, "scale": 0.3})
    assert style.instruction_billable_characters("𠀀") == 2


@pytest.mark.parametrize("started_audio", [False, True])
async def test_acknowledgement_without_audio_progress_ends_stalled_call(monkeypatch, started_audio):
    from app.api.realtime import voice as endpoint
    from app.services.realtime_voice import bridge as bridge_module
    from tests.test_realtime_voice_continuity import _audio, _call

    monkeypatch.setattr(bridge_module, "_REPLY_START_TIMEOUT_S", 0.005)
    monkeypatch.setattr(bridge_module, "_AUDIO_STALL_S", 0.025)
    bridge, _, _ = _call()
    await bridge.feed_client_text('{"type":"greet"}')
    await bridge.feed_provider_event({"type": "response.created", "response": {"id": "r1"}})
    if started_audio:
        await _audio(bridge, b"\x00\x01" * 480)
    async def receive():
        await asyncio.Event().wait()

    async def sock():
        await asyncio.Event().wait()
        yield {}

    websocket = SimpleNamespace(receive=receive, send_json=AsyncMock())
    await asyncio.wait_for(endpoint._run_pumps(
        websocket=websocket, sock=sock(), bridge=bridge, conversation_id="c", token="t",
    ), 1)
    assert websocket.send_json.await_args.args[0]["code"] == "voice_stream_stalled"
    assert not bridge.message_ids
    await bridge.aclose()
