"""Cross-channel handoff at a real pump boundary, without a device or model."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest
from starlette.websockets import WebSocketDisconnect

from app.api.realtime import voice
from app.services.realtime_voice import bridge as module
from tests.test_realtime_voice_continuity import _audio, _call
from tests.test_realtime_voice_memory import _reply_done


def final(item, text):
    return {"type": "conversation.item.input_audio_transcription.completed",
            "item_id": item, "transcript": text}


async def speech(b, item, live=""):
    await b.feed_provider_event({"type": "input_audio_buffer.speech_started", "item_id": item})
    if live:
        await b.feed_provider_event({"type": "conversation.item.input_audio_transcription.delta",
                                     "item_id": item, "text": live})
    await b.feed_provider_event({"type": "input_audio_buffer.speech_stopped", "item_id": item})


async def pumps(b, on_disconnect, stream):
    await asyncio.wait_for(voice._run_pumps(
        websocket=SimpleNamespace(receive=on_disconnect, send_json=AsyncMock()),
        sock=stream(), bridge=b, conversation_id="synthetic", token="lease",
    ), timeout=2)


@pytest.fixture
def marker(monkeypatch):
    events = []

    @asynccontextmanager
    async def draining(room, token):
        assert (room, token) == ("synthetic", "lease")
        events.append("open")
        try:
            yield
        finally:
            events.append("close")

    monkeypatch.setattr(voice, "draining", draining)
    return events


async def test_confirmed_database_write_survives_client_disconnect_once(marker):
    b, upstream, client = _call()
    started = asyncio.Event()

    async def insert(text):
        started.set()
        await asyncio.sleep(.02)
        marker.append(text)
        return "user-id"

    async def provider():
        yield final("a", "改成周日东门")
        await asyncio.Future()

    async def disconnect():
        await started.wait()
        return {"type": "websocket.disconnect"}

    b._save_user_line = AsyncMock(side_effect=insert)
    await pumps(b, disconnect, provider)
    await b.aclose()
    assert marker == ["open", "改成周日东门", "close"]
    assert b.message_ids == ["user-id"]
    assert [p["text"] for p in b.transcript_pairs] == ["改成周日东门"]
    assert not upstream and not client
    counts = b.stats_summary["continuity"]
    assert counts["final_received"] == counts["final_saved"] == counts["final_drained"] == 1
    assert not counts["final_failed"]


async def test_partial_missing_final_does_not_block_later_confirmed_corrections():
    b, upstream, _ = _call()
    await speech(b, "first", "不确定的草稿")
    await speech(b, "second")
    await speech(b, "third")
    await b.feed_provider_event(final("third", "带蓝伞"))
    await b.feed_provider_event(final("second", "改到周日东门"))
    await b.feed_provider_event(final("third", "重复终稿"))
    assert not b.message_ids
    await asyncio.gather(b.aclose(), b.aclose())
    assert b._save_user_line.await_args_list == [call("改到周日东门"), call("带蓝伞")]
    assert not upstream
    assert b.stats_summary["continuity"]["final_drained"] == 2


@pytest.mark.parametrize("known", [True, False])
async def test_final_waiting_behind_a_busy_lock_at_hangup(known):
    b, *_ = _call()
    if known:
        await speech(b, "u")
    async with b._lock:
        tasks = [asyncio.create_task(b.feed_provider_event(final("u", "周六见"))) for _ in range(2)]
        await asyncio.sleep(0)
        b.begin_close()
    await asyncio.gather(*tasks)
    await b.aclose()
    b._save_user_line.assert_awaited_once_with("周六见")
    assert not b._waiting_finals
    await b.feed_provider_event(final("after", "断线之后"))
    assert b.message_ids == ["user-id"]


@pytest.mark.parametrize("complete", [True, False])
async def test_disconnect_grace_only_accepts_existing_confirmed_asr(complete, marker):
    b, upstream, client = _call()
    ready = asyncio.Event()
    closed = asyncio.Event()

    async def provider():
        yield {"type": "input_audio_buffer.speech_started", "item_id": "u"}
        yield {"type": "conversation.item.input_audio_transcription.delta", "item_id": "u", "text": "草稿"}
        yield {"type": "input_audio_buffer.speech_stopped", "item_id": "u"}
        ready.set()
        await closed.wait()
        yield final("other", "挂断后新片段")
        yield {"type": "response.created"}
        if complete:
            yield final("u", "周六在东门见")
        else:
            yield {"type": "conversation.item.input_audio_transcription.failed", "item_id": "u"}
        pytest.fail("All outstanding segments have ended; do not wait for more events")

    async def disconnect():
        await ready.wait()
        closed.set()
        raise WebSocketDisconnect()

    await pumps(b, disconnect, provider)
    assert b._save_user_line.await_args_list == ([call("周六在东门见")] if complete else [])
    assert marker == ["open", "close"]
    assert [p["type"] for p in client] == ["speech.started", "speech.stopped"]
    assert not upstream and not b._responding


async def test_grace_is_bounded_and_does_not_extend_playback(monkeypatch, marker):
    b, *_ = _call()
    await _audio(b, b"\x01\x01"*400)
    await _reply_done(b, "没有播完", simulate_playback=False)
    await speech(b, "pending")
    b._pending_playback[0] = module._PendingPlayback("没有播完", None, (), module.time.monotonic()+.025, False)
    monkeypatch.setattr(voice, "_FINAL_ASR_WAIT_S", .09)
    signal = asyncio.Event()

    async def provider():
        signal.set()
        await asyncio.sleep(.06)
        yield final("pending", "嗯")
        await asyncio.Future()

    async def disconnect():
        await signal.wait()
        return {"type": "websocket.disconnect"}

    await pumps(b, disconnect, provider)
    assert marker == ["open", "close"]
    assert not b.message_ids
    b._save_assistant_line.assert_not_awaited()


async def test_storage_timeout_cancels_one_write_and_accounts_for_the_rest(monkeypatch):
    monkeypatch.setattr(module, "_DRAIN_TIMEOUT_S", .04)
    b, *_ = _call()
    cancelled = asyncio.Event()

    async def blocked(_):
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    b._save_user_line = AsyncMock(side_effect=blocked)
    await speech(b, "missing")
    for item in ("a", "b"):
        await b.feed_provider_event(final(item, item))
    await asyncio.wait_for(b.aclose(), timeout=.5)
    await b.aclose()
    counts = b.stats_summary["continuity"]
    assert cancelled.is_set() and b._writer.done()
    assert counts["drain_timeout"] == 1
    assert counts["final_received"] == counts["final_failed"] == 2
    assert counts["final_saved"] == 0 and not b.message_ids


async def test_failed_and_empty_writes_leave_no_receipt_and_do_not_retry():
    b, *_ = _call()
    b._save_user_line = AsyncMock(side_effect=[RuntimeError("db unavailable"), None, "ok"])
    b._save_assistant_line = AsyncMock(return_value=None)
    await _reply_done(b, "第一句")
    await speech(b, "missing")
    for key in ("a", "b", "c"):
        await b.feed_provider_event(final(key, key))
    await b.aclose()
    assert b.message_ids == ["ok"]
    counts = b.stats_summary["continuity"]
    assert counts["assistant_failed"] == 1 and counts["assistant_saved"] == 0
    assert counts["final_failed"] == 2 and counts["final_saved"] == 1
    assert b._save_user_line.await_count == 3


async def test_heard_assistant_write_is_drained_before_next_user():
    b, *_ = _call()
    started, resume = asyncio.Event(), asyncio.Event()

    async def insert(*_):
        started.set()
        await resume.wait()
        return "reply"

    b._save_assistant_line = AsyncMock(side_effect=insert)
    task = asyncio.create_task(_reply_done(b, "我会带蓝伞"))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    resume.set()
    await b.aclose()
    assert b.message_ids == ["reply"]
    assert b.stats_summary["continuity"]["assistant_saved"] == 1


@pytest.mark.parametrize("queued", [False, True])
async def test_false_live_barge_is_rechecked_against_interrupted_audio(queued):
    b, upstream, client = _call()
    phrase = "我家里养了一只橘猫"
    await b.feed_provider_event({"type": "response.created", "response": {"id": "r1"}})
    await _audio(b, b"\x01\x01"*24000)
    await b.feed_provider_event({"type": "response.audio_transcript.delta", "response_id": "r1", "delta": phrase})
    if queued:
        await speech(b, "first")
    await speech(b, "second", "我加你养了")
    assert any(e["type"] == "response.cancel" for e in upstream)
    await b.feed_provider_event(final("second", phrase))
    await b.aclose()
    b._save_user_line.assert_not_awaited()
    b._retrieve_memories.assert_not_awaited()
    assert not b.message_ids
    assert b.stats_summary["continuity"]["echo_rejected"] == 1
    assert not any(msg["type"] == "transcript.user" for msg in client)
    assert not any(p["role"] == "user" for p in b.transcript_pairs)


async def test_tail_echo_after_provisional_interruption_and_unannounced_echo():
    b, *_ = _call()
    phrase = "周六上午去城南"
    await _reply_done(b, phrase)
    b._playback_until = module.time.monotonic() - .01
    await b.feed_provider_event(final("tail", phrase))
    await speech(b, "later", "昨天去吃饭")
    await b.feed_provider_event(final("later", phrase))
    await b.aclose()
    b._save_user_line.assert_not_awaited()
    assert b.stats_summary["continuity"]["echo_rejected"] == 2


async def test_genuine_overlap_keeps_the_final_and_drops_queued_assistant():
    b, *_ = _call()
    await _audio(b, b"\x01\x01"*24000)
    await _reply_done(b, "没播完的原约定", simulate_playback=False)
    await speech(b, "missing")
    await speech(b, "later")
    await b.feed_provider_event(final("later", "不，改到周日东门"))
    await b.aclose()
    b._save_assistant_line.assert_not_awaited()
    b._save_user_line.assert_awaited_once_with("不，改到周日东门")


async def test_cancelled_interruption_keeps_accepted_user_and_blocks_assistant_tail():
    b, *_ = _call()
    await _audio(b, b"\x01\x01"*24000)
    await _reply_done(b, "原来的约定", simulate_playback=False)
    await speech(b, "u")
    waiting = asyncio.Event()

    async def stalled(_):
        waiting.set()
        await asyncio.Future()

    b._send_client = stalled
    task = asyncio.create_task(b.feed_provider_event(final("u", "换到北门")))
    await asyncio.wait_for(waiting.wait(), timeout=1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await b.aclose()
    assert b.message_ids == ["user-id"]
    b._save_user_line.assert_awaited_once_with("换到北门")
    b._save_assistant_line.assert_not_awaited()


async def test_heard_response_survives_disconnect_while_removing_provider_notes():
    b, *_ = _call()
    started = asyncio.Event()

    async def pause(_):
        started.set()
        await asyncio.Future()

    b._send_provider = pause
    b._note_id = "note"
    task = asyncio.create_task(_reply_done(b, "周日东门请带伞"))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await b.aclose()
    b._save_assistant_line.assert_awaited_once_with("周日东门请带伞", None, False)


async def test_cancelling_one_close_waiter_does_not_cancel_the_single_drain():
    b, *_ = _call()
    started, finish = asyncio.Event(), asyncio.Event()

    async def save(_):
        started.set()
        await finish.wait()
        return "saved"

    b._save_user_line = AsyncMock(side_effect=save)
    await speech(b, "missing")
    await b.feed_provider_event(final("second", "改到东门"))
    task = asyncio.create_task(b.aclose())
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    finish.set()
    await b.aclose()
    assert b.message_ids == ["saved"]
    assert b._save_user_line.await_count == 1


async def test_close_drops_silent_and_short_echo_but_keeps_tail_answer():
    b, *_ = _call()
    await _audio(b, b"\x01\x01"*24000)
    await _reply_done(b, "周日南门见", simulate_playback=False)
    await speech(b, "u")
    await b.feed_provider_event(final("u", "南门"))
    b._playback_until = module.time.monotonic() - .03
    await speech(b, "v")
    await b.feed_provider_event(final("v", "东门才对"))
    await b.feed_provider_event(final("w", ""))
    await b.aclose()
    b._save_user_line.assert_awaited_once_with("东门才对")
    assert b.stats_summary["continuity"]["echo_rejected"] == 1


@pytest.mark.parametrize(("said", "heard"), [
    ("那我们周五下午三点在南门见", "不对我们周五下午三点在东门见"),
    ("那我们周五下午三点在南门见", "改到周五下午三点在东门见"),
    ("那我们周五下午三点在南门见", "不，我们周六下午三点在南门见"),
    ("那我们周五下午三点在南门见", "那我们周五上午三点在南门见"),
    ("那我们周五下午三点在南门见", "那我们周五下午四点在南门见"),
    ("那我们4月12日下午三点在南门见", "那我们4月13日下午三点在南门见"),
    ("明天早上9点在2号口集合", "明天早上9点在3号口集合"),
    ("那我们周日一起去看展", "那我们周日一起不去看展"),
    ("我其实不喜欢喝咖啡", "我其实喜欢喝咖啡"),
])
@pytest.mark.parametrize("phase", ["live", "tail", "interrupted"])
async def test_one_detail_correction_survives_echo_recheck(said, heard, phase):
    b, upstream, _ = _call()
    if phase == "tail":
        await _reply_done(b, said)
        b._playback_until = module.time.monotonic() - .01
    else:
        await b.feed_provider_event({"type": "response.created", "response": {"id": "r1"}})
        await _audio(b, b"\x01\x01"*24000)
        await b.feed_provider_event({"type": "response.audio_transcript.delta", "response_id": "r1", "delta": said})
    await speech(b, "u", "不对你听错了" if phase == "interrupted" else heard)
    b._save_user_line.assert_not_awaited()
    if phase != "tail":
        assert any(e["type"] == "response.cancel" for e in upstream)
    await b.feed_provider_event(final("u", heard))
    await b.aclose()
    b._save_user_line.assert_awaited_once_with(heard)
    assert b.stats_summary["continuity"]["echo_rejected"] == 0


@pytest.mark.parametrize("heard", [
    "改到周五下午三点在南门见",
    "改到星期五下午3点在南门见",
    "周五下午三点在南门见",
    "改到周五下午三点在南门建",
])
async def test_echo_of_an_existing_correction_is_not_a_new_user_statement(heard):
    b, upstream, _ = _call()
    said = "改到周五下午三点在南门见"
    await b.feed_provider_event({"type": "response.created", "response": {"id": "r1"}})
    await _audio(b, b"\x01\x01"*24000)
    await b.feed_provider_event({"type": "response.audio_transcript.delta", "response_id": "r1", "delta": said})
    await speech(b, "u", heard)
    assert not any(e["type"] == "response.cancel" for e in upstream)
    await b.feed_provider_event(final("u", heard))
    await b.aclose()
    b._save_user_line.assert_not_awaited()
    assert b.stats_summary["continuity"]["echo_rejected"] == 1


async def test_stop_word_identical_to_ongoing_reply_is_not_a_fresh_command():
    b, upstream, _ = _call()
    await b.feed_provider_event({"type": "response.created", "response": {"id": "r1"}})
    await _audio(b, b"\x01\x01"*24000)
    await b.feed_provider_event({"type": "response.audio_transcript.delta", "response_id": "r1", "delta": "等等"})
    await speech(b, "u", "等等")
    await b.feed_provider_event(final("u", "等等。"))
    await b.aclose()
    assert not any(e["type"] == "response.cancel" for e in upstream)
    b._save_user_line.assert_not_awaited()
    assert b.stats_summary["continuity"]["echo_rejected"] == 1
