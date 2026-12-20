"""Call boundaries: delivery profile, final-ASR evidence and audible replies."""

import asyncio
import base64
import json
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.api.realtime import voice as endpoint
from app.services.realtime_voice.bridge import MemoryResult, VoiceBridge
from app.services.realtime_voice.provider import RealtimeSetupError, configure_session
from app.services.speech_output.client import SpeechSynthesisError
from tests.test_realtime_voice import _FakeVoiceSocket, _ScriptedProvider, _endpoint_fixtures
from tests.test_realtime_voice_memory import _memory, _notes, _reply_done, _user_says


def _call(**kwargs):
    provider, client = [], []

    async def upstream(event):
        provider.append(event)

    async def downstream(event):
        client.append(event)

    return VoiceBridge(
        send_provider=upstream, send_client=downstream, instructions="BASE",
        save_user_line=AsyncMock(return_value="user-id"),
        save_assistant_line=AsyncMock(return_value="agent-id"),
        retrieve_memories=kwargs.pop("retrieve", AsyncMock(return_value=[])), **kwargs,
    ), provider, client


async def _audio(bridge, pcm, response_id="r1"):
    await bridge.feed_provider_event({
        "type": "response.audio.delta", "delta": base64.b64encode(pcm).decode(),
        "response_id": response_id, "item_id": f"msg-{response_id}",
    })


@pytest.mark.parametrize("session", [
    {"voice": "wrong-voice"},
    {"audio": {"output": {"voice": "wrong-voice"}}},
    {"audio": {"output": {"format": {"sample_rate": 16000}}}},
])
async def test_incompatible_session_does_not_receive_history(session):
    sock = _ScriptedProvider([{"type": "session.updated", "session": session}])
    with pytest.raises(RealtimeSetupError):
        await configure_session(sock, instructions="role", voice="correct-voice",
                                history=[{"role": "user", "text": "私密历史"}])
    assert [e["type"] for e in sock.sent] == ["session.update"]


async def test_incompatible_realtime_model_fails_before_loading_or_dialling(monkeypatch):
    conv = SimpleNamespace(id="c", userId="user-1", isDeleted=False,
                           agent=SimpleNamespace(id="a", userId="user-1", status="active"))
    _endpoint_fixtures(monkeypatch, endpoint, conv)
    monkeypatch.setattr(endpoint, "release_call", AsyncMock())
    monkeypatch.setattr(endpoint, "resolve_agent_tts_model", AsyncMock(side_effect=SpeechSynthesisError("model")))
    monkeypatch.setattr(endpoint, "get_agent_tts_settings", AsyncMock())
    monkeypatch.setattr(endpoint, "connect_realtime", Mock())
    ws = _FakeVoiceSocket()
    await endpoint.voice_websocket(ws, "c")
    assert ws.sent[0]["code"] == "not_configured"
    endpoint.get_agent_tts_settings.assert_not_awaited()
    endpoint.connect_realtime.assert_not_called()
    endpoint.release_call.assert_awaited_once()


@pytest.mark.parametrize("live,final", [
    ("我下周六要去上海看展", "我下周六不要去上海看展"),
    ("你还记得周五定的那次聚会吗", "你还记得周六定的那次聚会吗"),
    ("我们上次约的是公园南门", "我们上次约的是公园北门"),
    ("那次跑了35公里", "那次跑了3.5公里"),
])
async def test_preview_that_already_finished_cannot_poison_the_final_turn(live, final):
    credit = Mock()
    async def retrieve(query, previous):
        key = "wrong" if query == live else "right"
        return MemoryResult([_memory(key, key)], [key + "-candidate"])

    bridge, provider, _ = _call(retrieve=retrieve, record_usage=credit)
    await bridge.feed_provider_event({"type": "input_audio_buffer.speech_started", "item_id": "u"})
    await bridge.feed_provider_event({"type": "conversation.item.input_audio_transcription.delta",
                                      "item_id": "u", "text": live})
    await bridge.feed_provider_event({"type": "input_audio_buffer.speech_stopped", "item_id": "u"})
    await bridge._segments["u"].prefetch
    assert bridge._slot.lines == []
    credit.assert_not_called()
    await bridge.feed_provider_event({"type": "conversation.item.input_audio_transcription.completed",
                                      "item_id": "u", "transcript": final})
    await bridge._reply_task
    [note] = _notes(provider)
    assert "right" in note and "wrong" not in note
    credit.assert_called_once_with("user-id", ["right"], ["right-candidate"])
    await bridge.aclose()


async def test_late_lookup_cannot_become_the_next_turn_or_an_unrelated_tool_answer():
    credit = Mock()
    async def retrieve(query, previous):
        if query == "你记得我在哪上学吗":
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                return [_memory("late", "学校")]
        return [_memory("cat", "橘猫")] if query == "我的宠物" else []

    bridge, provider, _ = _call(retrieve=retrieve, record_usage=credit, memory_wait_s=0.01)
    await _user_says(bridge, "你记得我在哪上学吗")
    await bridge.feed_provider_event({"type": "response.created"})
    await bridge.feed_provider_event({
        "type": "response.function_call_arguments.done", "name": "recall_memory",
        "call_id": "tool", "arguments": json.dumps({"query": "我的宠物"}),
    })
    await bridge.feed_provider_event({"type": "response.done", "response": {"status": "completed"}})
    await bridge._tool_task
    outputs = [e["item"]["output"] for e in provider if e.get("item", {}).get("type") == "function_call_output"]
    assert len(outputs) == 1 and "橘猫" in outputs[0] and "学校" not in outputs[0]
    await _reply_done(bridge, "养的是猫")
    await _user_says(bridge, "晚饭吃什么呢")
    assert not _notes(provider)
    credit.assert_called_once_with("user-id", ["cat"], [])
    await bridge.aclose()


async def test_partial_asr_failure_is_not_a_persisted_fact():
    bridge, provider, _ = _call()
    await bridge.feed_provider_event({"type": "input_audio_buffer.speech_started", "item_id": "u"})
    await bridge.feed_provider_event({"type": "conversation.item.input_audio_transcription.delta",
                                      "item_id": "u", "text": "我要去"})
    await bridge.feed_provider_event({"type": "input_audio_buffer.speech_stopped", "item_id": "u"})
    await bridge.feed_provider_event({"type": "conversation.item.input_audio_transcription.failed", "item_id": "u"})
    await bridge._reply_task
    assert not bridge.message_ids and not bridge.transcript_pairs
    assert provider[-1]["type"] == "response.create"
    await bridge.aclose()


async def test_first_follow_up_uses_chat_topic_even_after_a_greeting_and_small_talk():
    history = [
        {"role": "system", "text": "上次聊天的过期话题"},
        {"role": "user", "text": "我们约在南门碰头"},
        {"role": "assistant", "text": "好，那周六几点？"},
        {"role": "user", "text": "嗯"},
    ]
    topic = endpoint._recent_topic(history)
    assert "南门" in topic and "周六" in topic and "上次聊天" not in topic
    retrieve = AsyncMock(return_value=[])
    bridge, provider, _ = _call(retrieve=retrieve, initial_topic=topic, voice_hint=lambda: "语速稍慢。")
    await bridge.feed_client_text('{"type": "greet"}')
    await _reply_done(bridge, "喂，能听见我吗？")
    await _user_says(bridge, "你好")
    await _reply_done(bridge, "听得见，信号还不错")
    await _user_says(bridge, "那后来呢")
    retrieve.assert_awaited_once_with("那后来呢", topic)
    assert _notes(provider) == ["语速稍慢。"] * 3
    await bridge.aclose()


@pytest.mark.parametrize("answer", ["南门", "周六", "没去", "换了", "十点半"])
async def test_short_corrections_interrupt_and_delete_unheard_provider_reply(answer):
    bridge, provider, client = _call()
    await bridge.feed_provider_event({"type": "response.created", "response": {"id": "r1"}})
    await _audio(bridge, b"\x00\x01" * 24000)
    await bridge.feed_provider_event({"type": "response.done", "response": {
        "id": "r1", "status": "completed", "output": [{"type": "message", "role": "assistant",
        "id": "msg-r1", "content": [{"transcript": "定在周五北门见面吧"}]}]}})
    await bridge.feed_provider_event({"type": "input_audio_buffer.speech_started", "item_id": "u"})
    await bridge.feed_provider_event({"type": "input_audio_buffer.speech_stopped", "item_id": "u"})
    await bridge.feed_provider_event({"type": "conversation.item.input_audio_transcription.completed",
                                      "item_id": "u", "transcript": answer})
    await bridge._reply_task
    assert bridge.message_ids == ["user-id"]
    assert [e["type"] for e in client[-3:]] == ["speech.started", "speech.stopped", "transcript.user"]
    assert [e["item_id"] for e in provider if e["type"] == "conversation.item.delete"] == ["msg-r1"]
    assert not any(e["type"] == "response.cancel" for e in provider)
    assert bridge.transcript_pairs[0]["text"] == answer
    await bridge.aclose()


async def test_misaligned_pcm_volume_and_stale_response_packets():
    bridge, provider, client = _call(output_volume=25)
    await bridge.feed_provider_event({"type": "response.created", "response": {"id": "r1"}})
    raw = struct.pack("<4h", -400, 0, 1000, 2500)
    for pcm in (raw[:1], raw[1:5], raw[5:]):
        await _audio(bridge, pcm)
    received = b"".join(base64.b64decode(e["audio"]) for e in client if e["type"] == "audio.delta")
    assert struct.unpack("<4h", received) == (-200, 0, 500, 1250)
    await bridge.feed_client_text('{"type":"interrupt"}')
    await bridge.feed_provider_event({"type": "response.done", "response": {"id": "r1", "status": "cancelled"}})
    assert provider[-1]["item_id"] == "msg-r1"
    await bridge.feed_provider_event({"type": "response.created", "response": {"id": "r2"}})
    client.clear()
    await _audio(bridge, raw, "r1")
    await bridge.feed_provider_event({"type": "response.done", "response": {"id": "r1"}})
    assert not client and bridge._responding
    await _audio(bridge, raw, "r2")
    assert client[-1]["type"] == "audio.delta"
    await bridge.aclose()


async def test_buffered_interrupt_and_hang_up_do_not_store_a_complete_reply():
    bridge, provider, client = _call()
    await _audio(bridge, b"\x00\x01" * 24000)
    await _reply_done(bridge, "用户没有听完的尾句", simulate_playback=False)
    await bridge.feed_client_text('{"type":"interrupt"}')
    assert client[-1] == {"type": "interrupted"}
    assert provider[-1]["item_id"] == "msg-r1"
    await _audio(bridge, b"\x00\x01" * 24000, "r2")
    await _reply_done(bridge, "接着说的第二句", simulate_playback=False)
    await bridge.aclose()
    bridge._save_assistant_line.assert_not_awaited()
    assert not bridge.message_ids


async def test_fully_played_reply_uses_the_original_turn_id_and_is_stored_once(monkeypatch):
    from app.services.realtime_voice import bridge as module
    monkeypatch.setattr(module, "_CLIENT_LEAD_S", 0)
    bridge, _, _ = _call()
    await _user_says(bridge, "接着说")
    await _audio(bridge, b"\x00\x01" * 480)
    await _reply_done(bridge, "今晚见。", simulate_playback=False)
    bridge._user_message_id = "later-turn"
    await asyncio.sleep(0.05)
    await bridge.aclose()
    bridge._save_assistant_line.assert_awaited_once_with("今晚见。", "user-id", False)
    assert bridge.message_ids == ["user-id", "agent-id"]


async def test_out_of_order_asr_corrections_are_persisted_in_speech_order():
    async def retrieve(text, previous):
        return [_memory(text, text)]

    bridge, provider, _ = _call(retrieve=retrieve)
    for item in ("first", "correction"):
        await bridge.feed_provider_event({"type": "input_audio_buffer.speech_started", "item_id": item})
        await bridge.feed_provider_event({"type": "input_audio_buffer.speech_stopped", "item_id": item})
    await bridge.feed_provider_event({"type": "conversation.item.input_audio_transcription.completed",
                                      "item_id": "correction", "transcript": "不对，改周六"})
    assert not bridge.transcript_pairs
    await bridge.feed_provider_event({"type": "conversation.item.input_audio_transcription.completed",
                                      "item_id": "first", "transcript": "我们约周五"})
    await bridge._reply_task
    assert [p["text"] for p in bridge.transcript_pairs] == ["我们约周五", "不对，改周六"]
    assert sum(e["type"] == "response.create" for e in provider) == 1
    # The model already has the final utterance. Do not give an old
    # retrieval more authority than the user's explicit correction.
    assert not _notes(provider)
    await bridge.aclose()


async def test_a_local_correction_silences_stale_memories_but_explicit_recall_still_works():
    retrieve = AsyncMock(return_value=[_memory("old", "以前在北门排练")])
    bridge, provider, _ = _call(retrieve=retrieve)
    await _user_says(bridge, "说说排练吧")
    await _reply_done(bridge, "好呀")
    assert "北门" in _notes(provider)[-1]
    provider.clear()
    await _user_says(bridge, "现在定在周日下午两点东门")
    await _reply_done(bridge, "那周日见")
    await _user_says(bridge, "我刚才说几点？")
    await _reply_done(bridge, "下午两点")
    await _user_says(bridge, "我准备带一把蓝色的伞")
    await _reply_done(bridge, "行")
    assert not _notes(provider) and retrieve.await_count == 1
    await _user_says(bridge, "上周最后定的排练地点呢？")
    assert "北门" in _notes(provider)[-1] and retrieve.await_count == 2
    await bridge.aclose()


async def test_new_turn_preempts_tool_lookup_and_replies_to_new_subject():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def retrieve(text, previous):
        if text == "旧话题":
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        return []

    bridge, provider, _ = _call(retrieve=retrieve)
    await _user_says(bridge, "你还记得以前的事吗")
    await bridge.feed_provider_event({"type": "response.created"})
    await bridge.feed_provider_event({
        "type": "response.function_call_arguments.done", "name": "recall_memory",
        "call_id": "old", "arguments": json.dumps({"query": "旧话题"}),
    })
    await bridge.feed_provider_event({"type": "response.done", "response": {"status": "completed"}})
    await asyncio.wait_for(started.wait(), 1)
    await asyncio.wait_for(_user_says(bridge, "不用查了，我们聊点别的"), 1)
    assert cancelled.is_set()
    assert provider[-1]["type"] == "response.create"
    outputs = [e["item"]["output"] for e in provider if e.get("item", {}).get("type") == "function_call_output"]
    assert len(outputs) == 1 and "最新话题" in outputs[0]
    await bridge.aclose()


@pytest.mark.parametrize("volume,delta", [
    (0, "AAE="), (50, "AQ=="), (50, "not a pcm packet"), (50, "AAAAAA=="), (50, ""),
])
async def test_unplayable_reply_does_not_create_memory_evidence(volume, delta):
    bridge, provider, _ = _call(output_volume=volume)
    await bridge.feed_provider_event({"type": "response.audio.delta", "item_id": "audio", "delta": delta})
    await _reply_done(bridge, "其实我一直住在杭州", simulate_playback=False)
    assert bridge.message_ids == []
    assert provider[-1]["item_id"] == "audio"
    bridge._save_assistant_line.assert_awaited_once_with("其实我一直住在杭州", None, True)
    await bridge.aclose()


async def test_completed_transcript_without_pcm_does_not_inherit_prior_playback():
    bridge, provider, client = _call()
    await _reply_done(bridge, "这是听到的第一句")
    await bridge.feed_provider_event({"type": "response.created", "response": {"id": "silent"}})
    await bridge.feed_provider_event({"type": "response.done", "response": {
        "status": "completed", "id": "silent", "output": [{
            "type": "message", "role": "assistant", "id": "unheard",
            "content": [{"type": "audio", "transcript": "我答应过周六去看展"}],
        }],
    }})
    assert bridge.message_ids == ["agent-id"]
    assert not bridge._pending_playback
    assert provider[-1]["item_id"] == "unheard"
    assert client[-1] == {"type": "response.done", "interrupted": True}
    assert [p["interrupted"] for p in bridge.transcript_pairs] == [False, True]
    await bridge.aclose()


async def test_silent_tool_preamble_does_not_block_recall_or_the_spoken_answer():
    bridge, provider, _ = _call(retrieve=AsyncMock(return_value=[_memory("cat", "用户养了一只橘猫")]))
    await bridge.feed_provider_event({"type": "response.created"})
    await bridge.feed_provider_event({
        "type": "response.function_call_arguments.done", "name": "recall_memory",
        "call_id": "look-up", "arguments": json.dumps({"query": "宠物"}),
    })
    await _reply_done(bridge, "我想想", simulate_playback=False)
    await bridge._tool_task
    assert "橘猫" in provider[-2]["item"]["output"]
    assert provider[-1]["type"] == "response.create"
    assert not bridge.message_ids
    await _reply_done(bridge, "你养了一只橘猫")
    assert bridge.message_ids == ["agent-id"]
    bridge._save_assistant_line.assert_awaited_with("你养了一只橘猫", None, False)
    await bridge.aclose()


async def test_request_wait_timeout_is_observable_and_never_credited():
    async def slow(query, previous):
        await asyncio.sleep(10)

    credit = Mock()
    bridge, provider, _ = _call(retrieve=slow, record_usage=credit, memory_wait_s=0.01)
    await _user_says(bridge, "我上次说了什么")
    await asyncio.sleep(0)
    assert provider[-1]["type"] == "response.create"
    assert bridge.stats_summary["retrieval"]["timeouts"] == 1
    credit.assert_not_called()
    await bridge.aclose()
