"""AI 代聊封禁覆盖 WS 文字聊天、语音通话入口和主动消息门槛。

生产默认 chat_ingress_backend="redis"，WS 消息走 _handle_message，不经过 SQL 入口；
这里锁住三条非 HTTP 路径都在调模型之前拦下。
"""
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, WebSocketDisconnect
from fastapi.testclient import TestClient

from app.api.realtime import voice
from app.services.authenticity import chat_block
from app.services.identity import realname
from tests.test_ws_auth import mint, protocols, secured_ws  # noqa: F401


def test_ws_message_from_blocked_user_is_rejected_before_reply(secured_ws, monkeypatch):  # noqa: F811
    s = secured_ws
    monkeypatch.setattr(realname, "chat_block_reason", AsyncMock(return_value=None))
    blocked = AsyncMock(return_value=True)
    monkeypatch.setattr(chat_block, "is_blocked", blocked)
    ticket = mint(s)
    with s.client.websocket_connect("/ws/conv", subprotocols=protocols(ticket)) as socket:
        socket.send_json({"type": "message", "data": {"message": "hello", "client_id": "c1"}})
        assert socket.receive_json() == {"type": "error", "data": {
            "code": "ai_relay_blocked", "message": "检测到异常使用，已暂停服务", "client_id": "c1",
        }}
        # 连接保留: ping 照常
        socket.send_json({"type": "ping"})
        assert socket.receive_json() == {"type": "pong"}
    blocked.assert_awaited_with("owner", role="user")
    import app.api.realtime.ws as ws
    ws._handle_message.assert_not_called()


def test_ws_message_from_unblocked_user_reaches_reply(secured_ws, monkeypatch):  # noqa: F811
    s = secured_ws
    monkeypatch.setattr(realname, "chat_block_reason", AsyncMock(return_value=None))
    monkeypatch.setattr(chat_block, "is_blocked", AsyncMock(return_value=False))
    ticket = mint(s)
    with s.client.websocket_connect("/ws/conv", subprotocols=protocols(ticket)) as socket:
        socket.send_json({"type": "message", "data": {"message": "hello", "client_id": "c1"}})
        socket.send_json({"type": "ping"})
        assert socket.receive_json() == {"type": "pong"}
    import app.api.realtime.ws as ws
    ws._handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_proactive_gate_stops_blocked_user(monkeypatch):
    from app.services import account_deletion
    from app.services.proactive import gates

    monkeypatch.setattr(gates.db, "query_raw", AsyncMock(return_value=[{"status": "active"}]))
    monkeypatch.setattr(realname, "chat_block_reason", AsyncMock(return_value=None))
    monkeypatch.setattr(account_deletion, "pending", AsyncMock(return_value=False))
    state = SimpleNamespace(workspace_id="w", user_id="u1")
    monkeypatch.setattr(chat_block, "is_blocked", AsyncMock(return_value=True))
    gate = await gates.check_workspace(state)
    assert (gate.action, gate.reason) == ("stop", "ai_relay_blocked")
    monkeypatch.setattr(chat_block, "is_blocked", AsyncMock(return_value=False))
    assert await gates.check_workspace(state) is None


def _voice_client(monkeypatch, *, blocked: bool):
    agent = SimpleNamespace(id="agent", userId="owner", status="active")
    conv = SimpleNamespace(id="conv", userId="owner", agent=agent, isDeleted=False)
    db = MagicMock()
    db.conversation.find_unique = AsyncMock(return_value=conv)
    principal = SimpleNamespace(user_id="owner", role="user", expires_at=time.time() + 600)
    monkeypatch.setattr(voice, "db", db)
    monkeypatch.setattr(voice, "is_redis_healthy", lambda: True)
    monkeypatch.setattr(voice, "offered_ticket", lambda protocols: "ticket")
    monkeypatch.setattr(voice, "origin_allowed", lambda origin: True)
    monkeypatch.setattr(voice, "consume_ticket", AsyncMock(return_value=principal))
    monkeypatch.setattr(voice, "get_patience", AsyncMock(return_value=100))
    monkeypatch.setattr(voice, "get_patience_zone", lambda patience: "normal")
    monkeypatch.setattr(voice, "_accounts_current", AsyncMock(return_value=True))
    monkeypatch.setattr(realname, "chat_block_reason", AsyncMock(return_value=None))
    monkeypatch.setattr(chat_block, "is_blocked", AsyncMock(return_value=blocked))
    # 未封禁时走到开关检查即停, 不进入通话
    monkeypatch.setattr(voice, "is_voice_call_enabled", AsyncMock(return_value=False))
    app = FastAPI()
    app.include_router(voice.router)
    return TestClient(app)


@pytest.mark.parametrize("blocked, reason", [(True, "ai_relay_blocked"), (False, "voice_call_disabled")])
def test_voice_call_entry_rejects_blocked_user(monkeypatch, blocked, reason):
    client = _voice_client(monkeypatch, blocked=blocked)
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/ws/voice/conv"):
            pass
    assert (closed.value.code, closed.value.reason) == (4403, reason)



@pytest.mark.asyncio
async def test_proactive_send_paths_stop_blocked_user_before_model(monkeypatch):
    """触发器 / 手动接口 / 时间窗共用的发送主流程, 以及首句问候、特殊日期都在调模型前停."""
    from app.services.admin_takeover import service as takeover
    from app.services.proactive import sender, special_dates

    monkeypatch.setattr(chat_block, "is_blocked", AsyncMock(return_value=True))
    monkeypatch.setattr(takeover, "is_user_taken_over", AsyncMock(return_value=False))
    monkeypatch.setattr(takeover, "is_conversation_taken_over", AsyncMock(return_value=False))
    bind = AsyncMock()
    monkeypatch.setattr("app.services.runtime_config.bind_agent_context", bind)
    eligibility = AsyncMock()
    monkeypatch.setattr(sender, "_check_send_eligibility", eligibility)
    log_skip = AsyncMock()
    monkeypatch.setattr(sender, "_log_skip", log_skip)
    can_send = AsyncMock()
    monkeypatch.setattr(special_dates, "can_send_proactive", can_send)

    state = SimpleNamespace(user_id="u1", agent_id="a1")
    assert await sender.generate_and_send_proactive(state, trigger_type="window") is False
    assert log_skip.await_args.args[2] == "ai_relay_blocked"
    assert await sender.send_first_greeting(conversation_id="c1", user_id="u1", agent_id="a1") is False
    assert await special_dates.send_special_date_proactive(
        agent_id="a1", user_id="u1", occasions=[object()]) is False

    bind.assert_not_awaited()
    eligibility.assert_not_awaited()
    can_send.assert_not_awaited()
    assert chat_block.is_blocked.await_count == 3


@pytest.mark.asyncio
async def test_reminder_for_blocked_user_skips_model_calls(monkeypatch):
    """要 AI 说的提醒在预检 (模型调用) 之前停; trigger 不认领, 由原有过期逻辑收尾."""
    from datetime import UTC, datetime, timedelta

    from app.services.admin_takeover import service as takeover
    from app.services.chat import intent_replies
    from app.services.proactive import triggers

    now = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(chat_block, "is_blocked", AsyncMock(return_value=True))
    monkeypatch.setattr(takeover, "is_user_taken_over", AsyncMock(return_value=False))
    monkeypatch.setattr(triggers, "get_redis", AsyncMock(return_value=MagicMock()))
    pre_check = AsyncMock()
    monkeypatch.setattr(intent_replies, "reminder_pre_check", pre_check)
    recent = AsyncMock()
    monkeypatch.setattr(triggers, "_fetch_recent_messages_for_reminder", recent)
    trigger = SimpleNamespace(id="trigger-1", aiAgentId="a1", userId="u1", lastFired=None,
                              triggerTime=now - timedelta(seconds=5), actionData={"summary": "喝水"})

    assert await triggers._handle_reminder_trigger(trigger, now) is None
    chat_block.is_blocked.assert_awaited_once_with("u1")
    recent.assert_not_awaited()
    pre_check.assert_not_awaited()
