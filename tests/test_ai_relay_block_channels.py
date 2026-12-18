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
