"""Only the voice endpoint may consume a paired desktop's ticket."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.api.realtime import voice
from app.services.runtime import ws_auth
from tests.test_ws_auth import TicketRedis

DEVICE = "d" * 32


async def test_desktop_principal_is_always_limited_to_own_account(monkeypatch):
    owner = SimpleNamespace(role="admin", status="active", archivedAt=None)
    monkeypatch.setattr(voice, "db", SimpleNamespace(user=SimpleNamespace(find_unique=AsyncMock(return_value=owner))))
    principal = ws_auth.SocketPrincipal("owner", "user", time.time()+90, DEVICE)
    assert await voice._accounts_current(principal, "owner")
    assert not await voice._accounts_current(principal, "another")
    assert not await voice._accounts_current(ws_auth.SocketPrincipal("owner", "admin", time.time()+90, DEVICE), "owner")
    assert not await voice._accounts_current(ws_auth.SocketPrincipal("owner", "user", time.time()+90), "owner")
    owner.status = "deleted"
    assert not await voice._accounts_current(principal, "owner")


@pytest.fixture
def tickets(monkeypatch):
    store = TicketRedis()
    monkeypatch.setattr(ws_auth, "get_redis", AsyncMock(return_value=store))
    return store


async def _mint(*, device=DEVICE, role="user"):
    principal = {"sub": "owner", "role": role, "exp": time.time() + 90}
    return (await ws_auth.issue_ticket("room", principal, desktop_id=device))["ticket"]


async def test_desktop_ticket_cannot_log_into_text_chat_or_another_conversation(tickets):
    ticket = await _mint()
    assert all(key.startswith("ws:desktop-voice:") for key in tickets.values)
    with pytest.raises(ws_auth.TicketInvalid):
        await ws_auth.consume_ticket(ticket, "room")
    actor = await ws_auth.consume_ticket(ticket, "room", "voice")
    assert (actor.user_id, actor.role, actor.desktop_id) == ("owner", "user", DEVICE)
    with pytest.raises(ws_auth.TicketInvalid):
        await ws_auth.consume_ticket(ticket, "room", "voice")
    ticket = await _mint()
    with pytest.raises(ws_auth.TicketInvalid):
        await ws_auth.consume_ticket(ticket, "wrong", "voice")
    with pytest.raises(ws_auth.TicketInvalid):
        await ws_auth.consume_ticket(ticket, "room", "voice")


async def test_scope_cannot_be_changed_by_serialized_claims(tickets):
    for device, role in [("short", "user"), (DEVICE, "admin"), (1234, "user")]:
        with pytest.raises(ws_auth.TicketInvalid):
            await _mint(device=device, role=role)
    for device, field in [(DEVICE, ""), (DEVICE, None), (None, DEVICE)]:
        ticket = await _mint(device=device)
        key = next(iter(tickets.values))
        claims = json.loads(tickets.values[key])
        claims["desktop_id"] = field
        tickets.values[key] = json.dumps(claims)
        with pytest.raises(ws_auth.TicketInvalid):
            await ws_auth.consume_ticket(ticket, "room", "voice")
    legacy = await ws_auth.consume_ticket(await _mint(device=None), "room", "voice")
    assert legacy.desktop_id is None


async def test_revoked_before_handshake_never_fetches_context(tickets, monkeypatch):
    ticket = await _mint()
    socket = SimpleNamespace(scope={"subprotocols": [
        ws_auth.CHAT_PROTOCOL, ws_auth.TICKET_PROTOCOL_PREFIX + ticket,
    ]}, headers={}, close=AsyncMock(), accept=AsyncMock())
    monkeypatch.setattr(voice, "is_redis_healthy", lambda: True)
    access = AsyncMock(return_value=False)
    monkeypatch.setattr(voice, "_desktop_access", access)
    context = AsyncMock()
    monkeypatch.setattr(voice, "load_call_context", context)
    await voice.voice_websocket(socket, "room")
    socket.close.assert_awaited_once_with(code=4401, reason="desktop_authorization_ended")
    socket.accept.assert_not_called()
    context.assert_not_awaited()
    assert access.await_args.args[0].desktop_id == DEVICE
    assert access.await_args.kwargs == {"verify_owner": True}


@pytest.mark.parametrize("still_authorized", [False, True])
async def test_desktop_uses_agent_voice_and_rechecks_access_before_ready(monkeypatch, still_authorized):
    from app.services.realtime_voice import call_stats
    from app.services.speech_output.voices import AgentTtsSettings
    from tests.test_realtime_voice import _endpoint_fixtures, _FakeVoiceSocket

    agent = SimpleNamespace(id="agent-1", userId="user-1", status="active")
    conv = SimpleNamespace(id="room", agent=agent, userId="user-1", isDeleted=False, workspaceId="w")
    _endpoint_fixtures(monkeypatch, voice, conv)
    grant = ws_auth.SocketPrincipal("user-1", "user", time.time() + 90, DEVICE)
    access = AsyncMock(side_effect=[True, still_authorized])
    monkeypatch.setattr(voice, "consume_ticket", AsyncMock(return_value=grant))
    monkeypatch.setattr(voice, "_desktop_access", access)
    monkeypatch.setattr(voice, "is_voice_call_enabled", AsyncMock(return_value=False))
    monkeypatch.setattr(voice, "get_agent_tts_settings", AsyncMock(
        return_value=AgentTtsSettings("Mia", 0.9, 40, "自然连读。", True, 1.0)))
    monkeypatch.setattr(voice, "configure_session", AsyncMock())
    monkeypatch.setattr(voice, "schedule_user_present", lambda _: None)
    monkeypatch.setattr(voice, "release_call", AsyncMock())
    monkeypatch.setattr(call_stats, "persist", AsyncMock())
    monkeypatch.setattr(voice, "_run_pumps", AsyncMock())
    socket = _FakeVoiceSocket()
    await voice.voice_websocket(socket, "room")
    assert access.await_count == 2
    assert all(c.kwargs["verify_owner"] for c in access.await_args_list)
    voice.consume_ticket.assert_awaited_once_with("ticket", "room", "voice")
    voice.is_voice_call_enabled.assert_not_awaited()
    voice.release_call.assert_awaited_once_with("room", "lock-token")
    assert voice.configure_session.await_args.kwargs["voice"] == "Mia"
    if still_authorized:
        assert socket.sent[0]["type"] == "ready" and socket.sent[0]["voice"] == "Mia"
        params = voice._run_pumps.await_args.kwargs
        assert params["desktop"] is grant and params["bridge"].stats.platform == "desktop"
    else:
        assert [event["code"] for event in socket.sent] == ["desktop_authorization_ended"]
        voice._run_pumps.assert_not_awaited()


@pytest.mark.parametrize("state", ["expired", "revoked", "unavailable", "owner_changed"])
async def test_revocation_cancels_both_live_audio_pumps(monkeypatch, state):
    from app.services import desktop_login
    stopped = set()
    sent = []
    grant = ws_auth.SocketPrincipal("owner", "user", time.time() + (60 if state != "expired" else -1), DEVICE)

    async def read():
        try:
            await asyncio.Future()
        finally:
            stopped.add("client")

    async def provider():
        try:
            await asyncio.Future()
            yield {}
        finally:
            stopped.add("model")

    async def send(event):
        assert stopped == {"client", "model"}
        sent.append(event)

    async def active(user, device, conversation, *, verify_owner):
        assert (user, device, conversation) == ("owner", DEVICE, "room")
        if state == "unavailable":
            raise ConnectionError()
        return state == "owner_changed" and not verify_owner

    check = AsyncMock(side_effect=active)
    monkeypatch.setattr(desktop_login, "desktop_session_active", check)
    monkeypatch.setattr(voice, "_DESKTOP_CHECK_SECONDS", 0.001)
    socket = SimpleNamespace(receive=read, send_json=send)
    bridge = SimpleNamespace(provider_stalled=asyncio.Event(), begin_close=Mock(),
                             aclose=AsyncMock(), sync_dialogue=AsyncMock())
    await asyncio.wait_for(voice._run_pumps(websocket=socket, sock=provider(), bridge=bridge,
                                            conversation_id="room", token="lease", desktop=grant), 1)
    assert sent == [{"type": "error", "code": "desktop_authorization_ended"}]
    bridge.begin_close.assert_called_once()
    bridge.aclose.assert_awaited_once()
    assert check.await_count == {"expired": 0, "owner_changed": 10}.get(state, 1)
