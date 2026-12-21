"""Phone administrator voice is bound to the caller's own active SQL scope."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.api.realtime import voice
from app.services import desktop_login
from app.services.authenticity import chat_block
from app.services.identity import realname
from app.services.realtime_voice import call_stats
from app.services.runtime.ws_auth import SocketPrincipal
from app.services.speech_output.voices import AgentTtsSettings
from tests.test_desktop_login import ScopeDB
from tests.test_realtime_voice import _endpoint_fixtures, _FakeVoiceSocket


@pytest.fixture
def owner(monkeypatch):
    db = ScopeDB()
    db.add("own", "admin")
    db.add("other", "admin")
    agent = SimpleNamespace(id="aown", userId="own", status="active")
    conv = SimpleNamespace(
        id="cown", agent=agent, userId="own", isDeleted=False, workspaceId="wown"
    )
    accounts = voice._accounts_current
    monkeypatch.setattr(voice, "db", db)
    monkeypatch.setattr(desktop_login, "db", db)
    _endpoint_fixtures(monkeypatch, voice, conv)
    monkeypatch.setattr(voice, "_accounts_current", accounts)
    grant = SocketPrincipal("own", "admin", time.time() + 90)
    monkeypatch.setattr(voice, "consume_ticket", AsyncMock(return_value=grant))
    monkeypatch.setattr(voice, "is_voice_call_enabled", AsyncMock(return_value=False))
    monkeypatch.setattr(
        voice,
        "get_agent_tts_settings",
        AsyncMock(
            return_value=AgentTtsSettings("Mia", 0.9, 40, "自然连读。", True, 1.0)
        ),
    )
    monkeypatch.setattr(voice, "configure_session", AsyncMock())
    monkeypatch.setattr(voice, "schedule_user_present", lambda _: None)
    monkeypatch.setattr(voice, "release_call", AsyncMock())
    monkeypatch.setattr(call_stats, "persist", AsyncMock())
    monkeypatch.setattr(realname, "chat_block_reason", AsyncMock(return_value=None))
    monkeypatch.setattr(chat_block, "is_blocked", AsyncMock(return_value=False))
    try:
        yield SimpleNamespace(db=db, conv=conv, grant=grant)
    finally:
        db.sql.close()


async def test_owner_only_switch_bypass_does_not_depend_on_platform(owner, monkeypatch):
    monkeypatch.setattr(voice, "_run_pumps", AsyncMock())
    for platform in ("ios", "android", "macos", "desktop"):
        socket = _FakeVoiceSocket()
        socket.query_params = {"platform": platform}
        await voice.voice_websocket(socket, "cown")
        assert socket.accepted and socket.sent[0]["type"] == "ready"
        args = voice._run_pumps.await_args.kwargs
        assert args["admin"].principal is owner.grant and not args["desktop"]
        assert args["admin"].target["agent_id"] == "aown"
        assert await args["admin"].current()
    voice.is_voice_call_enabled.assert_not_awaited()


@pytest.mark.parametrize(
    "scenario,code",
    [
        ("downgrade", 4401),
        ("expired", 4401),
        ("other", 4403),
        ("wrong_workspace", 4403),
        ("other_agent", 4403),
        ("deleted", 4401),
        ("deletion", 4403),
        ("archived", 4403),
        ("read_failed", 4401),
        ("scope_failed", 4403),
        ("realname", 4403),
        ("blocked", 4403),
    ],
)
async def test_admin_cannot_bypass_other_checks_at_handshake(
    owner, scenario, code, monkeypatch
):
    if scenario == "downgrade":
        owner.db.sql.execute("UPDATE users SET role='user'")
    elif scenario == "other":
        voice.consume_ticket.return_value = SocketPrincipal(
            "other", "admin", time.time() + 90
        )
        voice.is_voice_call_enabled.return_value = True
    elif scenario == "expired":
        voice.consume_ticket.return_value = SocketPrincipal(
            "own", "admin", time.time() - 1
        )
    elif scenario == "wrong_workspace":
        owner.conv.workspaceId = "wother"
    elif scenario == "other_agent":
        owner.conv.agent.id = "aother"
    elif scenario == "deleted":
        owner.db.sql.execute("UPDATE users SET status='deleting'")
    elif scenario == "deletion":
        owner.db.sql.execute("UPDATE users SET deletion_due_at=1")
    elif scenario == "archived":
        owner.db.sql.execute("UPDATE chat_workspaces SET status='archived'")
    elif scenario == "read_failed":
        monkeypatch.setattr(
            owner.db.user, "find_unique", AsyncMock(side_effect=ConnectionError())
        )
    elif scenario == "scope_failed":
        monkeypatch.setattr(
            owner.db, "query_raw", AsyncMock(side_effect=RuntimeError())
        )
    elif scenario == "realname":
        realname.chat_block_reason.return_value = "minor_blocked"
    elif scenario == "blocked":
        chat_block.is_blocked.return_value = True
    socket = _FakeVoiceSocket()
    await voice.voice_websocket(socket, "cown")
    assert not socket.accepted and socket.closed_with == code
    voice.get_agent_tts_settings.assert_not_awaited()


async def test_admin_demoted_during_setup_cannot_receive_ready(owner, monkeypatch):
    async def demote(*args, **kwargs):
        owner.db.sql.execute("UPDATE users SET role='user'")

    monkeypatch.setattr(voice, "configure_session", demote)
    monkeypatch.setattr(voice, "_run_pumps", AsyncMock())
    socket = _FakeVoiceSocket()
    await voice.voice_websocket(socket, "cown")
    assert socket.accepted
    assert [event["code"] for event in socket.sent] == ["voice_authorization_ended"]
    voice._run_pumps.assert_not_awaited()
    voice.release_call.assert_awaited_once()


@pytest.mark.parametrize("scenario", ["demote", "expire", "rebind", "offline"])
async def test_live_admin_call_stops_on_expiry_or_scope_change(
    owner, scenario, monkeypatch
):
    scope = await voice._admin_scope(owner.grant, "cown")
    grant = (
        owner.grant
        if scenario != "expire"
        else SocketPrincipal("own", "admin", time.time() - 1)
    )
    admin = voice._AdminCall(grant, scope)
    if scenario == "demote":
        # Retain the first successful lookup; downgrade before the next check
        # so that the test also catches a one-shot watcher that never polls.
        query = owner.db.query_raw

        async def demote_after_read(*args):
            rows = await query(*args)
            owner.db.sql.execute("UPDATE users SET role='user'")
            return rows

        monkeypatch.setattr(
            owner.db, "query_raw", AsyncMock(side_effect=demote_after_read)
        )
    elif scenario == "rebind":
        owner.db.sql.execute("UPDATE conversations SET execution_generation='g6'")
    elif scenario == "offline":
        monkeypatch.setattr(
            owner.db, "query_raw", AsyncMock(side_effect=RuntimeError())
        )
    stopped = set()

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

    monkeypatch.setattr(voice, "_DESKTOP_CHECK_SECONDS", 0.001)
    socket = SimpleNamespace(receive=read, send_json=AsyncMock())
    bridge = SimpleNamespace(
        provider_stalled=asyncio.Event(),
        begin_close=Mock(),
        aclose=AsyncMock(),
        sync_dialogue=AsyncMock(),
    )
    await asyncio.wait_for(
        voice._run_pumps(
            websocket=socket,
            sock=provider(),
            bridge=bridge,
            conversation_id="cown",
            token="lease",
            admin=admin,
        ),
        1,
    )
    assert stopped == {"client", "model"}
    bridge.aclose.assert_awaited_once()
    assert socket.send_json.await_args.args[0]["code"] == "voice_authorization_ended"
    if scenario == "demote":
        assert owner.db.query_raw.await_count == 2
