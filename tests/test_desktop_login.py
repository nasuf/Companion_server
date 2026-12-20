"""Real HTTP/JWT and Redis transactions, no external account, DB or microphone."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from fastapi import FastAPI
from httpx import AsyncClient, ASGITransport
import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError, WatchError

from app.api import deps
from app.api.public import desktop_login as api
from app.services import desktop_login as pairing
from app.services.auth import create_jwt
from app.services.runtime import ws_auth


@pytest.fixture
async def redis():
    # CI already provisions a disposable Redis in each test shard. Never touch
    # the app's REDIS_URL, and never flush even the shared disposable databases.
    if os.getenv("RUNTIME_JOB_TEST_REDIS_URL") == "redis://127.0.0.1:6379/15":
        client = Redis.from_url("redis://127.0.0.1:6379/15", decode_responses=True)
        async with client:
            yield client
        return
    binary = shutil.which("redis-server")
    if not binary:
        pytest.skip("install redis-server for local transactional QR tests")
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        path = Path(tmp) / "cache.sock"
        proc = subprocess.Popen(
            [binary, "--port", "0", "--unixsocket", str(path), "--unixsocketperm", "700",
             "--dir", tmp, "--save", "", "--appendonly", "no"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            async with Redis(unix_socket_path=str(path), decode_responses=True) as client:
                async with asyncio.timeout(5):
                    while not path.exists():
                        await asyncio.sleep(.01)
                await client.ping()
                yield client
        finally:
            proc.terminate()
            proc.wait(timeout=5)


class ScopeDB:
    """Run the actual join against an isolated relational fixture."""

    def __init__(self):
        self.sql = sqlite3.connect(":memory:")
        self.sql.row_factory = sqlite3.Row
        self.sql.executescript("""
            CREATE TABLE users(id,role,status,archived_at,deletion_requested_at,deletion_due_at,execution_generation);
            CREATE TABLE ai_agents(id,user_id,status,archived_at,nickname,name,execution_generation);
            CREATE TABLE chat_workspaces(id,user_id,status,archived_at,agent_id,created_at,execution_generation);
            CREATE TABLE conversations(id,user_id,agent_id,workspace_id,archived_at,is_deleted,updated_at,execution_generation);
        """)
        self.user = SimpleNamespace(find_unique=self.account)

    def add(self, uid, role="user"):
        self.sql.execute("INSERT INTO users VALUES(?,?,'active',NULL,NULL,NULL,'g1')", (uid, role))
        self.sql.execute("INSERT INTO ai_agents VALUES(?,?,'active',NULL,'小伴','伴生','g2')", ("a"+uid, uid))
        self.sql.execute("INSERT INTO chat_workspaces VALUES(?,?,'active',NULL,?,0,'g3')", ("w"+uid, uid, "a"+uid))
        self.sql.execute("INSERT INTO conversations VALUES(?,?,?,?,NULL,false,0,'g4')",
                         ("c"+uid, uid, "a"+uid, "w"+uid))

    async def account(self, *, where):
        row = self.sql.execute("SELECT role,status,archived_at FROM users WHERE id=?", (where["id"],)).fetchone()
        return SimpleNamespace(role=row[0], status=row[1], archivedAt=row[2]) if row else None

    async def query_raw(self, stmt, *args):
        sql = stmt.replace("$1", "?1").replace("$2::text", "?2").replace("$2", "?2")
        return [dict(row) for row in self.sql.execute(sql, args)]


def bearer(token):
    return {"Authorization": "Bearer " + token}


@pytest.fixture
async def client(redis, monkeypatch):
    database = ScopeDB()
    uid = uuid4().hex
    monkeypatch.setattr(pairing, "PILOT_KEY", "desktop:test:pilot:" + uid)
    database.add(uid)
    database.add("other"+uid)
    database.add("admin"+uid, "admin")
    monkeypatch.setattr("app.db.db", database)
    monkeypatch.setattr(pairing, "db", database)
    monkeypatch.setattr(deps, "is_redis_healthy", lambda: True)
    for mod in [api, pairing, ws_auth]:
        monkeypatch.setattr(mod, "get_redis", AsyncMock(return_value=redis))
    monkeypatch.setattr(pairing, "is_voice_call_enabled", AsyncMock(return_value=True))
    monkeypatch.setattr(pairing.chat_block, "is_blocked", AsyncMock(return_value=False))
    monkeypatch.setattr(pairing.realname, "chat_block_reason", AsyncMock(return_value=None))
    app = FastAPI()
    app.include_router(api.router)
    transport = ASGITransport(app=app, client=(uid, 1010))
    async with AsyncClient(transport=transport, base_url="http://test/auth/desktop/") as http:
        http.uid = uid
        http.other = bearer(create_jwt("other"+uid, "user"))
        http.owner = bearer(create_jwt(uid, "user"))
        http.admin = bearer(create_jwt("admin"+uid, "admin"))
        http.sql = database.sql
        http.redis = redis
        yield http
    database.sql.close()


async def test_private_desktop_pilot_never_grants_admin_rights(client):
    h = client
    uid = "admin" + h.uid
    pairing.is_voice_call_enabled.return_value = False
    key = pairing.PILOT_KEY
    scan, confirm, proof = await start(h)
    assert (await h.get("active", headers=h.admin)).status_code == 403
    assert (await h.post("inspect", json=scan, headers=h.admin)).status_code == 403
    await h.redis.set(key, "无效名单", ex=60)
    assert (await h.get("active", headers=h.admin)).status_code == 403
    await h.redis.set(key, pairing._digest(uid), ex=60)
    assert (await h.get("active", headers=h.admin)).json() == {"active": False}
    assert (await h.get("active", headers=h.owner)).status_code == 403
    assert (await h.post("inspect", json=scan, headers=h.owner)).status_code == 403
    assert (await h.post("inspect", json=scan, headers=h.admin)).status_code == 200
    await h.redis.delete(key)
    assert (await h.post("approve", json=confirm, headers=h.admin)).status_code == 403
    await h.redis.set(key, pairing._digest(uid), ex=60)
    assert (await h.post("approve", json=confirm, headers=h.admin)).status_code == 200
    await h.redis.delete(key)
    assert (await h.post("poll", json=proof)).status_code == 403
    await h.redis.set(key, pairing._digest(uid), ex=60)
    device = (await h.post("poll", json=proof)).json()
    assert device["conversation_id"] == "c" + uid
    token = bearer(device["device_token"])
    ticket = (await h.post("ticket", headers=token)).json()["ticket"]
    principal = await ws_auth.consume_ticket(ticket, device["conversation_id"], "voice")
    assert principal.role == "user" and principal.user_id == uid
    pairing.realname.chat_block_reason.assert_awaited_once_with(uid)
    pairing.chat_block.is_blocked.assert_awaited_once_with(uid, role="user")
    assert await pairing.desktop_session_active(uid, principal.desktop_id, "c"+uid, verify_owner=True)
    await h.redis.delete(key)
    assert not await pairing.desktop_session_active(uid, principal.desktop_id, "c"+uid)
    assert (await h.post("ticket", headers=token)).status_code == 403
    assert (await h.get("active", headers=h.admin)).json()["active"]
    assert (await h.post("revoke", headers=h.admin, json={"device_id": principal.desktop_id})).status_code == 200
    assert (await h.get("active", headers=h.admin)).status_code == 403


async def start(http):
    response = await http.post("start", json={})
    assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
    data = response.json()
    assert re.fullmatch("[a-zA-Z0-9_-]{32}", data["session_id"])
    assert re.fullmatch("[a-zA-Z0-9_-]{43}", data["poll_secret"])
    assert re.fullmatch("[0-9]{6}", data["code"])
    assert data["expires_in"] == 120
    scan = {"session_id": data["session_id"]}
    return scan, {**scan, "code": data["code"]}, {**scan, "poll_secret": data["poll_secret"]}


async def approve(http):
    scan, confirmation, proof = await start(http)
    result = await http.post("inspect", json=scan, headers=http.owner)
    assert result.json()["code"] == confirmation["code"]
    assert (await http.post("approve", json=confirmation, headers=http.owner)).json() == {"ok": True}
    return proof


async def redeem(http):
    proof = await approve(http)
    result = await http.post("poll", json=proof)
    assert result.status_code == 200, result.text
    return bearer(result.json()["device_token"])


async def active(http):
    return (await http.get("active", headers=http.owner)).json()


async def test_pairing_to_scoped_ticket_and_revoke(client):
    h = client
    assert await active(h) == {"active": False}
    scan, confirm, proof = await start(h)
    assert (await h.post("poll", json=proof)).json() == {"status": "pending"}
    assert (await h.post("approve", json=confirm, headers=h.owner)).status_code == 409
    info = (await h.post("inspect", json=scan, headers=h.owner)).json()
    assert info["agent_name"] == "小伴" and info["code"] == confirm["code"]
    assert 0 < info["expires_in"] <= 120
    assert (await h.post("inspect", json=scan, headers=h.owner)).status_code == 200
    assert (await h.post("poll", json=proof)).json() == {"status": "scanned"}
    assert (await h.post("approve", json=confirm, headers=h.owner)).json() == {"ok": True}
    assert (await h.post("approve", json=confirm, headers=h.owner)).status_code == 409
    assert (await h.post("inspect", json=scan, headers=h.owner)).status_code == 409
    assert (await h.post("deny", json=scan, headers=h.owner)).status_code == 409
    pending = await active(h)
    assert pending["pending_exchange"] and pending["active"]
    device = pending["device_id"]
    conv = "c" + h.uid
    assert not await pairing.desktop_session_active(h.uid, device, conv)

    result = (await h.post("poll", json=proof)).json()
    assert set(result) == {"status", "agent_name", "conversation_id", "device_token", "expires_in"}
    assert result["status"] == "approved" and result["conversation_id"] == conv
    assert 0 < result["expires_in"] <= 86400
    token = result["device_token"]
    assert re.fullmatch("[a-zA-Z0-9_-]{43}", token)
    assert token not in await h.redis.get(pairing._slot(h.uid))
    assert not (await active(h))["pending_exchange"]
    assert (await h.post("poll", json=proof)).status_code == 410
    assert (await h.get("active", headers=bearer(token))).status_code == 401
    assert await pairing.desktop_session_active(h.uid, device, conv, verify_owner=True)
    assert not await pairing.desktop_session_active(h.uid, device, "other")
    ticket = (await h.post("ticket", json={}, headers=bearer(token))).json()
    assert ticket["protocol"] == ws_auth.CHAT_PROTOCOL
    with pytest.raises(ws_auth.TicketInvalid):
        await ws_auth.consume_ticket(ticket["ticket"], conv)
    principal = await ws_auth.consume_ticket(ticket["ticket"], conv, endpoint="voice")
    assert principal.user_id == h.uid and principal.desktop_id == device and principal.role == "user"
    with pytest.raises(ws_auth.TicketInvalid):
        await ws_auth.consume_ticket(ticket["ticket"], conv, endpoint="voice")

    assert (await h.post("revoke", headers=h.other, json={"device_id": device})).status_code == 409
    assert (await h.post("revoke", headers=h.owner, json={"device_id": device})).status_code == 200
    assert not await pairing.desktop_session_active(h.uid, device, conv)
    assert (await h.post("ticket", headers=bearer(token))).status_code == 401
    assert await active(h) == {"active": False}


async def test_scan_requires_phone_and_correct_code_no_secret_echo(client):
    h = client
    scan, confirm, proof = await start(h)
    for headers in [{}, h.admin]:
        assert (await h.post("inspect", json=scan, headers=headers)).status_code in (401, 403)
    assert (await h.post("poll", json=scan)).status_code == 422
    assert (await h.post("ticket", headers=h.owner)).status_code == 401
    assert (await h.post("logout")).status_code == 401
    assert (await h.post("inspect", json=scan, headers=h.owner)).status_code == 200
    for action, body in [("inspect", scan), ("approve", confirm), ("deny", scan)]:
        assert (await h.post(action, json=body, headers=h.other)).status_code == 409
    assert (await h.post("approve", json={**confirm, "code": "000001" if confirm["code"] == "000000" else "000000"},
                         headers=h.owner)).status_code == 403
    for action in ["poll", "cancel"]:
        bad = {**scan, "poll_secret": "Q" * 43}
        assert (await h.post(action, json=bad)).status_code == 410
        malformed = await h.post(action, json={**scan, "poll_secret": proof["poll_secret"] + "!"})
        assert malformed.status_code == 422 and proof["poll_secret"] not in malformed.text
    assert (await h.post("deny", json=scan, headers=h.owner)).status_code == 200
    assert (await h.post("poll", json=proof)).json() == {"status": "denied"}
    assert (await h.post("cancel", json=proof)).status_code == 200
    assert (await h.post("poll", json=proof)).status_code == 410


async def test_pending_revoke_cancel_prior_approval_and_expiry(client):
    h = client
    first = await approve(h)
    second = await approve(h)
    assert (await h.post("poll", json=first)).status_code == 410
    assert (await h.post("cancel", json=first)).status_code == 200
    grant = await active(h)
    assert (await h.post("revoke", json={"device_id": grant["device_id"]}, headers=h.owner)).status_code == 200
    assert (await h.post("poll", json=second)).status_code == 410
    third = await approve(h)
    assert (await h.post("cancel", json=third)).status_code == 200
    assert await active(h) == {"active": False}
    scan, _, proof = await start(h)
    await h.redis.pexpire(pairing._pair(scan["session_id"]), 1)
    await asyncio.sleep(.02)
    assert (await h.post("inspect", json=scan, headers=h.owner)).status_code == 410
    assert (await h.post("poll", json=proof)).status_code == 410


async def test_replacement_forces_old_device_out_and_logout_is_scoped(client):
    h = client
    old = await redeem(h)
    old_device = (await active(h))["device_id"]
    new = await redeem(h)
    assert (await h.post("ticket", headers=old)).status_code == 401
    assert (await h.post("logout", headers=old)).status_code == 401
    assert (await h.post("revoke", headers=h.owner, json={"device_id": old_device})).status_code == 409
    assert (await h.post("ticket", headers=new)).status_code == 200
    assert (await h.post("logout", headers=new)).status_code == 200
    assert (await h.post("ticket", headers=new)).status_code == 401


async def test_simultaneous_scan_approval_and_single_redemption(client):
    h = client
    scan, confirm, proof = await start(h)
    inspected = await asyncio.gather(*(h.post("inspect", json=scan, headers=u) for u in [h.owner, h.other]))
    assert sorted(r.status_code for r in inspected) == [200, 409]
    owner = [h.owner, h.other][next(i for i, r in enumerate(inspected) if r.status_code == 200)]
    approved = await asyncio.gather(*(h.post("approve", json=confirm, headers=owner) for _ in range(5)))
    assert [r.status_code for r in approved].count(200) == 1
    results = await asyncio.gather(*(h.post("poll", json=proof) for _ in range(20)))
    assert [r.status_code for r in results].count(200) == 1
    assert all(r.status_code in {200, 409, 410} for r in results)


@pytest.mark.parametrize("sql", [
    "UPDATE users SET deletion_due_at=1", "UPDATE users SET role='admin'",
    "UPDATE users SET status='deleting'", "UPDATE conversations SET is_deleted=true",
    "UPDATE ai_agents SET user_id='foreign'", "UPDATE conversations SET workspace_id='wrong'",
    "UPDATE chat_workspaces SET status='archived'", "UPDATE ai_agents SET execution_generation='g-new'",
])
async def test_stale_roles_rebinding_deleted_or_archived_target(client, sql):
    h = client
    token = await redeem(h)
    grant = await active(h)
    h.sql.execute(sql)
    assert not await pairing.desktop_session_active(h.uid, grant["device_id"], "c"+h.uid, verify_owner=True)
    assert (await h.post("ticket", headers=token)).status_code == 401


async def test_cannot_switch_target_between_inspection_approval_and_poll(client):
    h = client
    scan, confirm, _ = await start(h)
    await h.post("inspect", json=scan, headers=h.owner)
    h.sql.execute("UPDATE ai_agents SET nickname='新名'")
    assert (await h.post("inspect", json=scan, headers=h.owner)).status_code == 409
    assert (await h.post("approve", json=confirm, headers=h.owner)).status_code == 409
    proof = await approve(h)
    h.sql.execute("DELETE FROM chat_workspaces")
    assert (await h.post("poll", json=proof)).status_code == 410
    assert await active(h) == {"active": False}
    scan, _, _ = await start(h)
    assert (await h.post("inspect", json=scan, headers=h.owner)).status_code == 404


async def test_ticket_checks_gates_and_throttles(client, monkeypatch):
    h = client
    token = await redeem(h)
    pairing.is_voice_call_enabled.return_value = False
    assert (await h.post("ticket", headers=token)).status_code == 403
    pairing.is_voice_call_enabled.return_value = True
    pairing.realname.chat_block_reason.return_value = "phone_required"
    assert (await h.post("ticket", headers=token)).status_code == 403
    pairing.realname.chat_block_reason.return_value = None
    pairing.chat_block.is_blocked.return_value = True
    assert (await h.post("ticket", headers=token)).status_code == 403
    pairing.chat_block.is_blocked.return_value = False
    for fault, code in [(ws_auth.TicketInvalid, 401), (ws_auth.TicketUnavailable, 503), (ws_auth.TicketRateLimited, 429)]:
        monkeypatch.setattr(ws_auth, "issue_ticket", AsyncMock(side_effect=fault))
        assert (await h.post("ticket", headers=token)).status_code == code
    for _ in range(11):
        await start(h)
    assert (await h.post("start")).status_code == 429


async def test_redis_unavailable_fails_closed(client, monkeypatch):
    h = client
    monkeypatch.setattr(api, "get_redis", AsyncMock(side_effect=ConnectionError("private data")))
    response = await h.post("start")
    assert response.status_code == 503 and "private data" not in response.text
    monkeypatch.setattr(pairing, "get_redis", AsyncMock(side_effect=ConnectionError("private data")))
    assert not await pairing.desktop_session_active(h.uid, "device", "conversation")


async def test_expired_phone_scan_and_reused_random_id_are_rejected(client, monkeypatch):
    from fastapi import HTTPException

    h = client
    service = pairing.Pairing(h.redis)
    with pytest.raises(HTTPException) as invalid:
        await api._phone({"sub": h.uid, "role": "user"})
    assert invalid.value.status_code == 401
    scan, confirm, _ = await start(h)
    sid = scan["session_id"]
    await service.inspect(sid, h.uid)
    with pytest.raises(HTTPException) as expired:
        await service.approve(sid, h.uid, confirm["code"], time.time() - 1)
    assert expired.value.status_code == 401
    # A random ID collision must never replace a valid scan.
    with monkeypatch.context() as m:
        m.setattr(pairing.secrets, "token_urlsafe", lambda _: sid)
        with pytest.raises(HTTPException) as collision:
            await service.start()
        assert collision.value.status_code == 503
    before = await service._read(sid, uid=h.uid)
    await service.deny(sid, h.uid)
    with pytest.raises(HTTPException) as changed:
        async with service._transition(sid, before):
            pytest.fail("stale write after denial")
    assert changed.value.status_code == 409
    await h.redis.delete(pairing._pair(sid))
    with pytest.raises(HTTPException) as gone:
        async with service._transition(sid, before):
            pytest.fail("stale write after expiry")
    assert gone.value.status_code == 410


async def test_mismatched_reverse_lookup_is_not_an_authorization(client):
    h = client
    token = await redeem(h)
    other = "A" * 43
    key = pairing._lookup(pairing._digest(other))
    try:
        await h.redis.set(key, h.uid, ex=30, nx=True)
        assert (await h.post("ticket", headers=bearer(other))).status_code == 401
        await h.redis.delete(pairing._slot(h.uid))
        assert (await h.post("ticket", headers=token)).status_code == 401
    finally:
        await h.redis.delete(key)


async def test_revoke_racing_with_exchange_rechecks_same_device(client, monkeypatch):
    from redis.asyncio.client import Pipeline

    h = client
    proof = await approve(h)
    device = (await active(h))["device_id"]
    orig = Pipeline.execute
    exchanges = []

    async def exchange_before_delete(pipe, *args, **kwargs):
        if not exchanges:
            exchanges.append(None)
            result = await h.post("poll", json=proof)
            assert result.status_code == 200
            exchanges[0] = result.json()["device_token"]
        return await orig(pipe, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "execute", exchange_before_delete)
    assert (await h.post("revoke", headers=h.owner, json={"device_id": device})).status_code == 200
    assert (await h.post("ticket", headers=bearer(exchanges[0]))).status_code == 401
    proof = await approve(h)
    device = (await active(h))["device_id"]
    monkeypatch.setattr(Pipeline, "execute", AsyncMock(side_effect=WatchError()))
    assert (await h.post("revoke", headers=h.owner, json={"device_id": device})).status_code == 409
    assert (await h.post("poll", json=proof)).status_code == 409
