"""Ephemeral, voice-only desktop pairing. The QR never contains a bearer credential.

Only phone approval replaces a user's slot. The desktop can redeem that approval
once, and cannot restore it after revocation or a subsequent approval.
"""
from __future__ import annotations

import hashlib
import json
import math
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import HTTPException
from redis.asyncio import Redis
from redis.exceptions import WatchError

from app.db import db
from app.redis_client import get_redis
from app.services.agent_avatars import FEMALE_AVATAR_KEYS, MALE_AVATAR_KEYS
from app.services.authenticity import chat_block
from app.services.identity import realname
from app.services.realtime_voice.feature_gate import is_voice_call_enabled
from app.services.runtime import ws_auth

_DEVICES = {"mac": "伴生桌面 · Mac", "windows": "伴生桌面 · Windows"}
# Keep the non-contiguous artwork numbers, including F22 and M25–M27.
_AVATARS = {key: prefix + key[-2:] for prefix, keys in (
    ("F", FEMALE_AVATAR_KEYS), ("M", MALE_AVATAR_KEYS)
) for key in keys}
PAIR_SECONDS = 120
DEVICE_SECONDS = 24 * 3600
# Existing trials keep this key as a restriction on ordinary desktop accounts.
# Its value must never grant access after an administrator is demoted.
PILOT_KEY = "desktop:voice:pilot:v1"
_RATE = """
local n = redis.call('INCR', KEYS[1])
if n == 1 then redis.call('EXPIRE', KEYS[1], 60) end
return n
"""

# One consistent snapshot, including every ownership edge. Bind lifecycle
# generations so that archive -> restore cannot resurrect an old permission.
_TARGET = """
SELECT c.id AS conversation_id, a.id AS agent_id, w.id AS workspace_id, u.role AS owner_role,
       u.execution_generation AS user_generation, a.execution_generation AS agent_generation,
       w.execution_generation AS workspace_generation, c.execution_generation AS conversation_generation,
       COALESCE(NULLIF(TRIM(a.nickname),''), NULLIF(TRIM(a.name),''), '伴生') AS agent_name,
       a.avatar_key
FROM users u
JOIN chat_workspaces w ON w.user_id=u.id AND w.status='active' AND w.archived_at IS NULL
JOIN ai_agents a ON a.id=w.agent_id AND a.user_id=u.id AND a.status='active' AND a.archived_at IS NULL
JOIN conversations c ON c.workspace_id=w.id AND c.user_id=u.id AND c.agent_id=a.id
    AND c.is_deleted=false AND c.archived_at IS NULL
WHERE u.id=$1 AND u.role IN ('user', 'admin') AND u.status='active' AND u.archived_at IS NULL
    AND u.deletion_due_at IS NULL AND u.deletion_requested_at IS NULL
    AND ($2::text IS NULL OR c.id=$2)
ORDER BY w.created_at DESC, c.updated_at DESC, c.id
LIMIT 1
"""


async def _load_target(user_id: str, conversation_id: str | None) -> tuple[dict | None, str | None]:
    rows = await db.query_raw(_TARGET, user_id, conversation_id)
    if not rows:
        return None, None
    row = dict(rows[0])
    row["agent_name"] = row["agent_name"][:80]
    # Appearance is read live during exchange and never saved into the Redis
    # ownership snapshot. Existing signed-in grants survive this upgrade.
    avatar_key = row.pop("avatar_key", None)
    return row, _AVATARS.get(avatar_key)


async def _target(user_id: str, conversation_id: str | None = None) -> dict | None:
    target, _ = await _load_target(user_id, conversation_id)
    return target


async def admin_voice_target(uid: str, conversation_id: str) -> dict | None:
    """Bind a phone call to the same live account/workspace tuple as desktop."""
    target = await _target(uid, conversation_id)
    if not target or target["owner_role"] != "admin":
        return None
    # Only the identity and lifecycle generations participate in revocation.
    target.pop("agent_name", None)
    return target


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


async def desktop_allowed(client: Redis, uid: str, role: str) -> bool:
    # role comes from the current SQL target or the authenticated phone's
    # require_user dependency. Live administrative grants recheck SQL below.
    pilot = await client.get(PILOT_KEY)
    return bool(uid) and (
        role == "admin" or (role == "user" and pilot is None and await is_voice_call_enabled())
    )


async def _require_access(client: Redis, uid: str, role: str) -> None:
    if not await desktop_allowed(client, uid, role):
        raise HTTPException(403, "桌面语音暂未向此账号开放")


def _pair(session_id: str) -> str:
    return "desktop:qr:" + _digest(session_id)


def _slot(user_id: str) -> str:
    return "desktop:active:" + _digest(user_id)


def _lookup(token_hash: str) -> str:
    return "desktop:token:" + token_hash


def _remaining(record: dict) -> int:
    return max(0, math.ceil(record["exp"] - time.time()))


def _stale() -> HTTPException:
    return HTTPException(410, "二维码已失效，请刷新")


def _changed() -> HTTPException:
    return HTTPException(409, "授权状态或角色已变更，请刷新")


def _unauthorized() -> HTTPException:
    return HTTPException(401, "授权已失效，请重新扫码")


async def _verified_appearance(uid: str, target: dict) -> dict | None:
    current, avatar = await _load_target(uid, target["conversation_id"])
    # Renaming the same character during an active session is harmless.
    if current is None or (current | {"agent_name": target["agent_name"]}) != target:
        return None
    # UI hint only. Voice tickets below always carry the ordinary user role.
    return {"avatar_code": avatar, "is_admin": current["owner_role"] == "admin",
            "agent_name": current["agent_name"], "conversation_id": current["conversation_id"]}


async def _valid_owner(uid: str, target: dict) -> bool:
    return await _verified_appearance(uid, target) is not None


async def desktop_session_active(user_id: str, desktop_id: str, conversation_id: str,
                                 *, verify_owner: bool = False) -> bool:
    """Check revocation on every refresh. Optionally recheck SQL at a lower rate."""
    try:
        client = await get_redis()
        raw = await client.get(_slot(user_id))
        if not raw:
            return False
        grant = json.loads(raw)
        return bool(grant.get("token_hash") and grant["device_id"] == desktop_id
                    and grant["target"]["conversation_id"] == conversation_id and _remaining(grant)
                    and await desktop_allowed(client, user_id, grant["target"]["owner_role"])
                    and ((not verify_owner and grant["target"]["owner_role"] != "admin")
                         or await _valid_owner(user_id, grant["target"])))
    except Exception:  # noqa: BLE001 - a failed authorization check must stop the active stream
        return False


class Pairing:
    def __init__(self, client: Redis):
        self.redis = client

    async def limit(self, action: str, subject: str, per_minute: int) -> None:
        key = f"desktop:rate:{action}:" + _digest(subject)
        if await self.redis.eval(_RATE, 1, key) > per_minute:
            raise HTTPException(429, "操作过于频繁，请稍后重试", headers={"Retry-After": "60"})

    async def start(self, platform: str = "mac") -> dict:
        sid = secrets.token_urlsafe(24)
        secret = secrets.token_urlsafe(32)
        code = f"{secrets.randbelow(1_000_000):06d}"
        pair = {"proof": _digest(secret), "code": code, "status": "pending", "platform": platform,
                "exp": time.time() + PAIR_SECONDS}
        if not await self.redis.set(_pair(sid), json.dumps(pair), ex=PAIR_SECONDS, nx=True):
            raise HTTPException(503, "请重新获取二维码")
        return {"session_id": sid, "poll_secret": secret, "code": code, "expires_in": PAIR_SECONDS}

    async def _read(self, sid: str, *, secret: str | None = None, uid: str | None = None) -> dict:
        raw = await self.redis.get(_pair(sid))
        if raw is None:
            raise _stale()
        pair = json.loads(raw)
        if not _remaining(pair) or (
            secret is not None and not secrets.compare_digest(pair["proof"], _digest(secret))
        ):
            raise _stale()
        if uid is not None and pair.get("uid", uid) != uid:
            raise _changed()
        return pair

    @asynccontextmanager
    async def _transition(self, sid: str, pair: dict, uid: str | None = None):
        """CAS after any SQL/permission checks. No network I/O inside MULTI."""
        key = _pair(sid)
        try:
            async with self.redis.pipeline() as tx:
                await tx.watch(key, *([_slot(uid)] if uid else []))
                raw = await tx.get(key)
                if raw is None or not _remaining(pair):
                    raise _stale()
                if json.loads(raw) != pair:
                    raise _changed()
                grant = await tx.get(_slot(uid)) if uid else None
                tx.multi()
                yield tx, json.loads(grant) if grant else None
                await tx.execute()
        except WatchError:
            raise _changed() from None

    async def inspect(self, sid: str, uid: str) -> dict:
        pair = await self._read(sid, uid=uid)
        if pair["status"] not in ("pending", "scanned"):
            raise _changed()
        target = await _target(uid)
        if not target:
            raise HTTPException(404, "请先在伴生 App 中创建有效角色")
        await _require_access(self.redis, uid, target["owner_role"])
        if pair["status"] == "pending":
            async with self._transition(sid, pair) as (tx, _):
                tx.set(_pair(sid), json.dumps(dict(pair, uid=uid, target=target, status="scanned")),
                       keepttl=True)
        elif target != pair["target"]:
            raise _changed()
        return {"device_name": _DEVICES[pair.get("platform", "mac")], "agent_name": target["agent_name"],
                "code": pair["code"], "expires_in": _remaining(pair)}

    async def approve(self, sid: str, uid: str, code: str, expires: float) -> None:
        pair = await self._read(sid, uid=uid)
        if pair["status"] != "scanned":
            raise _changed()
        if not secrets.compare_digest(code, pair["code"]):
            raise HTTPException(403, "核对码不匹配")
        if await _target(uid) != pair["target"]:
            raise _changed()
        await _require_access(self.redis, uid, pair["target"]["owner_role"])
        until = min(expires, time.time() + DEVICE_SECONDS)
        if until <= time.time():
            raise _unauthorized()
        device_id = secrets.token_urlsafe(24)
        grant = {"device_id": device_id, "target": pair["target"], "exp": min(until, pair["exp"]),
                 "platform": pair.get("platform", "mac")}
        async with self._transition(sid, pair, uid) as (tx, previous):
            if previous and previous.get("token_hash"):
                tx.delete(_lookup(previous["token_hash"]))
            tx.set(_slot(uid), json.dumps(grant), pxat=int(grant["exp"] * 1000))
            tx.set(_pair(sid), json.dumps(dict(pair, status="approved", device_id=device_id,
                                               device_exp=until)), keepttl=True)

    async def deny(self, sid: str, uid: str) -> None:
        pair = await self._read(sid, uid=uid)
        if pair["status"] != "scanned":
            raise _changed()
        async with self._transition(sid, pair) as (tx, _):
            tx.set(_pair(sid), json.dumps(dict(pair, status="denied")), keepttl=True)

    async def cancel(self, sid: str, secret: str) -> None:
        pair = await self._read(sid, secret=secret)
        uid = pair.get("uid") if pair["status"] == "approved" else None
        async with self._transition(sid, pair, uid) as (tx, grant):
            if uid and grant and grant["device_id"] == pair["device_id"]:
                tx.delete(_slot(uid))
            tx.delete(_pair(sid))

    async def poll(self, sid: str, secret: str) -> dict:
        pair = await self._read(sid, secret=secret)
        if pair["status"] != "approved":
            return {"status": pair["status"]}
        uid, target = pair["uid"], pair["target"]
        appearance = await _verified_appearance(uid, target)
        if appearance is None:
            raise _stale()
        await _require_access(self.redis, uid, target["owner_role"])
        token = secrets.token_urlsafe(32)
        token_hash = _digest(token)
        async with self._transition(sid, pair, uid) as (tx, grant):
            if not grant or grant["device_id"] != pair["device_id"] or not _remaining(grant):
                raise _stale()
            grant.update(token_hash=token_hash, exp=pair["device_exp"])
            deadline_ms = int(grant["exp"] * 1000)
            tx.set(_slot(uid), json.dumps(grant), pxat=deadline_ms)
            tx.set(_lookup(token_hash), uid, pxat=deadline_ms)
            tx.delete(_pair(sid))
        return {"status": "approved", "device_token": token, "expires_in": _remaining(grant), **appearance}

    async def active(self, uid: str) -> dict:
        raw = await self.redis.get(_slot(uid))
        if raw is None:
            return {"active": False}
        grant = json.loads(raw)
        if not _remaining(grant) or not await _valid_owner(uid, grant["target"]):
            return {"active": False}
        return {"active": True, "device_id": grant["device_id"],
                "device_name": _DEVICES[grant.get("platform", "mac")],
                "pending_exchange": not grant.get("token_hash"), "expires_in": _remaining(grant),
                "agent_name": grant["target"]["agent_name"]}

    async def revoke(self, uid: str, device_id: str) -> None:
        key = _slot(uid)
        # Redemption can change this same grant exactly once. Retry that race
        # without ever revoking a newer device the user hasn't seen.
        for _ in range(2):
            try:
                async with self.redis.pipeline() as tx:
                    await tx.watch(key)
                    raw = await tx.get(key)
                    grant = json.loads(raw) if raw else None
                    if not grant or not secrets.compare_digest(grant["device_id"], device_id):
                        raise _changed()
                    tx.multi()
                    tx.delete(key)
                    if grant.get("token_hash"):
                        tx.delete(_lookup(grant["token_hash"]))
                    await tx.execute()
                    return
            except WatchError:
                continue
        raise _changed()

    async def _resolve(self, token: str) -> tuple[str, dict]:
        digest = _digest(token)
        uid = await self.redis.get(_lookup(digest))
        if not isinstance(uid, str) or not uid:
            raise _unauthorized()
        raw = await self.redis.get(_slot(uid))
        if not raw:
            raise _unauthorized()
        grant = json.loads(raw)
        if not secrets.compare_digest(grant.get("token_hash", ""), digest) or not _remaining(grant):
            raise _unauthorized()
        return uid, grant

    async def logout(self, token: str) -> None:
        uid, grant = await self._resolve(token)
        await self.revoke(uid, grant["device_id"])

    async def _verified_grant(self, token: str) -> tuple[str, dict, dict]:
        uid, grant = await self._resolve(token)
        appearance = await _verified_appearance(uid, grant["target"])
        if appearance is None:
            raise _unauthorized()
        await _require_access(self.redis, uid, grant["target"]["owner_role"])
        return uid, grant, appearance

    async def status(self, token: str) -> dict:
        """Read the device's own display state without issuing tickets or renewing the grant."""
        _, _, appearance = await self._verified_grant(token)
        # Revocation or a new phone approval may have won during the SQL read.
        await self._resolve(token)
        return appearance

    async def ticket(self, token: str) -> dict:
        uid, grant, _ = await self._verified_grant(token)
        # Resolve the owner's actual verification policy from SQL. A desktop
        # ticket itself always has ordinary, non-administrative permissions.
        if await realname.chat_block_reason(uid) or await chat_block.is_blocked(uid, role="user"):
            raise HTTPException(403, "该账号暂时不能使用语音通话")
        payload = {"sub": uid, "role": "user", "exp": grant["exp"]}
        try:
            return await ws_auth.issue_ticket(grant["target"]["conversation_id"], payload,
                                              desktop_id=grant["device_id"])
        except ws_auth.TicketInvalid:
            raise _unauthorized() from None
        except ws_auth.TicketRateLimited:
            raise HTTPException(429, "连接过于频繁，请稍后重试", headers={"Retry-After": "60"}) from None
        except ws_auth.TicketUnavailable:
            raise HTTPException(503, "无法获取语音票据，请稍后重试") from None
