"""Mandatory single-use WebSocket credentials shared across workers."""

import hashlib
import json
import math
import re
import secrets
import time
from dataclasses import dataclass
from typing import Literal

from app.config import settings
from app.redis_client import get_redis

CHAT_PROTOCOL = "companion.chat.v1"
TICKET_PROTOCOL_PREFIX = "companion.ticket."
TICKET_TTL_SECONDS = 60
_TICKET_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}\Z")
_DEVICE_PATTERN = re.compile(r"[A-Za-z0-9_-]{32}\Z")
_RATE_LIMIT = """
local n = redis.call('INCR', KEYS[1])
if n == 1 then redis.call('EXPIRE', KEYS[1], 60) end
return n
"""


class TicketInvalid(Exception):
    pass


class TicketUnavailable(Exception):
    pass


class TicketRateLimited(Exception):
    pass


@dataclass(frozen=True)
class SocketPrincipal:
    user_id: str
    role: str
    expires_at: float
    desktop_id: str | None = None


def _key(ticket: str, *, desktop: bool = False) -> str:
    # Older workers and the text/admin sockets can only see ordinary tickets.
    prefix = "ws:desktop-voice:" if desktop else "ws:ticket:"
    return prefix + hashlib.sha256(ticket.encode()).hexdigest()


def _claims(payload: dict) -> SocketPrincipal:
    sub, role, exp = payload.get("sub"), payload.get("role"), payload.get("exp")
    if (not isinstance(sub, str) or not sub or not isinstance(role, str) or role not in {"user", "admin"}
            or not isinstance(exp, (int, float)) or isinstance(exp, bool)
            or not math.isfinite(exp) or exp <= time.time()):
        raise TicketInvalid()
    return SocketPrincipal(sub, role, float(exp))


async def issue_ticket(conversation_id: str, payload: dict, *, desktop_id: str | None = None) -> dict:
    principal = _claims(payload)
    if desktop_id is not None and (
        principal.role != "user" or not isinstance(desktop_id, str) or not _DEVICE_PATTERN.fullmatch(desktop_id)
    ):
        raise TicketInvalid()
    now = time.time()
    expires_at = min(now + TICKET_TTL_SECONDS, principal.expires_at)
    ticket = secrets.token_urlsafe(32)
    claims = {"conversation_id": conversation_id, "sub": principal.user_id,
              "role": principal.role, "exp": principal.expires_at, "ticket_exp": expires_at}
    if desktop_id is not None:
        claims["desktop_id"] = desktop_id
    value = json.dumps(claims)
    try:
        redis = await get_redis()
        rate_key = "ws:ticket-rate:" + hashlib.sha256(principal.user_id.encode()).hexdigest()
        if await redis.eval(_RATE_LIMIT, 1, rate_key) > 60:
            raise TicketRateLimited()
        key = _key(ticket, desktop=desktop_id is not None)
        if not await redis.set(key, value, ex=max(1, math.ceil(expires_at-now)), nx=True):
            raise TicketUnavailable()
    except (TicketRateLimited, TicketUnavailable):
        raise
    except Exception:
        raise TicketUnavailable() from None
    return {"ticket": ticket, "expires_in": max(1, math.ceil(expires_at-now)),
            "protocol": CHAT_PROTOCOL}


async def consume_ticket(
    ticket: str, conversation_id: str, endpoint: Literal["chat", "voice"] = "chat",
) -> SocketPrincipal:
    if not isinstance(ticket, str) or not _TICKET_PATTERN.fullmatch(ticket):
        raise TicketInvalid()
    try:
        redis = await get_redis()
        value = await redis.getdel(_key(ticket))  # Single atomic operation across workers.
        desktop = value is None and endpoint == "voice"
        if desktop:
            value = await redis.getdel(_key(ticket, desktop=True))
    except Exception:
        raise TicketUnavailable() from None
    try:
        data = json.loads(value) if value else None
        if (not isinstance(data, dict) or data.get("conversation_id") != conversation_id
                or not isinstance(data.get("ticket_exp"), (int, float))
                or not math.isfinite(data["ticket_exp"]) or data["ticket_exp"] <= time.time()):
            raise TicketInvalid()
        principal = _claims(data)
        if desktop:
            device = data.get("desktop_id")
            if principal.role != "user" or not isinstance(device, str) or not _DEVICE_PATTERN.fullmatch(device):
                raise TicketInvalid()
            return SocketPrincipal(principal.user_id, principal.role, principal.expires_at, device)
        if "desktop_id" in data:
            raise TicketInvalid()
        return principal
    except (ValueError, TypeError, KeyError):
        raise TicketInvalid() from None


def offered_ticket(protocols: list[str]) -> str:
    credentials = [p[len(TICKET_PROTOCOL_PREFIX):] for p in protocols
                   if p.startswith(TICKET_PROTOCOL_PREFIX)]
    if len(credentials) != 1 or CHAT_PROTOCOL not in protocols:
        raise TicketInvalid()
    return credentials[0]


def origin_allowed(origin: str | None) -> bool:
    # Native clients omit Origin. Origin is an extra browser check, never identity.
    if origin is None:
        return True
    allowed = {x.rstrip("/") for x in settings.cors_origins()}
    allowed.update(x.strip().rstrip("/") for x in settings.ws_allowed_origins.split(",") if x.strip())
    return origin.rstrip("/") in allowed or ("*" in allowed and not settings.is_production())
