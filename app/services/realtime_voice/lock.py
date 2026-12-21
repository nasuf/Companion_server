"""One live voice call per conversation, shared across workers."""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager

from app.redis_client import get_redis

logger = logging.getLogger(__name__)
_LOCK_TTL_SECONDS = 30

_REFRESH = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('expire', KEYS[1], ARGV[2])
end
return 0
"""

_RELEASE = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('del', KEYS[1])
end
return 0
"""


def _key(conversation_id: str) -> str:
    return "voice:live:" + conversation_id


async def acquire_call(conversation_id: str) -> str | None:
    token = uuid.uuid4().hex
    redis = await get_redis()
    created = await redis.set(_key(conversation_id), token, nx=True, ex=_LOCK_TTL_SECONDS)
    return token if created else None


async def refresh_call(conversation_id: str, token: str) -> bool:
    redis = await get_redis()
    refreshed = await redis.eval(_REFRESH, 1, _key(conversation_id), token, _LOCK_TTL_SECONDS)
    return bool(refreshed)


async def release_call(conversation_id: str, token: str) -> None:
    redis = await get_redis()
    await redis.eval(_RELEASE, 1, _key(conversation_id), token)

# Recheck the lease before publishing a drain marker. A late close cannot
# block (or clear) the marker of the next call on another worker.
_DRAIN = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  redis.call('psetex', KEYS[2], 2200, ARGV[1])
  return 1
end
return 0
"""


@asynccontextmanager
async def draining(conversation_id: str, token: str):
    key = _key(conversation_id)
    marker = key + ":drain"
    marked = False
    try:
        async with asyncio.timeout(.08):
            redis = await get_redis()
            marked = bool(await redis.eval(_DRAIN, 2, key, marker, token))
    except Exception:  # noqa: BLE001 - always drain locally even without coordination
        logger.warning("[realtime-voice] drain signal unavailable")
    try:
        yield
    finally:
        if marked:
            try:
                async with asyncio.timeout(.08):
                    await redis.eval(_RELEASE, 1, marker, token)
            except Exception:  # noqa: BLE001 - bounded by the marker's TTL
                logger.warning("[realtime-voice] drain signal cleanup deferred to TTL")


async def wait_for_transcripts(conversation_id: str) -> str:
    """Only wait across an active call boundary, never for memory extraction."""
    key = _key(conversation_id)
    try:
        async with asyncio.timeout(.08):
            redis = await get_redis()
            live, pending = await redis.mget(key, key + ":drain")
        if not live and not pending:
            return "idle"
        async with asyncio.timeout(1.85):
            if not pending:
                # A text message and the disconnect can land on different
                # workers in either order. Give the closer one scheduling turn.
                await asyncio.sleep(.045)
                pending = await redis.get(key + ":drain")
                if not pending:
                    return "active"
            while await redis.get(key + ":drain") == pending:
                await asyncio.sleep(.025)
            return "drained"
    except TimeoutError:
        return "timeout"
    except Exception:  # noqa: BLE001 - normal SQL history is still available
        return "unavailable"
