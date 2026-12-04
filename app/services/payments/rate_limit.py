"""下单限流：固定窗口计数，计数与过期时间在 Redis 里原子完成。"""

from __future__ import annotations

from typing import Any

# INCR 后只要 key 没有 TTL 就补上：先 SET NX 再 INCR、或 INCR 后单独 EXPIRE
# 都可能在两步之间失败或过期，留下一个永不过期的计数，用户就被永久 429。
_INCR_WITH_TTL = """
local count = redis.call('INCR', KEYS[1])
if redis.call('TTL', KEYS[1]) < 0 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return count
"""


async def incr_window(redis: Any, key: str, *, seconds: int) -> int:
    return int(await redis.eval(_INCR_WITH_TTL, 1, key, seconds))
