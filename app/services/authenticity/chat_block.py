"""阻止疑似 AI 代聊用户使用聊天（省 token）。

由后台「用户管理」手动封禁 / 解除。拦截发生在排队和调模型之前，被拦的请求
不产生回复、不花 token。读库失败时按「不拦」处理：宁可漏拦一次，也不要把
正常用户挡在外面。管理员账户不拦（后台真机走查用）。
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _db():
    # 每次调用时取当前 db: 测试用 monkeypatch 替换 app.db.db 时, 这里也跟着换
    from app.db import db

    return db


class ChatBlocked(Exception):
    """该用户被禁止聊天。"""

    def __init__(self, row: dict):
        self.row = row
        super().__init__("ai_relay_blocked")


async def get_block(user_id: str) -> dict | None:
    rows = await _db().query_raw(
        "SELECT user_id, reason, source, note, probability, created_by, created_at "
        "FROM user_chat_block WHERE user_id=$1",
        user_id,
    )
    return rows[0] if rows else None


async def is_blocked(user_id: str, *, role: str | None = None) -> bool:
    if role == "admin":
        return False
    try:
        return await get_block(user_id) is not None
    except Exception:  # 读库失败: 不拦, 让请求照常走
        logger.exception("user chat block read failed for %s", user_id)
        return False


async def require_not_blocked(user_id: str, *, role: str | None = None) -> None:
    if role == "admin":
        return
    try:
        row = await get_block(user_id)
    except Exception:
        logger.exception("user chat block read failed for %s", user_id)
        return
    if row is not None:
        raise ChatBlocked(row)


async def block(user_id: str, *, source: str, note: str | None,
                probability: float | None, created_by: str | None) -> dict:
    if not await _db().query_raw("SELECT 1 FROM users WHERE id=$1", user_id):
        raise LookupError("user_not_found")
    await _db().execute_raw(
        """INSERT INTO user_chat_block (user_id, reason, source, note, probability, created_by)
           VALUES ($1, 'ai_relay', $2, $3, $4, $5)
           ON CONFLICT (user_id) DO UPDATE
           SET reason='ai_relay', source=$2, note=$3, probability=$4, created_by=$5, created_at=now()""",
        user_id, source, note, probability, created_by,
    )
    return await get_block(user_id)


async def unblock(user_id: str) -> bool:
    deleted = await _db().execute_raw("DELETE FROM user_chat_block WHERE user_id=$1", user_id)
    return int(deleted or 0) > 0


async def list_blocks() -> list[dict]:
    return await _db().query_raw(
        "SELECT user_id, reason, source, note, probability, created_by, created_at "
        "FROM user_chat_block ORDER BY created_at DESC"
    )
