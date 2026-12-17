"""AI 代聊封禁：写库、拦截判定、管理接口走真实 SQL（隔离 PostgreSQL）。

封禁表是新增的 user_chat_block；拦截发生在排队和调模型之前。
"""
import pytest

from app.services.authenticity import chat_block
from tests.test_memory_evidence_postgres import origins  # noqa: F401


async def _cleanup(db, users):
    await db.execute_raw("DELETE FROM user_chat_block WHERE user_id=ANY($1::text[])", users)


@pytest.mark.asyncio
async def test_block_is_blocked_and_unblock_round_trip(origins, monkeypatch):
    db, uid, *_rest, users, _agents, _spaces, _convs = origins
    monkeypatch.setattr("app.db.db", db)
    try:
        assert await chat_block.get_block(uid) is None
        assert await chat_block.is_blocked(uid) is False

        row = await chat_block.block(uid, source="manual", note="疑似代聊",
                                     probability=0.97, created_by="admin-1")
        assert row["user_id"] == uid and row["reason"] == "ai_relay" and row["source"] == "manual"
        assert await chat_block.is_blocked(uid) is True
        assert (await chat_block.get_block(uid))["note"] == "疑似代聊"

        # 管理员不拦（后台真机走查）
        assert await chat_block.is_blocked(uid, role="admin") is False

        assert await chat_block.unblock(uid) is True
        assert await chat_block.is_blocked(uid) is False
        assert await chat_block.unblock(uid) is False  # 已解除, 再删没有行
    finally:
        await _cleanup(db, users)


@pytest.mark.asyncio
async def test_block_unknown_user_raises(origins, monkeypatch):
    db, uid, *_rest, users, _a, _s, _c = origins
    monkeypatch.setattr("app.db.db", db)
    try:
        with pytest.raises(LookupError):
            await chat_block.block("no-such-user-id", source="manual", note=None,
                                   probability=None, created_by=None)
    finally:
        await _cleanup(db, users)


@pytest.mark.asyncio
async def test_read_failure_lets_chat_through(origins, monkeypatch):
    db, uid, *_ = origins
    monkeypatch.setattr("app.db.db", db)

    async def down(*args, **kwargs):
        raise ConnectionError("db down")

    monkeypatch.setattr(chat_block, "get_block", down)
    # 读库失败: 不拦, 请求照常走
    assert await chat_block.is_blocked(uid) is False
    await chat_block.require_not_blocked(uid)  # 不抛


@pytest.mark.asyncio
async def test_require_not_blocked_raises_with_row(origins, monkeypatch):
    db, uid, *_rest, users, _a, _s, _c = origins
    monkeypatch.setattr("app.db.db", db)
    try:
        await chat_block.block(uid, source="manual", note=None, probability=0.9, created_by=None)
        with pytest.raises(chat_block.ChatBlocked) as caught:
            await chat_block.require_not_blocked(uid)
        assert caught.value.row["user_id"] == uid
    finally:
        await _cleanup(db, users)
