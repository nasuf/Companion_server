"""AI 代聊封禁：写库、拦截判定、管理接口走真实 SQL（隔离 PostgreSQL）。

封禁表是新增的 user_chat_block；拦截发生在排队和调模型之前。
"""
import httpx
import pytest
from fastapi import FastAPI
from uuid import uuid4

from app.services.authenticity import chat_block
from tests.test_memory_evidence_postgres import origins  # noqa: F401


def _admin_app():
    from app.api.admin import authenticity
    from app.api.jwt_auth import require_admin_jwt

    app = FastAPI()
    app.include_router(authenticity.router)
    app.dependency_overrides[require_admin_jwt] = lambda: {"role": "admin", "sub": "admin-1"}
    return app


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


@pytest.mark.asyncio
async def test_admin_chat_block_endpoints(origins, monkeypatch):
    db, uid, *_rest, users, _a, _s, _c = origins
    monkeypatch.setattr("app.db.db", db)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_admin_app()), base_url="http://t") as client:
            # 未封禁: DELETE 404, 列表里没有该用户
            assert (await client.delete(f"/admin-api/users/{uid}/chat-block")).status_code == 404

            # 封禁: PUT 返回行, created_by 来自 admin JWT 的 sub
            put = await client.put(f"/admin-api/users/{uid}/chat-block",
                                   json={"note": "疑似代聊", "probability": 0.97})
            assert put.status_code == 200
            body = put.json()
            assert body["user_id"] == uid and body["source"] == "manual"
            assert body["note"] == "疑似代聊" and body["created_by"] == "admin-1"

            # 列表里出现
            listed = (await client.get("/admin-api/users/chat-block")).json()
            assert uid in [item["user_id"] for item in listed["items"]]

            # 未知用户: PUT 404
            assert (await client.put(f"/admin-api/users/{uuid4().hex}/chat-block",
                                     json={"note": None, "probability": None})).status_code == 404

            # 解除: DELETE 200, 再解除 404
            assert (await client.delete(f"/admin-api/users/{uid}/chat-block")).status_code == 200
            assert (await client.delete(f"/admin-api/users/{uid}/chat-block")).status_code == 404
    finally:
        await _cleanup(db, users)


@pytest.mark.asyncio
async def test_admin_detail_reports_chat_block(origins, monkeypatch):
    from app.api.admin import authenticity

    db, uid, *_rest, users, _a, _s, _c = origins
    monkeypatch.setattr("app.db.db", db)
    # 该接口的 db 是模块级顶层绑定, 需一并替换; chat_block/scoring 走函数内 _db() 会跟随 app.db.db
    monkeypatch.setattr(authenticity, "db", db)
    try:
        await chat_block.block(uid, source="manual", note="同行测试", probability=0.9, created_by="admin-1")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_admin_app()), base_url="http://t") as client:
            detail = (await client.get(f"/admin-api/users/{uid}/authenticity")).json()
        assert detail["chat_block"]["user_id"] == uid
        assert detail["chat_block"]["note"] == "同行测试"
    finally:
        await _cleanup(db, users)
