from unittest.mock import AsyncMock

import pytest

from app.services.payments import admin_alerts


def test_amount_and_product_text():
    assert admin_alerts.fen_text(990) == "9.9元"
    assert admin_alerts.fen_text(6900) == "69元"
    assert admin_alerts.fen_text(100) == "1元"
    assert admin_alerts.apple_price_text(9900, "CNY") == "9.9元"
    assert admin_alerts.apple_price_text(8000, "CNY", 2) == "16元"
    assert admin_alerts.apple_price_text(1990, "usd") == "1.99 USD"
    assert admin_alerts.apple_price_text(None, "CNY") == "金额未知"
    assert admin_alerts.apple_product_title("com.bansheng.vip.year") == "年卡"
    assert admin_alerts.apple_product_title("com.bansheng.ticket.80") == "80 钞票"
    assert admin_alerts.apple_product_title("com.bansheng.vip.monthly.auto") == "连续包月"
    assert admin_alerts.apple_product_title("com.other.x") == "com.other.x"


@pytest.mark.asyncio
async def test_every_active_admin_gets_one_deduplicated_alert(monkeypatch):
    query = AsyncMock(side_effect=[
        [{"username": "u1", "displayName": "小明"}],
        [{"id": "admin-a"}, {"id": "admin-b"}],
    ])
    monkeypatch.setattr(admin_alerts.db, "query_raw", query)
    enqueue = AsyncMock(return_value="event")
    monkeypatch.setattr(admin_alerts, "enqueue_notification", enqueue)
    dispatch = AsyncMock(return_value=2)
    import app.services.notifications.dispatcher as dispatcher
    monkeypatch.setattr(dispatcher, "dispatch_due_notifications", dispatch)

    await admin_alerts.notify_payment_succeeded(
        provider="alipay", order_id="BS1", user_id="user-1",
        amount_text="69元", product_title="年卡",
    )

    assert [c.kwargs["user_id"] for c in enqueue.await_args_list] == ["admin-a", "admin-b"]
    call = enqueue.await_args_list[0].kwargs
    assert call["type"] == "admin_payment_succeeded"
    assert call["title"] == "支付宝收款"
    assert call["body"] == "用户小明付费69元，购买了年卡"
    assert call["dedupe_key"] == "alipay:BS1"
    assert call["payload"]["user_id"] == "user-1"
    assert call["dispatch_now"] is False
    dispatch.assert_awaited_once_with(limit=50, event_type="admin_payment_succeeded")


@pytest.mark.asyncio
async def test_failure_never_raises_into_settlement(monkeypatch):
    monkeypatch.setattr(admin_alerts.db, "query_raw", AsyncMock(side_effect=RuntimeError("db down")))
    await admin_alerts.notify_payment_succeeded(
        provider="wechat", order_id="BS2", user_id="user-2",
        amount_text="9.9元", product_title="月卡",
    )


@pytest.mark.asyncio
async def test_duplicate_alert_is_not_dispatched_again(monkeypatch):
    from types import SimpleNamespace

    query = AsyncMock(side_effect=[[SimpleNamespace(username="u3", displayName=None)], [SimpleNamespace(id="admin-a")]])
    monkeypatch.setattr(admin_alerts.db, "query_raw", query)
    enqueue = AsyncMock(return_value=None)  # dedupe_key 已存在
    monkeypatch.setattr(admin_alerts, "enqueue_notification", enqueue)
    import app.services.notifications.dispatcher as dispatcher
    dispatch = AsyncMock()
    monkeypatch.setattr(dispatcher, "dispatch_due_notifications", dispatch)

    await admin_alerts.notify_payment_succeeded(
        provider="wechat", order_id="BS3", user_id="user-3", amount_text="1元", product_title="10 钞票",
    )

    assert enqueue.await_args.kwargs["body"] == "用户u3付费1元，购买了10 钞票"
    dispatch.assert_not_awaited()


@pytest.mark.parametrize("sandbox", [False, True])
@pytest.mark.asyncio
async def test_alipay_grant_alerts_admins_except_in_sandbox(monkeypatch, sandbox):
    from app.config import settings
    from app.services.payments.alipay import orders

    class _Tx:
        async def query_raw(self, sql, *args):
            return [{"user_id": "user-1", "product_id": "ali.vip.year", "status": "created",
                     "amount_fen": 6900, "vip_days": 372, "ticket_amount": 0}]

        async def execute_raw(self, sql, *args):
            return 1

    class _Ctx:
        async def __aenter__(self):
            return _Tx()

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(orders.db, "tx", lambda: _Ctx())
    monkeypatch.setattr(orders, "recompute_vip_entitlements", AsyncMock())
    monkeypatch.setattr(settings, "alipay_use_sandbox", sandbox)
    fired = []
    monkeypatch.setattr(orders, "fire_background", lambda coro: (fired.append(coro.__qualname__), coro.close()))

    result = await orders.settle_paid_order(
        out_trade_no="BS9", trade_no="ali-9", trade_status="TRADE_SUCCESS",
        paid_amount_fen=6900, success_time=None, payload={},
    )

    assert result == {"status": "granted", "replay": False}
    assert ("notify_payment_succeeded" in fired) is (not sandbox)
