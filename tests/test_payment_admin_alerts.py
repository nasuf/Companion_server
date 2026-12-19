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
