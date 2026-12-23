"""收入汇总（payments/revenue.py）：三渠道毛额、退款、净额与逐日趋势。"""

from unittest.mock import AsyncMock

import pytest

from app.services.payments import revenue


@pytest.mark.asyncio
async def test_revenue_summary_aggregates_all_channels(monkeypatch):
    calls: list[str] = []

    async def fake_query(sql, *args):
        calls.append(sql)
        if "UNION ALL" in sql:
            return [
                {"channel": "wechat", "product_id": "wx.vip.year", "product_title": "年卡", "fen": 6900, "n": 1},
                {"channel": "apple", "product_id": "com.bansheng.vip.year", "product_title": "com.bansheng.vip.year", "fen": 6900, "n": 2},
            ]
        if "FROM wechat_pay_orders" in sql and "granted_at" not in sql:
            return [{"n": 2, "gross": 1090, "refunded": 100, "vip_orders": 1, "ticket_orders": 1}]
        if "FROM alipay_orders" in sql and "granted_at" not in sql:
            return [{"n": 1, "gross": 990, "refunded": 0, "vip_orders": 1, "ticket_orders": 0}]
        if "FROM iap_transactions" in sql and "GROUP BY product_id, COALESCE" in sql:
            return [
                {"product_id": "com.bansheng.vip.year", "currency": "CNY", "n": 2, "no_price": 1,
                 "milli": 69000, "refunded_orders": 1},
                {"product_id": "com.bansheng.ticket.80", "currency": "USD", "n": 1, "no_price": 0,
                 "milli": 1990, "refunded_orders": 0},
            ]
        if "GROUP BY 1 ORDER BY 1" in sql:
            return []  # 近30天无成交
        return []

    monkeypatch.setattr(revenue.db, "query_raw", AsyncMock(side_effect=fake_query))

    summary = await revenue.revenue_summary()

    channels = {c["channel"]: c for c in summary["channels"]}
    assert channels["wechat"]["gross_yuan"] == 10.9
    assert channels["wechat"]["refunded_yuan"] == 1.0
    assert channels["wechat"]["net_yuan"] == 9.9
    assert channels["alipay"]["gross_yuan"] == 9.9
    assert channels["alipay"]["net_yuan"] == 9.9
    apple = channels["apple"]
    assert apple["paid_orders"] == 3
    assert apple["gross_yuan"] == 69.0
    assert apple["currencies"] == {"CNY": 69.0, "USD": 1.99}
    assert apple["missing_price_orders"] == 1
    assert any("未含退款" in note for note in apple["notes"])
    # 合计 = 微信+支付宝净额 + Apple 毛额
    assert summary["combined"]["net_yuan"] == pytest.approx(9.9 + 9.9 + 69.0)
    assert len(summary["daily"]) == 30
    # Apple 商品名走微信同档位映射
    titles = {p["product_title"] for p in summary["products"]}
    assert "年卡" in titles
    apple_product = next(p for p in summary["products"] if p["channel"] == "apple")
    assert apple_product["product_title"] == "年卡"
    assert apple_product["type"] == "vip"


@pytest.mark.asyncio
async def test_revenue_summary_handles_empty_tables(monkeypatch):
    monkeypatch.setattr(revenue.db, "query_raw", AsyncMock(return_value=[]))

    summary = await revenue.revenue_summary()

    assert summary["combined"]["gross_yuan"] == 0.0
    assert summary["combined"]["net_yuan"] == 0.0
    assert all(c["paid_orders"] == 0 for c in summary["channels"])
    assert len(summary["daily"]) == 30


@pytest.mark.asyncio
async def test_order_lists_include_net_totals():
    """微信/支付宝订单列表的合计口径：实付 - 退款 = 净额（response 字段存在）。"""
    from app.models.alipay import AdminAlipayOrderList
    from app.models.wechat_pay import AdminWechatPayOrderList

    for cls in (AdminWechatPayOrderList, AdminAlipayOrderList):
        fields = cls.model_fields
        assert "paid_amount_fen_total" in fields
        assert "refunded_fen_total" in fields
        assert "net_amount_fen_total" in fields
