"""Web 后台「收入」页的聚合：微信 + 支付宝 + Apple 三个渠道的毛收入、退款、净额。

口径（与订单列表页共用，单独写清以免三处漂移）：
- 微信 / 支付宝：毛额 = 状态 granted 或 refunded（退款成功后订单从 granted 变成
  refunded）的订单按 `paid_amount_fen`（缺失回退 `amount_fen`）合计，退款 = 这些订单的
  `refunded_fen` 合计，净额 = 毛额 - 退款。校验失败（failed）的订单没有发货，不计入，
  在订单页「待处理异常」里处理。
- Apple：`environment='Production'` 的交易，price 是单份的千分之一货币单位，
  乘 `quantity` 后按币种分桶；没有 price 的旧交易只进"缺价格"计数，不进金额。
  Apple 的退款在我们库里没有实际退款金额，所以不退 Apple 的"退款/净额"。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from app.db import db
from app.services.payments import admin_alerts
from app.services.payments import catalog as apple_catalog
from app.services.payments.alipay import catalog as alipay_catalog
from app.services.payments.wechat import catalog as wechat_catalog

_CST = timezone(timedelta(hours=8))
_DAILY_DAYS = 30
_PRODUCT_TOP_LIMIT = 50

_CHANNELS = ("wechat", "alipay", "apple")


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _naive_utc(value: datetime) -> datetime:
    # 订单表的时间列是不带时区的 TIMESTAMP，存 UTC。
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _yuan(value: Decimal | int | float) -> float:
    return round(float(value), 2)


def _product_type(product_id: str) -> str:
    for cat in (wechat_catalog.product_for, alipay_catalog.product_for, apple_catalog.product_for):
        product = cat(product_id)
        if product is not None:
            return "vip" if product.grants_vip else "tickets"
    return "tickets"


def _empty_channel(channel: str) -> dict[str, Any]:
    return {
        "channel": channel,
        "paid_orders": 0,
        "gross_yuan": 0.0,
        "refunded_yuan": 0.0,
        "net_yuan": 0.0,
        "vip_orders": 0,
        "ticket_orders": 0,
        "missing_price_orders": 0,
        "currencies": {},
        "notes": [],
    }


async def _totals_wechat() -> dict[str, Any]:
    rows = await db.query_raw(
        """
        SELECT COUNT(*)::int AS n,
               COALESCE(SUM(COALESCE(paid_amount_fen, amount_fen)), 0)::int AS gross,
               COALESCE(SUM(refunded_fen), 0)::int AS refunded,
               COUNT(*) FILTER (WHERE vip_days > 0)::int AS vip_orders,
               COUNT(*) FILTER (WHERE vip_days = 0)::int AS ticket_orders
        FROM wechat_pay_orders
        WHERE status IN ('granted', 'refunded')
        """
    )
    return rows[0] if rows else {}


async def _totals_alipay() -> dict[str, Any]:
    rows = await db.query_raw(
        """
        SELECT COUNT(*)::int AS n,
               COALESCE(SUM(COALESCE(paid_amount_fen, amount_fen)), 0)::int AS gross,
               COALESCE(SUM(refunded_fen), 0)::int AS refunded,
               COUNT(*) FILTER (WHERE vip_days > 0)::int AS vip_orders,
               COUNT(*) FILTER (WHERE vip_days = 0)::int AS ticket_orders
        FROM alipay_orders
        WHERE status IN ('granted', 'refunded')
        """
    )
    return rows[0] if rows else {}


async def _totals_apple() -> dict[str, Any]:
    rows = await db.query_raw(
        """
        SELECT product_id,
               COALESCE(NULLIF(raw_transaction_payload->>'currency', ''), 'CNY') AS currency,
               COUNT(*)::int AS n,
               COUNT(*) FILTER (WHERE raw_transaction_payload->>'price' IS NULL)::int AS no_price,
               COALESCE(SUM(
                   COALESCE((raw_transaction_payload->>'price')::bigint, 0) * quantity
               ), 0)::bigint AS milli,
               COUNT(*) FILTER (WHERE status = 'refunded')::int AS refunded_orders
        FROM iap_transactions
        WHERE environment = 'Production' AND status IN ('granted', 'refunded', 'revoked')
        GROUP BY product_id, COALESCE(NULLIF(raw_transaction_payload->>'currency', ''), 'CNY')
        """
    )
    return rows


async def _daily_local(channel: str, since: datetime) -> list[dict[str, Any]]:
    if channel == "apple":
        rows = await db.query_raw(
            """
            SELECT (purchase_date AT TIME ZONE 'UTC' AT TIME ZONE 'Asia/Shanghai')::date::text AS d,
                   COALESCE(SUM(
                       COALESCE((raw_transaction_payload->>'price')::bigint, 0) * quantity
                   ) FILTER (
                       WHERE COALESCE(NULLIF(raw_transaction_payload->>'currency', ''), 'CNY') = 'CNY'
                   ), 0)::bigint AS milli,
                   COUNT(*)::int AS n
            FROM iap_transactions
            WHERE environment = 'Production' AND status IN ('granted', 'refunded', 'revoked')
              AND purchase_date >= $1::timestamp
            GROUP BY 1 ORDER BY 1
            """,
            _naive_utc(since),
        )
        return [
            {"d": str(_field(r, "d")), "yuan": _yuan(Decimal(int(_field(r, "milli") or 0)) / 1000),
             "n": int(_field(r, "n") or 0)}
            for r in rows
        ]
    table = "wechat_pay_orders" if channel == "wechat" else "alipay_orders"
    rows = await db.query_raw(
        f"""
        SELECT (granted_at AT TIME ZONE 'UTC' AT TIME ZONE 'Asia/Shanghai')::date::text AS d,
               COALESCE(SUM(COALESCE(paid_amount_fen, amount_fen)), 0)::int AS fen,
               COUNT(*)::int AS n
        FROM {table}
        WHERE status IN ('granted', 'refunded') AND granted_at >= $1::timestamp
        GROUP BY 1 ORDER BY 1
        """,
        _naive_utc(since),
    )
    return [
        {"d": str(_field(r, "d")), "yuan": _yuan(Decimal(int(_field(r, "fen") or 0)) / 100),
         "n": int(_field(r, "n") or 0)}
        for r in rows
    ]


async def _products() -> list[dict[str, Any]]:
    parts = [
        """
        SELECT 'wechat' AS channel, product_id, product_title,
               SUM(COALESCE(paid_amount_fen, amount_fen))::bigint AS fen,
               SUM(refunded_fen)::bigint AS refunded_fen,
               COUNT(*)::int AS n
        FROM wechat_pay_orders WHERE status IN ('granted', 'refunded') GROUP BY product_id, product_title
        """,
        """
        SELECT 'alipay' AS channel, product_id, product_title,
               SUM(COALESCE(paid_amount_fen, amount_fen))::bigint AS fen,
               SUM(refunded_fen)::bigint AS refunded_fen,
               COUNT(*)::int AS n
        FROM alipay_orders WHERE status IN ('granted', 'refunded') GROUP BY product_id, product_title
        """,
        """
        SELECT 'apple' AS channel, product_id, product_id AS product_title,
               (SUM(
                   COALESCE((raw_transaction_payload->>'price')::bigint, 0) * quantity
               ) / 10)::bigint AS fen,
               0::bigint AS refunded_fen,
               COUNT(*)::int AS n
        FROM iap_transactions
        WHERE environment = 'Production' AND status IN ('granted', 'refunded', 'revoked')
          AND COALESCE(NULLIF(raw_transaction_payload->>'currency', ''), 'CNY') = 'CNY'
        GROUP BY product_id
        """,
    ]
    rows = await db.query_raw(
        " UNION ALL ".join(parts) + " ORDER BY fen DESC NULLS LAST, n DESC LIMIT $1",
        _PRODUCT_TOP_LIMIT,
    )
    items = []
    for r in rows:
        product_id = str(_field(r, "product_id") or "")
        channel = str(_field(r, "channel") or "")
        title = str(_field(r, "product_title") or product_id)
        if channel == "apple":
            title = admin_alerts.apple_product_title(product_id)
        items.append(
            {
                "channel": channel,
                "product_id": product_id,
                "product_title": title,
                "type": _product_type(product_id),
                "gross_yuan": _yuan(Decimal(int(_field(r, "fen") or 0)) / 100),
                "net_yuan": _yuan(Decimal(int(_field(r, "fen") or 0) - int(_field(r, "refunded_fen") or 0)) / 100),
                "orders": int(_field(r, "n") or 0),
            }
        )
    return items


async def revenue_summary() -> dict[str, Any]:
    now_cst = datetime.now(_CST)
    since = (now_cst - timedelta(days=_DAILY_DAYS - 1)).replace(hour=0, minute=0, second=0, microsecond=0)

    totals: dict[str, Any] = {}
    combined_gross = combined_refunded = 0.0
    for channel, fetch in (("wechat", _totals_wechat), ("alipay", _totals_alipay)):
        row = await fetch()
        gross = _yuan(Decimal(int(_field(row, "gross") or 0)) / 100)
        refunded = _yuan(Decimal(int(_field(row, "refunded") or 0)) / 100)
        totals[channel] = {
            **_empty_channel(channel),
            "paid_orders": int(_field(row, "n") or 0),
            "gross_yuan": gross,
            "refunded_yuan": refunded,
            "net_yuan": _yuan(gross - refunded),
            "vip_orders": int(_field(row, "vip_orders") or 0),
            "ticket_orders": int(_field(row, "ticket_orders") or 0),
        }
        combined_gross += gross
        combined_refunded += refunded

    apple = _empty_channel("apple")
    currencies: dict[str, float] = {}
    refunded_orders = 0
    for r in await _totals_apple():
        product_id = str(_field(r, "product_id") or "")
        currency = str(_field(r, "currency") or "CNY")
        n = int(_field(r, "n") or 0)
        milli = int(_field(r, "milli") or 0)
        apple["paid_orders"] += n
        apple["missing_price_orders"] += int(_field(r, "no_price") or 0)
        refunded_orders += int(_field(r, "refunded_orders") or 0)
        if _product_type(product_id) == "vip":
            apple["vip_orders"] += n
        else:
            apple["ticket_orders"] += n
        amount = _yuan(Decimal(milli) / 1000)
        currencies[currency] = _yuan(currencies.get(currency, 0.0) + amount)
    apple["currencies"] = currencies
    apple["gross_yuan"] = currencies.get("CNY", 0.0)
    apple["net_yuan"] = apple["gross_yuan"]
    apple["notes"] = [
        "Apple 只统计 Production 环境；金额为已知的实付毛额，未含退款"
        + (f"（库中 {refunded_orders} 笔退款交易金额未知）。" if refunded_orders else "。")
    ]
    if apple["missing_price_orders"]:
        apple["notes"].append(f"有 {apple['missing_price_orders']} 笔交易缺少价格，未计入金额。")
    totals["apple"] = apple

    daily_rows = {channel: {row["d"]: row for row in await _daily_local(channel, since)}
                  for channel in _CHANNELS}
    days = [
        {
            "date": (since + timedelta(days=i)).date().isoformat(),
            **{
                channel: daily_rows[channel].get((since + timedelta(days=i)).date().isoformat(),
                                                 {"yuan": 0.0, "n": 0})
                for channel in _CHANNELS
            },
        }
        for i in range(_DAILY_DAYS)
    ]

    products = await _products()

    return {
        "generated_at": now_cst.isoformat(),
        "channels": [totals[channel] for channel in _CHANNELS],
        "combined": {
            "gross_yuan": _yuan(combined_gross + apple["gross_yuan"]),
            "refunded_yuan": _yuan(combined_refunded),
            "net_yuan": _yuan(combined_gross + apple["gross_yuan"] - combined_refunded),
            "note": "合计中 Apple 为毛额且不含退款。",
        },
        "daily": days,
        "products": products,
    }
