"""支付宝异步通知处理：验签 → 校验应用 → 落审计 → 幂等结算。

处理顺序与微信一致，是刻意的：**先验签再落库**。未通过验签的表单可能完全由
攻击者构造，落库只会污染审计表；验签通过后立刻落 `alipay_notifications`，
再处理业务，即使业务处理失败也留下可重放的凭据（process_error 记原因）。

返回给支付宝的语义（https://opendocs.alipay.com/open/064jha）：
* 处理成功或确认是重放 → 200 + 纯文本 ``success``，支付宝停止重推。
* 其它任何响应都会触发重推（约 25 小时内 8 次）。验签失败回 ``fail``：
  重推也过不了验签，真正的兜底是 cron 主动查单（reconcile）。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Mapping

from app.config import settings
from app.db import db
from app.observability.events import (
    EVT_PAYMENT_NOTIFICATION,
    EVT_PAYMENT_NOTIFICATION_FAIL,
)
from app.services.payments.alipay import orders, refunds, transport
from app.services.payments.alipay.errors import AlipaySignatureError

logger = logging.getLogger(__name__)


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _str(params: Mapping[str, Any], key: str) -> str | None:
    value = params.get(key)
    return value if isinstance(value, str) and value else None


def verify(params: Mapping[str, str]) -> dict[str, str]:
    """验签 + 校验是发给本应用的通知。任一不过抛 AlipaySignatureError。

    app_id 在验签之后、落库之前校验：同一支付宝公钥可能被多个应用共用，
    签名合法不代表是发给我们这个应用的。
    """
    transport.verify_notification(params)
    expected_app = settings.alipay_app_id.strip()
    if not expected_app or params.get("app_id") != expected_app:
        raise AlipaySignatureError("通知 app_id 与本应用不符")
    if not _str(params, "notify_id"):
        raise AlipaySignatureError("通知缺少 notify_id")
    # 支付宝的支付通知一定带 seller_id；配了收款账号就不能因为缺字段跳过收款方校验。
    # 查单应答不带它，那条路径不经过这里。
    if settings.alipay_seller_id.strip() and not _str(params, "seller_id"):
        raise AlipaySignatureError("通知缺少 seller_id")
    return dict(params)


async def handle_notification(params: dict[str, str]) -> dict[str, Any]:
    """落审计 + 幂等分发。已处理过的 notify_id 直接回放，不重复发货。"""
    notify_id = str(params["notify_id"])
    trade_status = _str(params, "trade_status")

    inserted = await db.query_raw(
        """
        INSERT INTO alipay_notifications (
            notify_id, notify_type, trade_status, out_trade_no, trade_no,
            decoded_payload
        )
        VALUES ($1,$2,$3,$4,$5,$6::jsonb)
        ON CONFLICT (notify_id) DO NOTHING
        RETURNING id
        """,
        notify_id,
        _str(params, "notify_type"),
        trade_status,
        _str(params, "out_trade_no"),
        _str(params, "trade_no"),
        json.dumps(orders.safe_payload(params), ensure_ascii=False),
    )
    if not inserted:
        rows = await db.query_raw(
            "SELECT processed_at FROM alipay_notifications WHERE notify_id = $1",
            notify_id,
        )
        if rows and _field(rows[0], "processed_at") is not None:
            return {"status": "replay", "trade_status": trade_status}
        # 上次收到了但没处理完（进程中途挂）：继续往下处理，业务层仍是幂等的。

    try:
        result = await _dispatch(params, notify_id=notify_id)
    except Exception as exc:
        await db.execute_raw(
            "UPDATE alipay_notifications SET process_error = $2 WHERE notify_id = $1",
            notify_id,
            f"{type(exc).__name__}: {exc}"[:500],
        )
        logger.exception(
            "alipay notification failed status=%s",
            trade_status,
            extra={
                "event": EVT_PAYMENT_NOTIFICATION_FAIL,
                "provider": "alipay",
                "notify_id": notify_id,
            },
        )
        raise

    await db.execute_raw(
        """
        UPDATE alipay_notifications
        SET processed_at = CURRENT_TIMESTAMP, process_error = NULL
        WHERE notify_id = $1
        """,
        notify_id,
    )
    logger.info(
        "alipay notification handled trade_status=%s status=%s",
        trade_status,
        result.get("status"),
        extra={
            "event": EVT_PAYMENT_NOTIFICATION,
            "provider": "alipay",
            "notify_id": notify_id,
        },
    )
    return {"trade_status": trade_status, **result}


async def _dispatch(params: Mapping[str, str], *, notify_id: str) -> dict[str, Any]:
    out_trade_no = _str(params, "out_trade_no")
    trade_status = _str(params, "trade_status") or ""
    # 带 out_biz_no 的是退款通知（部分退款时 trade_status 仍是 TRADE_SUCCESS），
    # 必须先于支付分支判断。后台发起的退款在这里幂等回放；商家平台直接退的款
    # 补建退款单后回收权益。
    if out_trade_no is not None and _str(params, "out_biz_no"):
        return await refunds.apply_refund_notification(params)
    if out_trade_no is None or trade_status not in orders.PAID_TRADE_STATUSES:
        # 超时关单等 TRADE_CLOSED：落了审计就算处理完。
        return {"status": "ignored"}
    return await orders.settle_paid_order(
        out_trade_no=out_trade_no,
        trade_no=_str(params, "trade_no"),
        trade_status=trade_status,
        paid_amount_fen=transport.fen_from_yuan(params.get("total_amount")),
        success_time=transport.parse_time(params.get("gmt_payment")),
        payload=dict(params),
        app_id=_str(params, "app_id"),
        seller_id=_str(params, "seller_id"),
        notify_id=notify_id,
    )
