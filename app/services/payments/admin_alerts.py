"""真实付款到账后推送给全部管理员 App。

三个渠道的结算函数在权益发放事务提交后、仅在本次调用真正把订单置为 granted 时
调用这里：回放、校验失败、沙箱交易都不发。走通知 outbox（notification_events），
按管理员逐条入队，dedupe_key = 渠道 + 订单号，重复调用不会重复推送。
任何失败只记日志，绝不影响已完成的到账。
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from app.db import db
from app.services.notifications.service import enqueue_notification

logger = logging.getLogger(__name__)

EVENT_TYPE = "admin_payment_succeeded"

_PROVIDER_LABELS = {"wechat": "微信支付", "alipay": "支付宝", "apple": "App Store"}


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _money(value: Decimal) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def fen_text(fen: int) -> str:
    """990 → "9.9元"，6900 → "69元"。"""
    return f"{_money(Decimal(int(fen)) / 100)}元"


def apple_price_text(price_milli: Any, currency: Any, quantity: int = 1) -> str:
    """Apple 交易里的 price 是单份的千分之一货币单位；非人民币时带上币种。"""
    if price_milli in (None, ""):
        return "金额未知"
    amount = _money(Decimal(int(price_milli)) * max(quantity, 1) / 1000)
    code = str(currency or "CNY").upper()
    return f"{amount}元" if code == "CNY" else f"{amount} {code}"


def apple_product_title(product_id: str) -> str:
    """Apple 商品没有中文名：与微信同档位（com.bansheng.vip.month ↔ wx.vip.month）借用名称。"""
    from app.services.payments.wechat import catalog as wechat_catalog

    suffix = product_id.removeprefix("com.bansheng.")
    if suffix == "vip.monthly.auto":
        return "连续包月"
    product = wechat_catalog.product_for(f"wx.{suffix}")
    return product.title if product else product_id


async def notify_payment_succeeded(
    *,
    provider: str,
    order_id: str,
    user_id: str,
    amount_text: str,
    product_title: str,
) -> None:
    try:
        users = await db.query_raw(
            'SELECT username, display_name AS "displayName" FROM users WHERE id = $1 LIMIT 1',
            user_id,
        )
        user = users[0] if users else None
        name = str((_field(user, "displayName") or _field(user, "username") or "").strip()
                   if user else "") or user_id[:8]
        title = f"{_PROVIDER_LABELS.get(provider, provider)}收款"
        body = f"用户{name[:40]}付费{amount_text}，购买了{product_title}"
        admins = await db.query_raw(
            "SELECT id FROM users WHERE role = 'admin' AND status = 'active' "
            "AND archived_at IS NULL ORDER BY id"
        )
        payload = {
            "type": EVENT_TYPE,
            "route": "system",
            "title": title,
            "body": body,
            "provider": provider,
            "order_id": order_id,
            # 用户注销时 user_erasure 按 payload.user_id 删掉这些管理员告警。
            "user_id": user_id,
        }
        queued = 0
        for admin in admins or []:
            if await enqueue_notification(
                user_id=str(_field(admin, "id")),
                type=EVENT_TYPE,
                title=title,
                body=body,
                payload=payload,
                dedupe_key=f"{provider}:{order_id}",
                dispatch_now=False,
            ):
                queued += 1
        if queued:
            from app.services.notifications.dispatcher import dispatch_due_notifications

            # 只派发本类型，避免排在其它积压事件后面；没发出去的由定时派发任务兜底。
            await dispatch_due_notifications(limit=50, event_type=EVENT_TYPE)
    except Exception:
        logger.exception("payment admin alert failed provider=%s order=%s", provider, order_id)
