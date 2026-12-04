"""主动查单与关单：回调丢失时的兜底，以及过期未付订单的收尾。

支付宝官方要求商户在没收到通知时主动调 alipay.trade.query（回调不可靠：
地址被拦、我方短暂 5xx 都会让某笔支付的通知迟到或丢失）。查单是权威真相。

与微信的差别：APP 支付的交易在用户打开收银台时才在支付宝侧创建，用户没打开
过就查单会得到 ``ACQ.TRADE_NOT_EXIST``，这是"还没付"，不是故障。下单时传了
time_expire，过期后收银台付不了，所以超过 CLOSE_AFTER_MINUTES 仍不存在的
交易可以直接在我方落 closed。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.db import db
from app.services.payments.alipay import orders, transport
from app.services.payments.alipay.errors import AlipayUpstreamError
from app.services.vip.entitlements import as_utc

logger = logging.getLogger(__name__)

_CLOSED_STATES = frozenset({"TRADE_CLOSED"})
_TRADE_NOT_EXIST = "ACQ.TRADE_NOT_EXIST"

# 多久没动静就去查单。给用户留出在支付宝里付款的时间，避免刚下单就查。
STALE_AFTER_MINUTES = 3
# 多久没付就关单。必须大于 orders.ORDER_TTL_MINUTES（time_expire），
# 保证关单时支付宝侧收银台已经付不了。
CLOSE_AFTER_MINUTES = 30
assert CLOSE_AFTER_MINUTES > orders.ORDER_TTL_MINUTES


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _is_trade_not_exist(exc: Exception) -> bool:
    return isinstance(exc, AlipayUpstreamError) and exc.sub_code == _TRADE_NOT_EXIST


async def query_and_settle(out_trade_no: str) -> dict[str, Any]:
    """按商户订单号查支付宝，必要时结算或关单。幂等（复用 settle_paid_order）。"""
    try:
        response = await transport.call(
            "alipay.trade.query", biz_content={"out_trade_no": out_trade_no}
        )
    except AlipayUpstreamError as exc:
        if _is_trade_not_exist(exc):
            return {"status": "pending", "trade_status": "NOT_EXIST"}
        raise
    trade_status = str(response.get("trade_status") or "")

    if trade_status in orders.PAID_TRADE_STATUSES:
        trade_no = response.get("trade_no")
        return await orders.settle_paid_order(
            out_trade_no=out_trade_no,
            trade_no=trade_no if isinstance(trade_no, str) else None,
            trade_status=trade_status,
            paid_amount_fen=transport.fen_from_yuan(response.get("total_amount")),
            success_time=transport.parse_time(response.get("send_pay_date")),
            payload=response,
            # 查单应答不带 app_id / seller_id；应答已用支付宝公钥验签，且是我方
            # 用自己的 app_id 发起的查询，归属无需再校验。
        )

    if trade_status in _CLOSED_STATES:
        # 未付超时关闭，或付后全额退款。后者在 created 状态下出现说明钱已退回、
        # 我方从未发放，落 closed 即可，不能补发。
        await orders.mark_order_closed(out_trade_no, reason="trade_closed")
        return {"status": "closed", "trade_status": trade_status}

    # WAIT_BUYER_PAY：用户打开了收银台还没付完，下一轮再查。
    return {"status": "pending", "trade_status": trade_status}


async def close_order(out_trade_no: str) -> dict[str, Any]:
    """让支付宝关掉这笔未付交易，确认关掉后才落我方 closed。

    * 关单成功，或支付宝侧交易不存在（用户从没打开收银台，time_expire 已过，
      不可能再付）→ 落 closed。
    * 其它错误（如 ACQ.TRADE_STATUS_ERROR：刚好付掉了）→ 不落 closed，立刻
      再查一次；付了就结算。
    即使仍有漏网，`settle_paid_order` 也允许 closed 订单在支付宝确认成功后照常发放。
    """
    try:
        await transport.call("alipay.trade.close", biz_content={"out_trade_no": out_trade_no})
    except AlipayUpstreamError as exc:
        if not _is_trade_not_exist(exc):
            logger.warning(
                "alipay close not confirmed order=%s sub_code=%s; re-querying",
                out_trade_no,
                exc.sub_code or exc.code or type(exc).__name__,
                extra={"event": "alipay_close_unconfirmed", "out_trade_no": out_trade_no},
            )
            return await query_and_settle(out_trade_no)
    await orders.mark_order_closed(out_trade_no, reason="expired_unpaid")
    return {"status": "closed"}


async def _touch(out_trade_no: str) -> None:
    """查单失败也推后 updated_at，让扫描窗口轮到别的订单，不被同一批卡死。"""
    await db.execute_raw(
        "UPDATE alipay_orders SET updated_at = CURRENT_TIMESTAMP "
        "WHERE out_trade_no = $1 AND status = 'created'",
        out_trade_no,
    )


async def reconcile_pending_orders(*, limit: int = 100) -> dict[str, int]:
    """扫描卡住的订单：先主动查单，超时未付的再关单。返回计数供 cron 日志。"""
    now = datetime.now(timezone.utc)
    rows = await db.query_raw(
        """
        SELECT out_trade_no, created_at
        FROM alipay_orders
        WHERE status = 'created'
          AND updated_at < CURRENT_TIMESTAMP - make_interval(mins => $1::int)
        ORDER BY updated_at ASC
        LIMIT $2
        """,
        STALE_AFTER_MINUTES,
        limit,
    )

    counts = {"scanned": len(rows), "settled": 0, "closed": 0, "pending": 0, "failed": 0}
    for row in rows:
        out_trade_no = str(_field(row, "out_trade_no"))
        created_at = as_utc(_field(row, "created_at"))
        age_minutes = (now - created_at).total_seconds() / 60 if created_at else None
        try:
            # 先查一次确认真的没付（防止"刚付上就被关单"），超时再关。
            result = await query_and_settle(out_trade_no)
            status = str(result.get("status"))
            if status == "pending" and age_minutes is not None and age_minutes > CLOSE_AFTER_MINUTES:
                result = await close_order(out_trade_no)
                status = str(result.get("status"))
            if status == "granted":
                counts["settled"] += 1
            elif status == "closed":
                counts["closed"] += 1
            else:
                counts["pending"] += 1
                await _touch(out_trade_no)
        except Exception as exc:  # 单笔失败不中断整批（含 DB 异常）
            counts["failed"] += 1
            logger.warning(
                "alipay reconcile failed order=%s err=%s",
                out_trade_no,
                type(exc).__name__,
                extra={"event": "alipay_reconcile_failed", "out_trade_no": out_trade_no},
            )
            try:
                await _touch(out_trade_no)
            except Exception:
                logger.exception("alipay reconcile bookkeeping failed order=%s", out_trade_no)
    logger.info(
        "alipay reconcile done scanned=%(scanned)s settled=%(settled)s "
        "closed=%(closed)s pending=%(pending)s failed=%(failed)s",
        counts,
        extra={"event": "alipay_reconcile", **counts},
    )
    return counts


async def retry_failed_notifications(*, limit: int = 50) -> tuple[int, int]:
    """重放处理失败的通知（我方没回 success，支付宝 25 小时后会放弃重推）。

    走权威查单 `query_and_settle`，比重放原报文更稳。只处理付款成功类通知，
    其它状态在 `_dispatch` 里已当场标为已处理。
    """
    rows = await db.query_raw(
        """
        SELECT notify_id, out_trade_no
        FROM alipay_notifications
        WHERE processed_at IS NULL
          AND out_trade_no IS NOT NULL
          AND trade_status IN ('TRADE_SUCCESS', 'TRADE_FINISHED')
        ORDER BY received_at ASC
        LIMIT $1
        """,
        limit,
    )
    ok = 0
    failed = 0
    for row in rows:
        notify_id = str(_field(row, "notify_id"))
        try:
            await query_and_settle(str(_field(row, "out_trade_no")))
            await db.execute_raw(
                """
                UPDATE alipay_notifications
                SET processed_at = CURRENT_TIMESTAMP, process_error = NULL
                WHERE notify_id = $1
                """,
                notify_id,
            )
            ok += 1
        except Exception as exc:  # 单条失败不中断整批
            failed += 1
            await db.execute_raw(
                "UPDATE alipay_notifications SET process_error = $2 WHERE notify_id = $1",
                notify_id,
                f"retry: {type(exc).__name__}"[:500],
            )
    return ok, failed
