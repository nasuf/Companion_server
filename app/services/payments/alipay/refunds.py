"""支付宝退款：后台人工发起 alipay.trade.refund，确认成功后回收权益。

与微信 `payments/wechat/refunds.py` 的规则一致（2026-11-25 内测规则）：一律按实付
全额退，不判断是否已使用；钞票"能扣多少扣多少"（floor 0），VIP 天数靠订单离开
granted 后重算 vip_until 收回。

与微信的差别在上游语义（字段释义见官方 alipay-sdk-java-all 的
AlipayTradeRefundModel / AlipayTradeRefundResponse / AlipayTradeFastpayRefundQueryResponse）：
* 退款是**同步**接口，以应答为准。``code=10000`` 且 ``fund_change=Y`` 表示本次
  请求退了钱；``fund_change=N`` 可能是这个请求号之前已经退过，也可能还在处理，
  要用 alipay.trade.fastpay.refund.query 确认（``refund_status=REFUND_SUCCESS``）。
* 幂等靠 ``out_request_no``：支付宝保证同一请求号只退一次，重试**必须**沿用原号。
  所以超时、5xx、应答验签失败这类"不确定"的结果一律保持 pending，由后台再次点击
  退款或 cron 用原号重提 / 查询；只有支付宝明确拒绝（余额不足、已过退款期等）才落
  failed，下次退款换新号。

* 支付宝另会推带 ``out_biz_no`` 的退款通知：我方发起的按原请求号幂等回放；
  在商家平台直接全额退的款补建退款单后同样回收（``apply_refund_notification``）。

权益只在确认退款成功后回收：提前回收会出现"权益没了但钱也没退"。
"""

from __future__ import annotations

import json
import logging
import secrets
from datetime import datetime, timezone
from typing import Any, Mapping

from app.db import db
from app.observability.events import EVT_PAYMENT_REFUND
from app.services import wallet
from app.services.payments.alipay import catalog, transport
from app.services.payments.alipay.errors import (
    AlipayOrderStateError,
    AlipayUpstreamError,
)
from app.services.vip.entitlements import recompute_vip_entitlements

logger = logging.getLogger(__name__)

_REFUNDABLE_ORDER_STATUSES = frozenset({"granted", "failed"})

STATUS_PENDING = "pending"
STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"

_REFUND_SUCCESS = "REFUND_SUCCESS"
_TRADE_CLOSED = "TRADE_CLOSED"

# 这些网关错误码说明支付宝明确没受理（参数、权限、业务规则）；20000 之类的系统
# 错误与 ACQ.SYSTEM_ERROR 则是"可能受理了"，必须用原请求号重试。
_REJECTED_CODES = frozenset({"20001", "40001", "40002", "40004", "40006"})
_UNCERTAIN_SUB_CODES = frozenset({"ACQ.SYSTEM_ERROR"})

# 落库前的脱敏白名单：不存 buyer_logon_id / buyer_user_id 等付款人信息。
# 既覆盖退款应答（refund_amount / fund_change…），也覆盖退款通知
# （out_biz_no / gmt_refund / total_amount / trade_status / notify_id）。
_SAFE_FIELDS = frozenset(
    {
        "code",
        "sub_code",
        "trade_no",
        "out_trade_no",
        "out_request_no",
        "fund_change",
        "refund_fee",
        "refund_amount",
        "refund_status",
        "gmt_refund_pay",
        "out_biz_no",
        "gmt_refund",
        "total_amount",
        "trade_status",
        "notify_id",
    }
)


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _naive(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


def _new_out_request_no() -> str:
    """退款请求号：AR 前缀 + UTC 时间 + 随机，<= 64，仅字母数字。"""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"AR{stamp}{secrets.token_hex(6).upper()}"


def _safe_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key in _SAFE_FIELDS}


def is_rejected(exc: AlipayUpstreamError) -> bool:
    """支付宝明确拒绝（确定没退）。HTTP / 网络错误没有 code，一律算不确定。"""
    return exc.code in _REJECTED_CODES and exc.sub_code not in _UNCERTAIN_SUB_CODES


async def create_refund(
    *, out_trade_no: str, actor_id: str, reason: str | None = None
) -> dict[str, Any]:
    """后台发起全额退款。返回 ``{"out_request_no", "status", "replay"}``。

    在订单行锁内检查 / 建退款单：同一订单已成功的退款直接回放；还在 pending 的
    （上次结果不确定）用**同一个** out_request_no 重提，支付宝按请求号幂等，
    后台双击、两个管理员同时点都只会退一次。
    """
    async with db.tx() as tx:
        rows = await tx.query_raw(
            """
            SELECT user_id, status, amount_fen, paid_amount_fen, refunded_fen
            FROM alipay_orders
            WHERE out_trade_no = $1
            FOR UPDATE
            """,
            out_trade_no,
        )
        if not rows:
            raise AlipayOrderStateError("订单不存在")
        order = rows[0]
        status = str(_field(order, "status"))
        if status not in _REFUNDABLE_ORDER_STATUSES:
            raise AlipayOrderStateError(f"订单状态 {status} 不允许退款")
        amount_fen = int(_field(order, "amount_fen") or 0)
        if int(_field(order, "refunded_fen") or 0) >= amount_fen:
            raise AlipayOrderStateError("订单已全额退款")
        # 原路退回用户实际付的钱；没记到实付（amount_missing）时按订单价。
        refund_fen = int(_field(order, "paid_amount_fen") or 0) or amount_fen

        existing = await tx.query_raw(
            """
            SELECT out_request_no, status, amount_fen FROM alipay_refunds
            WHERE out_trade_no = $1 AND status IN ('pending', 'success')
            ORDER BY created_at DESC LIMIT 1
            """,
            out_trade_no,
        )
        if existing:
            row = existing[0]
            out_request_no = str(_field(row, "out_request_no"))
            if str(_field(row, "status")) == STATUS_SUCCESS:
                return {"out_request_no": out_request_no, "status": STATUS_SUCCESS, "replay": True}
            # 重提必须与原请求同金额，否则支付宝会当成另一笔退款。
            refund_fen = int(_field(row, "amount_fen") or refund_fen)
        else:
            out_request_no = _new_out_request_no()
            await tx.execute_raw(
                """
                INSERT INTO alipay_refunds (
                    out_request_no, out_trade_no, user_id, amount_fen, status, reason, actor_id
                )
                VALUES ($1,$2,$3,$4,'pending',$5,$6)
                """,
                out_request_no,
                out_trade_no,
                str(_field(order, "user_id")),
                refund_fen,
                reason,
                actor_id,
            )

    logger.info(
        "alipay refund submitting order=%s actor=%s",
        out_trade_no,
        actor_id[:8],
        extra={
            "event": EVT_PAYMENT_REFUND,
            "provider": catalog.PROVIDER_ALIPAY,
            "out_trade_no": out_trade_no,
            "out_request_no": out_request_no,
        },
    )
    status = await _submit(
        out_trade_no=out_trade_no,
        out_request_no=out_request_no,
        refund_fen=refund_fen,
        reason=reason,
    )
    return {"out_request_no": out_request_no, "status": status, "replay": bool(existing)}


async def _submit(
    *, out_trade_no: str, out_request_no: str, refund_fen: int, reason: str | None
) -> str:
    """调 alipay.trade.refund 并按结果推进退款单。返回推进后的状态。

    明确拒绝落 failed 后原样抛出；不确定的错误记下原因、保持 pending 后抛出。
    """
    biz_content = {
        "out_trade_no": out_trade_no,
        "out_request_no": out_request_no,
        "refund_amount": transport.yuan(refund_fen),
        "refund_reason": (reason or "用户申请退款")[:80],
    }
    try:
        response = await transport.call("alipay.trade.refund", biz_content=biz_content)
    except Exception as exc:
        if isinstance(exc, AlipayUpstreamError) and is_rejected(exc):
            await db.execute_raw(
                """
                UPDATE alipay_refunds
                SET status = 'failed', fail_reason = $2, updated_at = CURRENT_TIMESTAMP
                WHERE out_request_no = $1 AND status = 'pending'
                """,
                out_request_no,
                f"{exc.sub_code or exc.code}"[:200],
            )
        else:
            # 超时 / 5xx / 系统错误 / 应答验签失败：支付宝可能已经退了，保持 pending。
            await _note_uncertain(out_request_no, exc)
        raise

    if response.get("fund_change") == "Y":
        await settle_refund_success(
            out_request_no=out_request_no,
            success_time=transport.parse_time(response.get("gmt_refund_pay")),
            payload=response,
        )
        return STATUS_SUCCESS
    # fund_change=N：这个请求号可能早已退过，也可能还在处理。以退款查询为准；
    # 支付宝已受理，查询失败也不能报"退款失败"，保持 pending 交给 cron。
    try:
        return await query_and_settle_refund(out_request_no, out_trade_no=out_trade_no)
    except Exception as exc:
        await _note_uncertain(out_request_no, exc)
        return STATUS_PENDING


async def _note_uncertain(out_request_no: str, exc: Exception) -> None:
    await db.execute_raw(
        """
        UPDATE alipay_refunds
        SET fail_reason = $2, updated_at = CURRENT_TIMESTAMP
        WHERE out_request_no = $1 AND status = 'pending'
        """,
        out_request_no,
        f"submit_uncertain: {type(exc).__name__}"[:200],
    )


async def query_and_settle_refund(out_request_no: str, *, out_trade_no: str) -> str:
    """按请求号查退款结果：成功就收尾，否则保持 pending。返回当前状态。"""
    response = await transport.call(
        "alipay.trade.fastpay.refund.query",
        biz_content={"out_trade_no": out_trade_no, "out_request_no": out_request_no},
    )
    if response.get("refund_status") != _REFUND_SUCCESS:
        # 没有这个字段表示支付宝没收到或还没处理完，不能据此判失败。
        return STATUS_PENDING
    await settle_refund_success(
        out_request_no=out_request_no,
        success_time=transport.parse_time(response.get("gmt_refund_pay")),
        payload=response,
    )
    return STATUS_SUCCESS


async def reconcile_pending_refunds(*, limit: int = 50) -> dict[str, int]:
    """扫描卡在 pending 的退款单：先查，没成功就用原请求号重提。

    重提是安全的：支付宝对同一 out_request_no 只退一次。查询结果为"未收到"时
    不重提的话，提交时就没送达的退款会永远卡住。
    """
    rows = await db.query_raw(
        """
        SELECT out_request_no, out_trade_no, amount_fen, reason FROM alipay_refunds
        WHERE status = 'pending'
          AND updated_at < CURRENT_TIMESTAMP - make_interval(mins => 2)
        ORDER BY updated_at ASC
        LIMIT $1
        """,
        limit,
    )
    counts = {"scanned": len(rows), "settled": 0, "pending": 0, "failed": 0}
    for row in rows:
        out_request_no = str(_field(row, "out_request_no"))
        out_trade_no = str(_field(row, "out_trade_no"))
        try:
            status = await query_and_settle_refund(out_request_no, out_trade_no=out_trade_no)
            if status == STATUS_PENDING:
                status = await _submit(
                    out_trade_no=out_trade_no,
                    out_request_no=out_request_no,
                    refund_fen=int(_field(row, "amount_fen") or 0),
                    reason=_field(row, "reason"),
                )
            counts["settled" if status == STATUS_SUCCESS else "pending"] += 1
        except Exception as exc:  # 单笔失败不中断整批
            counts["failed"] += 1
            logger.warning(
                "alipay refund reconcile failed refund=%s err=%s",
                out_request_no,
                type(exc).__name__,
                extra={"event": "alipay_refund_reconcile_failed"},
            )
        # 无论结果都推后 updated_at，避免同一批卡住扫描窗口。
        try:
            await db.execute_raw(
                "UPDATE alipay_refunds SET updated_at = CURRENT_TIMESTAMP "
                "WHERE out_request_no = $1 AND status = 'pending'",
                out_request_no,
            )
        except Exception:
            logger.exception("alipay refund touch failed refund=%s", out_request_no)
    return counts


async def apply_refund_notification(params: Mapping[str, Any]) -> dict[str, Any]:
    """处理带 ``out_biz_no`` 的 trade_status_sync（退款通知）。

    ``out_biz_no`` 是这笔退款的请求号：后台发起的就是我方的 AR 单号，
    ``settle_refund_success`` 幂等回放；在支付宝商家平台直接退的款我方没有这张
    退款单，先按通知补建再回收权益（与微信 `_adopt_external_refund` 同一做法）。

    只收回**全额**退款：``refund_fee`` 是这笔交易累计已退金额，全额退款后支付宝
    还会把交易置 TRADE_CLOSED。部分退款不符合内测规则（一律全额退），整单收回
    权益也不对，只留审计，由后台异常汇总人工处理。
    """
    out_trade_no = params.get("out_trade_no")
    out_biz_no = params.get("out_biz_no")
    if not isinstance(out_trade_no, str) or not out_trade_no:
        return {"status": "ignored"}
    if not isinstance(out_biz_no, str) or not out_biz_no:
        return {"status": "ignored"}
    refund_fen = transport.fen_from_yuan(params.get("refund_fee"))

    async with db.tx() as tx:
        rows = await tx.query_raw(
            """
            SELECT amount_fen, paid_amount_fen FROM alipay_orders
            WHERE out_trade_no = $1
            FOR UPDATE
            """,
            out_trade_no,
        )
        if not rows:
            return {"status": "unknown_order"}
        order = rows[0]
        paid_fen = int(_field(order, "paid_amount_fen") or 0) or int(
            _field(order, "amount_fen") or 0
        )
        full = params.get("trade_status") == _TRADE_CLOSED or (
            refund_fen is not None and refund_fen >= paid_fen
        )
        if not full:
            logger.warning(
                "alipay partial refund not adopted order=%s",
                out_trade_no,
                extra={
                    "event": EVT_PAYMENT_REFUND,
                    "provider": catalog.PROVIDER_ALIPAY,
                    "out_trade_no": out_trade_no,
                    "out_request_no": out_biz_no,
                },
            )
            return {"status": "partial_refund_unhandled"}
        # 同一订单只允许一张进行中的退款单（部分唯一索引）。交易已被商家平台全额
        # 退掉，我方那张 pending 不可能再退成功：先作废，否则补建会撞索引。
        await tx.execute_raw(
            """
            UPDATE alipay_refunds
            SET status = 'failed', fail_reason = 'superseded_by_platform_refund',
                updated_at = CURRENT_TIMESTAMP
            WHERE out_trade_no = $1 AND out_request_no <> $2 AND status = 'pending'
            """,
            out_trade_no,
            out_biz_no,
        )
        await tx.execute_raw(
            """
            INSERT INTO alipay_refunds (
                out_request_no, out_trade_no, user_id, amount_fen, status, reason, actor_id
            )
            SELECT $1, o.out_trade_no, o.user_id, COALESCE($2::int, o.amount_fen),
                   'pending', 'merchant_platform', NULL
            FROM alipay_orders o
            WHERE o.out_trade_no = $3
            ON CONFLICT DO NOTHING
            """,
            out_biz_no,
            refund_fen if refund_fen and refund_fen > 0 else None,
            out_trade_no,
        )

    return await settle_refund_success(
        out_request_no=out_biz_no,
        success_time=transport.parse_time(params.get("gmt_refund")),
        payload=dict(params),
    )


async def settle_refund_success(
    *,
    out_request_no: str,
    success_time: datetime | None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """幂等回收：扣回钞票 / 重算 VIP，并把订单置 refunded。"""
    payload_json = json.dumps(_safe_payload(payload or {}), ensure_ascii=False)
    async with db.tx() as tx:
        rows = await tx.query_raw(
            """
            SELECT r.out_trade_no, r.user_id, r.amount_fen, r.status,
                   o.ticket_amount, o.vip_days, o.status AS order_status
            FROM alipay_refunds r
            JOIN alipay_orders o ON o.out_trade_no = r.out_trade_no
            WHERE r.out_request_no = $1
            FOR UPDATE OF r, o
            """,
            out_request_no,
        )
        if not rows:
            return {"status": "unknown_refund"}
        row = rows[0]
        if str(_field(row, "status")) == STATUS_SUCCESS:
            return {"status": STATUS_SUCCESS, "replay": True}

        out_trade_no = str(_field(row, "out_trade_no"))
        user_id = str(_field(row, "user_id"))
        amount_fen = int(_field(row, "amount_fen") or 0)
        # 只有发放过的订单才有权益可回收；failed 订单（钱收了没发货）只退钱。
        was_granted = str(_field(row, "order_status")) == "granted"
        ticket_amount = int(_field(row, "ticket_amount") or 0) if was_granted else 0
        vip_days = int(_field(row, "vip_days") or 0) if was_granted else 0

        if ticket_amount > 0:
            await _reverse_tickets(
                tx,
                user_id=user_id,
                amount=ticket_amount,
                out_request_no=out_request_no,
                out_trade_no=out_trade_no,
            )

        await tx.execute_raw(
            """
            UPDATE alipay_refunds
            SET status = 'success', success_time = COALESCE($2::timestamp, CURRENT_TIMESTAMP),
                fail_reason = NULL, raw_payload = $3::jsonb, updated_at = CURRENT_TIMESTAMP
            WHERE out_request_no = $1
            """,
            out_request_no,
            _naive(success_time),
            payload_json,
        )
        await tx.execute_raw(
            """
            UPDATE alipay_orders
            SET status = 'refunded', refunded_fen = LEAST(amount_fen, refunded_fen + $2),
                refunded_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
            WHERE out_trade_no = $1
            """,
            out_trade_no,
            amount_fen,
        )
        if vip_days > 0:
            # 订单已不是 granted，entitlements 会把这段天数排除后重算 vip_until。
            await recompute_vip_entitlements(user_id, client=tx, clear_lapse=False)

    logger.info(
        "alipay refund settled refund=%s",
        out_request_no,
        extra={
            "event": EVT_PAYMENT_REFUND,
            "provider": catalog.PROVIDER_ALIPAY,
            "out_request_no": out_request_no,
            "out_trade_no": out_trade_no,
            "user_id": user_id,
        },
    )
    return {"status": STATUS_SUCCESS, "replay": False}


async def _reverse_tickets(
    tx: Any,
    *,
    user_id: str,
    amount: int,
    out_request_no: str,
    out_trade_no: str,
) -> None:
    """退款反向扣钞票，floor 0，source_id=out_request_no 做幂等。

    与微信 `refunds._reverse_tickets` 同一套做法：用户可能已把钞票花掉，扣到 0
    为止，实际扣减量落 ledger（delta 可能小于 amount），差额由后台看流水处理。
    """
    dup = await tx.query_raw(
        "SELECT 1 FROM wallet_ledger WHERE source = $1 AND source_id = $2 LIMIT 1",
        catalog.SOURCE_ALIPAY_REFUND,
        out_request_no,
    )
    if dup:
        return
    locked = await tx.query_raw(
        "SELECT ticket_balance FROM user_wallets WHERE user_id = $1 FOR UPDATE",
        user_id,
    )
    if not locked:
        return
    current = int(_field(locked[0], "ticket_balance", 0) or 0)
    new_balance = max(0, current - wallet.ticket_subunits(amount))
    rows = await tx.query_raw(
        """
        UPDATE user_wallets SET ticket_balance = $2, updated_at = CURRENT_TIMESTAMP
        WHERE user_id = $1
        RETURNING ticket_balance, point_balance, achievement_points_synced
        """,
        user_id,
        new_balance,
    )
    balance = wallet.wallet_balances(rows[0])
    await wallet._record_ledger(  # noqa: SLF001 (同项目跨模块复用，见微信 / Apple 侧)
        user_id=user_id,
        currency="ticket",
        delta=new_balance - current,
        balance_after=balance["ticket_balance"],
        source=catalog.SOURCE_ALIPAY_REFUND,
        source_id=out_request_no,
        metadata={"out_trade_no": out_trade_no, "reason": "alipay_refund"},
        client=tx,
    )
