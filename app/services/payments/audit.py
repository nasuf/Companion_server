"""微信 / 支付宝订单的后台审计查询：单笔订单详情与异常汇总（只读）。

两个渠道的订单、通知、退款三张表结构平行（见 `wechat/` 与 `alipay/` 的迁移），
写入逻辑刻意分开写；这里只做只读查询，用 `Channel` 描述表名与列名差异，同一套
SQL 跑两个渠道，后台两页看到的口径一致。

表名、列名都来自下面的常量，不来自请求参数，拼进 SQL 是安全的。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from app.db import db
from app.services import wallet

_EXCEPTION_LIMIT = 50


@dataclass(frozen=True)
class Channel:
    orders: str
    notifications: str
    refunds: str
    notification_kind: str  # 通知表里的事件类型列
    refund_no: str  # 退款表里我方退款单号列
    provider_refund_no: str  # 退款表里渠道侧退款单号（SQL 表达式）
    # 退款通知里的退款单号（SQL 表达式，n = 通知表）；非空即退款通知。
    notice_refund_no: str
    ledger_source: str
    ledger_refund_source: str


WECHAT = Channel(
    orders="wechat_pay_orders",
    notifications="wechat_pay_notifications",
    refunds="wechat_pay_refunds",
    notification_kind="event_type",
    refund_no="out_refund_no",
    provider_refund_no="r.refund_id",
    notice_refund_no="n.decoded_payload->>'out_refund_no'",
    ledger_source="wechat_pay",
    ledger_refund_source="wechat_pay_refund",
)

ALIPAY = Channel(
    orders="alipay_orders",
    notifications="alipay_notifications",
    refunds="alipay_refunds",
    notification_kind="trade_status",
    refund_no="out_request_no",
    provider_refund_no="NULL::text",
    notice_refund_no="n.decoded_payload->>'out_biz_no'",
    ledger_source="alipay",
    ledger_refund_source="alipay_refund",
)


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _iso(value: Any) -> str | None:
    # query_raw 把 timestamp 列返回成 ISO 字符串；ORM/测试里可能是 datetime。
    if isinstance(value, str):
        return value or None
    return value.isoformat() if hasattr(value, "isoformat") else None


def _jsonb(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _notification_row(row: Any) -> dict[str, Any]:
    return {
        "notify_id": str(_field(row, "notify_id")),
        "kind": _field(row, "kind"),
        "received_at": _iso(_field(row, "received_at")) or "",
        "processed_at": _iso(_field(row, "processed_at")),
        "process_error": _field(row, "process_error"),
        "payload": _jsonb(_field(row, "decoded_payload")),
    }


def _refund_row(row: Any) -> dict[str, Any]:
    return {
        "refund_no": str(_field(row, "refund_no")),
        "provider_refund_no": _field(row, "provider_refund_no"),
        "amount_fen": int(_field(row, "amount_fen") or 0),
        "status": str(_field(row, "status")),
        "reason": _field(row, "reason"),
        "actor_id": _field(row, "actor_id"),
        "fail_reason": _field(row, "fail_reason"),
        "success_time": _iso(_field(row, "success_time")),
        "payload": _jsonb(_field(row, "raw_payload")),
        "created_at": _iso(_field(row, "created_at")) or "",
        "updated_at": _iso(_field(row, "updated_at")) or "",
    }


async def get_order_detail(channel: Channel, out_trade_no: str) -> dict[str, Any] | None:
    """单笔订单的完整链路：订单原值、全部通知、全部退款尝试、钱包流水。

    订单行用 to_jsonb 整行带出（两渠道列不同，前端按键值展示），去掉付款人
    openid。通知 / 退款 / 流水按时间正序，方便从上往下读一笔钱的经过。
    """
    rows = await db.query_raw(
        f"""
        SELECT to_jsonb(o) - 'openid' - 'id' AS order_json,
               u.username, u.display_name AS nickname
        FROM {channel.orders} o
        LEFT JOIN users u ON u.id = o.user_id
        WHERE o.out_trade_no = $1
        """,
        out_trade_no,
    )
    if not rows:
        return None
    notifications = await db.query_raw(
        f"""
        SELECT notify_id, {channel.notification_kind} AS kind, received_at, processed_at,
               process_error, decoded_payload
        FROM {channel.notifications}
        WHERE out_trade_no = $1
        ORDER BY received_at ASC
        """,
        out_trade_no,
    )
    refund_rows = await db.query_raw(
        f"""
        SELECT r.{channel.refund_no} AS refund_no, {channel.provider_refund_no} AS provider_refund_no,
               r.amount_fen, r.status, r.reason, r.actor_id, r.fail_reason, r.success_time,
               r.raw_payload, r.created_at, r.updated_at
        FROM {channel.refunds} r
        WHERE r.out_trade_no = $1
        ORDER BY r.created_at ASC
        """,
        out_trade_no,
    )
    # 发放流水 source_id = 订单号，退款扣回流水 source_id = 退款单号。
    ledger = await db.query_raw(
        f"""
        SELECT id, currency, delta, balance_after, source, source_id, metadata, created_at
        FROM wallet_ledger
        WHERE (source = $2 AND source_id = $1)
           OR (source = $3 AND source_id IN (
                SELECT {channel.refund_no} FROM {channel.refunds} WHERE out_trade_no = $1))
        ORDER BY created_at ASC
        """,
        out_trade_no,
        channel.ledger_source,
        channel.ledger_refund_source,
    )
    head = rows[0]
    return {
        "order": _jsonb(_field(head, "order_json")),
        "username": _field(head, "username"),
        "nickname": _field(head, "nickname"),
        "notifications": [_notification_row(row) for row in notifications],
        "refunds": [_refund_row(row) for row in refund_rows],
        "ledger": [wallet.ledger_row(row) for row in ledger],
    }


def _exception_sql(channel: Channel) -> dict[str, str]:
    """每类异常一条查询，统一列：ref、out_trade_no、status、detail、at、total。

    ``total`` 是窗口计数，列表只取前 ``_EXCEPTION_LIMIT`` 条时仍能报出总数。
    """
    c = channel
    return {
        # 钱收了、权益没发：paid 是发放中途崩，failed 是校验不过（金额 / 体验价）待退款。
        "paid_not_granted": f"""
            SELECT o.out_trade_no AS ref, o.out_trade_no, o.status,
                   o.fail_reason AS detail, o.updated_at AS at, COUNT(*) OVER () AS total
            FROM {c.orders} o
            WHERE o.status IN ('paid', 'failed')
            ORDER BY o.updated_at DESC LIMIT $1
        """,
        # 通知处理失败，或收到 10 分钟仍没处理完（进程中途挂）。
        "notification_error": f"""
            SELECT n.notify_id AS ref, n.out_trade_no, n.{c.notification_kind} AS status,
                   COALESCE(n.process_error, 'unprocessed') AS detail, n.received_at AS at,
                   COUNT(*) OVER () AS total
            FROM {c.notifications} n
            WHERE n.processed_at IS NULL
              AND (n.process_error IS NOT NULL
                   OR n.received_at < CURRENT_TIMESTAMP - make_interval(mins => 10))
            ORDER BY n.received_at DESC LIMIT $1
        """,
        # 通知里的订单号不是我方订单：其它业务共用了商户号 / 应用，或伪造。
        "orphan_notification": f"""
            SELECT n.notify_id AS ref, n.out_trade_no, n.{c.notification_kind} AS status,
                   NULL::text AS detail, n.received_at AS at, COUNT(*) OVER () AS total
            FROM {c.notifications} n
            WHERE NOT EXISTS (SELECT 1 FROM {c.orders} o WHERE o.out_trade_no = n.out_trade_no)
            ORDER BY n.received_at DESC LIMIT $1
        """,
        # 超过 30 分钟仍待确认：cron 每轮会查询 / 原号重提，一直卡住要人工看。
        "refund_stuck": f"""
            SELECT r.{c.refund_no} AS ref, r.out_trade_no, r.status,
                   r.fail_reason AS detail, r.created_at AS at, COUNT(*) OVER () AS total
            FROM {c.refunds} r
            WHERE r.status = 'pending'
              AND r.created_at < CURRENT_TIMESTAMP - make_interval(mins => 30)
            ORDER BY r.created_at DESC LIMIT $1
        """,
        # 退款失败且订单至今没退成功：钱还在我方，可能要重新发起。
        # 被商家平台退款顶替的那张不算（订单已有成功的退款单）。
        "refund_failed": f"""
            SELECT r.{c.refund_no} AS ref, r.out_trade_no, r.status,
                   r.fail_reason AS detail, r.updated_at AS at, COUNT(*) OVER () AS total
            FROM {c.refunds} r
            WHERE r.status NOT IN ('pending', 'success')
              AND NOT EXISTS (
                SELECT 1 FROM {c.refunds} s
                WHERE s.out_trade_no = r.out_trade_no AND s.status = 'success')
            ORDER BY r.updated_at DESC LIMIT $1
        """,
        # 渠道推了退款通知，我方却没有对应退款单：部分退款（不自动收回）或补建失败。
        "refund_unmatched": f"""
            SELECT n.notify_id AS ref, n.out_trade_no, n.{c.notification_kind} AS status,
                   {c.notice_refund_no} AS detail, n.received_at AS at,
                   COUNT(*) OVER () AS total
            FROM {c.notifications} n
            WHERE {c.notice_refund_no} IS NOT NULL
              AND EXISTS (SELECT 1 FROM {c.orders} o WHERE o.out_trade_no = n.out_trade_no)
              AND NOT EXISTS (
                SELECT 1 FROM {c.refunds} r WHERE r.{c.refund_no} = {c.notice_refund_no})
            ORDER BY n.received_at DESC LIMIT $1
        """,
    }


async def list_exceptions(channel: Channel) -> dict[str, Any]:
    """异常汇总：每类给总数和最近 ``_EXCEPTION_LIMIT`` 条，后台一页看完要处理的事。"""
    groups: list[dict[str, Any]] = []
    for kind, sql in _exception_sql(channel).items():
        rows = await db.query_raw(sql, _EXCEPTION_LIMIT)
        groups.append(
            {
                "kind": kind,
                "total": int(_field(rows[0], "total") or 0) if rows else 0,
                "items": [
                    {
                        "ref": str(_field(row, "ref") or ""),
                        "out_trade_no": _field(row, "out_trade_no"),
                        "status": _field(row, "status"),
                        "detail": _field(row, "detail"),
                        "at": _iso(_field(row, "at")),
                    }
                    for row in rows
                ],
            }
        )
    return {"groups": groups, "total": sum(group["total"] for group in groups)}
