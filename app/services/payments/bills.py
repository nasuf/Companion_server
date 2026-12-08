"""微信 / 支付宝官方对账单核对：T+1 日账单 vs 我方订单与退款单。

只产生核对结果与差异（`payment_bill_runs` / `payment_bill_diffs`），**不改订单、
不发起退款、不写钱包**：账单与我方记录对不上时，到底是哪边错要人看。

两个渠道各自负责下载与解析（`wechat/bills.py`、`alipay/bills.py`），产出同一种
`BillEntry`；核对与落库在这里，口径一致。

账单日按北京时间切分；我方 success_time 存的是 UTC naive，比较时换算窗口。
账单只能拿三个月内的（微信官方限制），后台手动重核也限制在这个范围。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Awaitable, Callable

from app.db import db
from app.services.payments import audit

logger = logging.getLogger(__name__)

_CST = timezone(timedelta(hours=8))

RUN_OK = "ok"
RUN_NO_BILL = "no_bill"
RUN_PENDING = "pending"
RUN_FAILED = "failed"

# 渠道说"没有账单"但我方当天有成交：可能只是账单还没生成，先重试这么多次
# 再把我方记录记成"账单里没有"。
_NO_BILL_RETRIES = 2
_NO_BILL_YET = "no_bill_yet"
MAX_BILL_AGE_DAYS = 90

# 我方视为"钱已到账"的订单状态（failed = 收款未发货，也是收了钱）。
_PAID_STATUSES = ("paid", "granted", "refunded", "failed")
_PAID_SQL = "('paid', 'granted', 'refunded', 'failed')"


class BillFormatError(Exception):
    """账单文件结构不符合预期（缺列、列数不对、哈希不符）。宁可整份失败也不跳行。"""


class BillNotReady(Exception):
    """渠道明确说账单还在生成（微信 STATEMENT_CREATING）。"""


@dataclass(frozen=True)
class BillEntry:
    kind: str  # payment | refund
    out_trade_no: str
    provider_trade_no: str | None
    refund_no: str | None
    amount_fen: int
    fee_fen: int = 0


@dataclass(frozen=True)
class BillChannel:
    key: str  # wechat_pay | alipay，落库用
    audit: audit.Channel
    # 返回 None 表示渠道说这天没有账单。
    fetch: Callable[[date], Awaitable[list[BillEntry] | None]]
    # 退款行按哪一天进账单（SQL 表达式，取最早 / 最晚）：支付宝按退款完成时间；微信官方
    # 没写清是申请日还是成功日，只把申请与成功都落在同一天的退款算作"应在当天账单里"，
    # 跨零点的那一小撮不报"账单里没有"，避免误报。
    refund_day_first: str
    refund_day_last: str


def _channel(key: str) -> BillChannel:
    # 延迟导入：渠道模块依赖本模块的 BillEntry。
    if key == "wechat_pay":
        from app.services.payments.wechat import bills as wechat_bills

        return BillChannel(
            key,
            audit.WECHAT,
            wechat_bills.fetch_trade_bill,
            refund_day_first="LEAST(created_at, success_time)",
            refund_day_last="GREATEST(created_at, success_time)",
        )
    if key == "alipay":
        from app.services.payments.alipay import bills as alipay_bills

        return BillChannel(
            key,
            audit.ALIPAY,
            alipay_bills.fetch_trade_bill,
            refund_day_first="success_time",
            refund_day_last="success_time",
        )
    raise ValueError(f"unknown bill channel: {key}")


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def fen(value: str | None) -> int:
    """账单里的元金额 → 分（取绝对值，正负号由业务类型决定）。

    微信手续费有 5 位小数（``0.00600``），四舍五入到分；空串按 0。
    """
    text = (value or "").strip().lstrip("`").replace(",", "")
    if not text:
        return 0
    try:
        amount = Decimal(text)
    except InvalidOperation as exc:
        raise BillFormatError(f"金额格式不对: {text[:20]}") from exc
    return int((abs(amount) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def column_index(header: list[str], names: dict[str, tuple[str, ...]]) -> dict[str, int]:
    """按列名定位（渠道允许商户调整列顺序）。``names`` 每项按顺序取第一个存在的列名；
    以 ``?`` 开头的键是可选列，缺失时不报错。"""
    normalized = [
        cell.strip().replace("（元）", "").replace("(元)", "") for cell in header
    ]
    found: dict[str, int] = {}
    missing: list[str] = []
    for key, candidates in names.items():
        optional = key.startswith("?")
        for candidate in candidates:
            if candidate in normalized:
                found[key.lstrip("?")] = normalized.index(candidate)
                break
        else:
            if not optional:
                missing.append(candidates[0])
    if missing:
        raise BillFormatError(f"账单缺少列: {', '.join(missing)}")
    return found


def default_bill_dates(today: date | None = None, *, days: int = 3) -> list[date]:
    """cron 每次核对的账单日：昨天往前 ``days`` 天（账单 T+1 生成，迟到的补核）。"""
    today = today or datetime.now(_CST).date()
    return [today - timedelta(days=offset) for offset in range(1, days + 1)]


def validate_bill_date(bill_date: date, today: date | None = None) -> None:
    today = today or datetime.now(_CST).date()
    if bill_date >= today:
        raise ValueError("只能核对昨天及以前的账单")
    if bill_date < today - timedelta(days=MAX_BILL_AGE_DAYS):
        raise ValueError(f"渠道只提供 {MAX_BILL_AGE_DAYS} 天内的账单")


def _utc_window(bill_date: date) -> tuple[datetime, datetime]:
    """北京时间账单日 → 我方 UTC naive 时间窗 [start, end)。"""
    start = datetime.combine(bill_date, time.min, tzinfo=_CST).astimezone(timezone.utc)
    return start.replace(tzinfo=None), (start + timedelta(days=1)).replace(tzinfo=None)


@dataclass(frozen=True)
class _Diff:
    kind: str
    ref: str
    out_trade_no: str | None
    bill_amount_fen: int | None = None
    our_amount_fen: int | None = None
    our_status: str | None = None
    detail: str | None = None


async def _compare(channel: BillChannel, bill_date: date, entries: list[BillEntry]) -> list[_Diff]:
    c = channel.audit
    start, end = _utc_window(bill_date)
    payments: dict[str, BillEntry] = {}
    refunds: dict[str, BillEntry] = {}
    diffs: list[_Diff] = []
    for entry in entries:
        # 没有退款单号的退款行（理论上不会有）按订单号归档，照样报"我方没有这张退款单"。
        bucket, key = (
            (payments, entry.out_trade_no)
            if entry.kind == "payment"
            else (refunds, entry.refund_no or f"{entry.out_trade_no}:refund")
        )
        if key in bucket:
            diffs.append(_Diff("duplicate_in_bill", f"{entry.kind}:{key}", entry.out_trade_no))
            continue
        bucket[key] = entry

    orders = await db.query_raw(
        f"""
        SELECT out_trade_no, status, COALESCE(paid_amount_fen, amount_fen) AS amount_fen,
               (status IN {_PAID_SQL} AND success_time >= $2::timestamp
                AND success_time < $3::timestamp) AS paid_that_day
        FROM {c.orders}
        WHERE out_trade_no = ANY($1::text[])
           OR (status IN {_PAID_SQL}
               AND success_time >= $2::timestamp AND success_time < $3::timestamp)
        """,
        list(payments),
        start,
        end,
    )
    ours = {str(_field(row, "out_trade_no")): row for row in orders}
    for out_trade_no, entry in payments.items():
        row = ours.get(out_trade_no)
        if row is None:
            diffs.append(_Diff("unknown_order", out_trade_no, out_trade_no, entry.amount_fen,
                               detail=entry.provider_trade_no))
            continue
        status = str(_field(row, "status"))
        amount = int(_field(row, "amount_fen") or 0)
        if status not in _PAID_STATUSES:
            diffs.append(_Diff("not_recorded", out_trade_no, out_trade_no, entry.amount_fen,
                               amount, status))
        elif amount != entry.amount_fen:
            diffs.append(_Diff("amount_mismatch", out_trade_no, out_trade_no, entry.amount_fen,
                               amount, status))
    for out_trade_no, row in ours.items():
        if _field(row, "paid_that_day") and out_trade_no not in payments:
            diffs.append(_Diff("missing_in_bill", out_trade_no, out_trade_no, None,
                               int(_field(row, "amount_fen") or 0), str(_field(row, "status"))))

    first, last = channel.refund_day_first, channel.refund_day_last
    refund_rows = await db.query_raw(
        f"""
        SELECT {c.refund_no} AS refund_no, out_trade_no, status, amount_fen,
               (status = 'success' AND {first} >= $2::timestamp
                AND {last} < $3::timestamp) AS refunded_that_day
        FROM {c.refunds}
        WHERE {c.refund_no} = ANY($1::text[])
           OR (status = 'success' AND {first} >= $2::timestamp AND {last} < $3::timestamp)
        """,
        list(refunds),
        start,
        end,
    )
    our_refunds = {str(_field(row, "refund_no")): row for row in refund_rows}
    for refund_no, entry in refunds.items():
        row = our_refunds.get(refund_no)
        if row is None:
            # 多为商家平台上的部分退款：我方不自动收回，需人工处理。
            diffs.append(_Diff("unknown_refund", refund_no, entry.out_trade_no, entry.amount_fen))
            continue
        status = str(_field(row, "status"))
        amount = int(_field(row, "amount_fen") or 0)
        if status != "success":
            diffs.append(_Diff("refund_not_recorded", refund_no, entry.out_trade_no,
                               entry.amount_fen, amount, status))
        elif amount != entry.amount_fen:
            diffs.append(_Diff("refund_amount_mismatch", refund_no, entry.out_trade_no,
                               entry.amount_fen, amount, status))
    for refund_no, row in our_refunds.items():
        if _field(row, "refunded_that_day") and refund_no not in refunds:
            diffs.append(_Diff("refund_missing_in_bill", refund_no, _field(row, "out_trade_no"),
                               None, int(_field(row, "amount_fen") or 0), "success"))
    return diffs


async def _has_activity(channel: BillChannel, bill_date: date) -> bool:
    """我方这天有没有成交或退款：渠道说"没账单"时用来判断该不该等。"""
    c = channel.audit
    start, end = _utc_window(bill_date)
    rows = await db.query_raw(
        f"""
        SELECT EXISTS (
            SELECT 1 FROM {c.orders}
            WHERE status IN {_PAID_SQL}
              AND success_time >= $1::timestamp AND success_time < $2::timestamp
        ) OR EXISTS (
            SELECT 1 FROM {c.refunds}
            WHERE status = 'success'
              AND {channel.refund_day_first} >= $1::timestamp
              AND {channel.refund_day_last} < $2::timestamp
        ) AS active
        """,
        start,
        end,
    )
    return bool(rows and _field(rows[0], "active"))


async def _save_run(
    channel: BillChannel,
    bill_date: date,
    *,
    status: str,
    entries: list[BillEntry] | None = None,
    diffs: list[_Diff] | None = None,
    error: str | None = None,
) -> None:
    """落核对结果。差异整批替换：重核后消失的未处理差异自动关掉，已标记处理的保留。"""
    entries = entries or []
    payments = [e for e in entries if e.kind == "payment"]
    refunds = [e for e in entries if e.kind == "refund"]
    async with db.tx() as tx:
        if diffs is not None:
            await tx.execute_raw(
                "DELETE FROM payment_bill_diffs"
                " WHERE channel = $1 AND bill_date = $2::date AND resolved_at IS NULL",
                channel.key,
                bill_date.isoformat(),
            )
            for diff in diffs:
                await tx.execute_raw(
                    """
                    INSERT INTO payment_bill_diffs (
                        channel, bill_date, kind, ref, out_trade_no, bill_amount_fen,
                        our_amount_fen, our_status, detail
                    )
                    VALUES ($1, $2::date, $3, $4, $5, $6, $7, $8, $9)
                    ON CONFLICT (channel, bill_date, kind, ref) DO NOTHING
                    """,
                    channel.key,
                    bill_date.isoformat(),
                    diff.kind,
                    diff.ref,
                    diff.out_trade_no,
                    diff.bill_amount_fen,
                    diff.our_amount_fen,
                    diff.our_status,
                    diff.detail,
                )
        await tx.execute_raw(
            """
            INSERT INTO payment_bill_runs (
                channel, bill_date, status, payment_count, payment_fen, refund_count,
                refund_fen, fee_fen, diff_count, error, attempts
            )
            VALUES ($1, $2::date, $3, $4, $5, $6, $7, $8, $9, $10, 1)
            ON CONFLICT (channel, bill_date) DO UPDATE SET
                status = EXCLUDED.status, payment_count = EXCLUDED.payment_count,
                payment_fen = EXCLUDED.payment_fen, refund_count = EXCLUDED.refund_count,
                refund_fen = EXCLUDED.refund_fen, fee_fen = EXCLUDED.fee_fen,
                diff_count = EXCLUDED.diff_count, error = EXCLUDED.error,
                attempts = CASE
                    WHEN payment_bill_runs.status = EXCLUDED.status
                     AND payment_bill_runs.error IS NOT DISTINCT FROM EXCLUDED.error
                    THEN payment_bill_runs.attempts + 1 ELSE 1 END,
                checked_at = CURRENT_TIMESTAMP
            """,
            channel.key,
            bill_date.isoformat(),
            status,
            len(payments),
            sum(e.amount_fen for e in payments),
            len(refunds),
            sum(e.amount_fen for e in refunds),
            sum(e.fee_fen for e in payments) - sum(e.fee_fen for e in refunds),
            len(diffs or []),
            error,
        )


async def _no_bill_retries(channel: BillChannel, bill_date: date) -> int:
    """连续几次"渠道说没账单、我方有成交"（中间夹了下载失败等其他结果就从头算）。"""
    rows = await db.query_raw(
        "SELECT attempts FROM payment_bill_runs WHERE channel = $1 AND bill_date = $2::date"
        " AND status = $3 AND error = $4",
        channel.key,
        bill_date.isoformat(),
        RUN_PENDING,
        _NO_BILL_YET,
    )
    return int(_field(rows[0], "attempts") or 0) if rows else 0


async def reconcile_bill_date(channel_key: str, bill_date: date) -> dict[str, Any]:
    """下载一天的账单并核对。返回 ``{"status", "diff_count"}``；下载 / 解析失败也落一条
    failed 记录（带原因）再抛出，后台能看到哪天没核上。"""
    channel = _channel(channel_key)
    try:
        entries = await channel.fetch(bill_date)
    except BillNotReady:
        await _save_run(channel, bill_date, status=RUN_PENDING, error="statement_creating")
        return {"status": RUN_PENDING, "diff_count": 0}
    except Exception as exc:
        await _save_run(
            channel, bill_date, status=RUN_FAILED, error=f"{type(exc).__name__}: {exc}"[:500]
        )
        raise

    if entries is None:
        if not await _has_activity(channel, bill_date):
            await _save_run(channel, bill_date, status=RUN_NO_BILL, diffs=[])
            return {"status": RUN_NO_BILL, "diff_count": 0}
        # 我方有成交、渠道却说没账单：先当作还没生成，重试几次后按空账单核对，
        # 我方这天的每一笔都会记成"账单里没有"。
        if await _no_bill_retries(channel, bill_date) < _NO_BILL_RETRIES:
            await _save_run(channel, bill_date, status=RUN_PENDING, error=_NO_BILL_YET)
            return {"status": RUN_PENDING, "diff_count": 0}
        entries = []

    diffs = await _compare(channel, bill_date, entries)
    await _save_run(channel, bill_date, status=RUN_OK, entries=entries, diffs=diffs)
    if diffs:
        logger.warning(
            "payment bill diffs channel=%s date=%s count=%s",
            channel.key,
            bill_date.isoformat(),
            len(diffs),
            extra={"event": "payment_bill_diff", "channel": channel.key, "count": len(diffs)},
        )
    return {"status": RUN_OK, "diff_count": len(diffs)}


async def reconcile_recent(channel_key: str, *, today: date | None = None) -> dict[str, int]:
    """cron 入口：最近几天里还没核成（没跑过 / pending / failed）的账单日逐天核对。"""
    dates = default_bill_dates(today)
    rows = await db.query_raw(
        "SELECT bill_date FROM payment_bill_runs"
        " WHERE channel = $1 AND bill_date = ANY($2::date[]) AND status IN ('ok', 'no_bill')",
        channel_key,
        [d.isoformat() for d in dates],
    )
    done = {_as_date(_field(row, "bill_date")) for row in rows}
    counts = {"checked": 0, "diffs": 0, "pending": 0, "failed": 0}
    for bill_date in dates:
        if bill_date in done:
            continue
        try:
            result = await reconcile_bill_date(channel_key, bill_date)
        except Exception:
            counts["failed"] += 1
            logger.exception("payment bill reconcile failed channel=%s", channel_key)
            continue
        counts["pending" if result["status"] == RUN_PENDING else "checked"] += 1
        counts["diffs"] += result["diff_count"]
    return counts


def _as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value:
        return date.fromisoformat(value[:10])
    return None


# ── 后台查询 ───────────────────────────────────────────────────


def _iso(value: Any) -> str | None:
    if isinstance(value, str):
        return value or None
    return value.isoformat() if hasattr(value, "isoformat") else None


async def list_bills(channel_key: str, *, include_resolved: bool = False) -> dict[str, Any]:
    """最近 30 个账单日的核对结果 + 差异明细（默认只看未处理的）。"""
    runs = await db.query_raw(
        """
        SELECT bill_date, status, payment_count, payment_fen, refund_count, refund_fen,
               fee_fen, diff_count, error, attempts, checked_at
        FROM payment_bill_runs
        WHERE channel = $1
        ORDER BY bill_date DESC
        LIMIT 30
        """,
        channel_key,
    )
    diffs = await db.query_raw(
        """
        SELECT id, bill_date, kind, ref, out_trade_no, bill_amount_fen, our_amount_fen,
               our_status, detail, resolved_at, resolved_by, resolution_note, created_at
        FROM payment_bill_diffs
        WHERE channel = $1 AND ($2::boolean OR resolved_at IS NULL)
        ORDER BY bill_date DESC, created_at DESC
        LIMIT 200
        """,
        channel_key,
        include_resolved,
    )
    return {
        "runs": [
            {
                "bill_date": str(_as_date(_field(row, "bill_date"))),
                "status": str(_field(row, "status")),
                "payment_count": int(_field(row, "payment_count") or 0),
                "payment_fen": int(_field(row, "payment_fen") or 0),
                "refund_count": int(_field(row, "refund_count") or 0),
                "refund_fen": int(_field(row, "refund_fen") or 0),
                "fee_fen": int(_field(row, "fee_fen") or 0),
                "diff_count": int(_field(row, "diff_count") or 0),
                "error": _field(row, "error"),
                "attempts": int(_field(row, "attempts") or 0),
                "checked_at": _iso(_field(row, "checked_at")) or "",
            }
            for row in runs
        ],
        "diffs": [
            {
                "id": str(_field(row, "id")),
                "bill_date": str(_as_date(_field(row, "bill_date"))),
                "kind": str(_field(row, "kind")),
                "ref": str(_field(row, "ref")),
                "out_trade_no": _field(row, "out_trade_no"),
                "bill_amount_fen": _field(row, "bill_amount_fen"),
                "our_amount_fen": _field(row, "our_amount_fen"),
                "our_status": _field(row, "our_status"),
                "detail": _field(row, "detail"),
                "resolved_at": _iso(_field(row, "resolved_at")),
                "resolved_by": _field(row, "resolved_by"),
                "resolution_note": _field(row, "resolution_note"),
            }
            for row in diffs
        ],
    }


async def resolve_diff(channel_key: str, diff_id: str, *, actor_id: str, note: str | None) -> bool:
    """标记差异已人工处理。只改差异记录本身，不碰订单 / 退款 / 钱包。"""
    count = await db.execute_raw(
        """
        UPDATE payment_bill_diffs
        SET resolved_at = CURRENT_TIMESTAMP, resolved_by = $3, resolution_note = $4
        WHERE id = $1 AND channel = $2 AND resolved_at IS NULL
        """,
        diff_id,
        channel_key,
        actor_id,
        note,
    )
    return bool(count)
