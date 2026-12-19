"""支付宝 APP 支付下单、查单、到账发放。

幂等地基：`alipay_orders.out_trade_no` 唯一 + 事务内 `FOR UPDATE` 回放。
到账只认服务端下单时写定的 `user_id` / `vip_days` / `ticket_amount`；回调里的
金额只用于**校验**（不等则拒绝发放并留痕），不用于决定发多少。

与微信 `payments/wechat/orders.py` 结构平行、互不调用：两个渠道的状态机相同，
但字段名（trade_no vs transaction_id）与上游语义不同，分开写比抽象一层更好审。
"""

from __future__ import annotations

import json
import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import settings
from app.db import db
from app.observability.events import EVT_PAYMENT_GRANT
from app.services import wallet
from app.services.payments.alipay import catalog, transport
from app.services.payments.alipay.errors import (
    AlipayConfigError,
    AlipayTrialUsedError,
    AlipayUnknownProductError,
)
from app.services.payments import admin_alerts
from app.services.runtime.tasks import fire_background
from app.services.vip import grants as vip_grants
from app.services.vip.entitlements import recompute_vip_entitlements

logger = logging.getLogger(__name__)

STATUS_CREATED = "created"
STATUS_GRANTED = "granted"
STATUS_CLOSED = "closed"
STATUS_REFUNDED = "refunded"
STATUS_FAILED = "failed"

# 支付宝把这两个状态视为"付款成功"（TRADE_FINISHED = 已过退款期的成功交易）。
PAID_TRADE_STATUSES = frozenset({"TRADE_SUCCESS", "TRADE_FINISHED"})

# 不再发放权益的状态：回调重放只回放状态。
# `closed` 刻意不在其中：关单与用户付款存在竞态（我方刚关、用户在旧收银台上
# 付掉），支付宝说成功就是真钱到账，必须照常发放，否则钱收了货没发。
_NO_GRANT_STATUSES = frozenset({STATUS_GRANTED, STATUS_REFUNDED, STATUS_FAILED})

# 下单后多久过期：作为 time_expire 传给支付宝，过了这个点收银台就付不了。
# 关单 cron 的阈值（reconcile.CLOSE_AFTER_MINUTES）必须大于它。
ORDER_TTL_MINUTES = 15


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _naive(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


def _new_out_trade_no() -> str:
    """商户订单号：AL 前缀 + UTC 时间 + 随机。<= 64，仅字母数字（支付宝允许下划线，但不用）。

    前缀与微信的 BS 区分，后台/对账时一眼看出渠道。
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"AL{stamp}{secrets.token_hex(6).upper()}"


# 落库/审计前的脱敏白名单：只留排查需要的字段，不存买家账号等个人信息
# （buyer_logon_id 是脱敏后的手机号/邮箱，仍属个人信息，一律不存）。
_SAFE_FIELDS = frozenset(
    {
        "app_id",
        "auth_app_id",
        "seller_id",
        "out_trade_no",
        "trade_no",
        "trade_status",
        "total_amount",
        "receipt_amount",
        "buyer_pay_amount",
        "refund_fee",
        "out_biz_no",
        "gmt_create",
        "gmt_payment",
        "gmt_refund",
        "gmt_close",
        "notify_type",
        "notify_id",
        "notify_time",
    }
)


def safe_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key in _SAFE_FIELDS}


async def _trial_unavailable(user_id: str) -> bool:
    """与 catalog 页同一判据：体验已下架、用过体验价或当前已是 VIP 都不能买。"""
    if not wallet.VIP_TRIAL_ON_SALE:
        return True
    rows = await db.query_raw(
        "SELECT vip_trial_used, vip_until FROM user_wallets WHERE user_id = $1",
        user_id,
    )
    return bool(rows) and not wallet.vip_trial_available_from_row(rows[0])


def _notify_url() -> str:
    url = settings.alipay_notify_url.strip()
    if not url:
        raise AlipayConfigError("ALIPAY_NOTIFY_URL 未配置")
    return url


async def create_order(*, user_id: str, product_id: str) -> dict[str, Any]:
    """下单：服务端定价 → 落 created 订单 → 本地签名 orderStr → 交给 App 拉起支付宝。

    APP 支付的下单接口是"签名数据准备"，不请求网关：支付宝侧的交易在用户
    打开收银台时才创建。所以这里没有"上游拒单"分支；签名失败（配置错误）
    时订单直接关掉，不留给对账 cron 去查一个支付宝侧根本不存在的交易。
    """
    product = catalog.product_for(product_id)
    if product is None:
        raise AlipayUnknownProductError(product_id)
    if product.product_id == catalog.TRIAL_PRODUCT_ID and await _trial_unavailable(user_id):
        raise AlipayTrialUsedError("体验价每个账号仅限一次")

    # 配置在落订单前检查：缺配置时不产生一条注定付不了的订单行。
    app_id = settings.alipay_app_id.strip()
    if not app_id:
        raise AlipayConfigError("ALIPAY_APP_ID 未配置")
    notify_url = _notify_url()

    await wallet.ensure_wallet(user_id)
    out_trade_no = _new_out_trade_no()
    expire_at = datetime.now(timezone.utc) + timedelta(minutes=ORDER_TTL_MINUTES)

    await db.execute_raw(
        """
        INSERT INTO alipay_orders (
            out_trade_no, app_id, seller_id, user_id, product_id, product_title,
            kind, amount_fen, vip_days, ticket_amount, status
        )
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,'created')
        """,
        out_trade_no,
        app_id,
        settings.alipay_seller_id.strip() or None,
        user_id,
        product.product_id,
        product.title,
        product.kind,
        product.price_fen,
        product.vip_days,
        product.ticket_amount,
    )

    biz_content = {
        "out_trade_no": out_trade_no,
        "total_amount": transport.yuan(product.price_fen),
        # subject 不能含 / = &（官方约束）；商品名是代码常量，不含这些字符。
        "subject": f"伴生 · {product.title}",
        "product_code": "QUICK_MSECURITY_PAY",
        "time_expire": transport.format_time(expire_at),
    }
    try:
        order_string = transport.build_app_pay_order_string(
            biz_content=biz_content, notify_url=notify_url
        )
    except Exception:
        await mark_order_closed(out_trade_no, reason="order_string_sign_failed")
        raise

    logger.info(
        "alipay order created user=%s product=%s",
        user_id[:8],
        product.product_id,
        extra={
            "event": "alipay_order_created",
            "user_id": user_id,
            "out_trade_no": out_trade_no,
            "product_id": product.product_id,
        },
    )
    return {
        "out_trade_no": out_trade_no,
        "amount_fen": product.price_fen,
        "order_string": order_string,
        # 沙箱订单要用沙箱环境拉起（客户端 SDK 的 EnvUtils.setEnv）。
        "sandbox": settings.alipay_use_sandbox,
    }


async def find_order(out_trade_no: str) -> dict[str, Any] | None:
    rows = await db.query_raw(
        """
        SELECT out_trade_no, user_id, product_id, product_title, status,
               amount_fen, paid_amount_fen, vip_days, ticket_amount, app_id,
               seller_id, trade_no, trade_status, success_time, granted_at,
               refunded_fen, fail_reason, created_at
        FROM alipay_orders
        WHERE out_trade_no = $1
        """,
        out_trade_no,
    )
    return dict(rows[0]) if rows else None


def _mismatch_reason(
    *,
    order: Any,
    paid_amount_fen: int | None,
    app_id: str | None,
    seller_id: str | None,
) -> str | None:
    """官方要求的到账校验：金额、收款应用、收款方。任一不符都不发放。

    app_id / seller_id 为空时不判（查单应答里不一定带）；有值就必须匹配下单时的记录。
    """
    if paid_amount_fen is None:
        return "amount_missing"
    if paid_amount_fen != int(_field(order, "amount_fen") or 0):
        return "amount_mismatch"
    expected_app = str(_field(order, "app_id") or "")
    if app_id and expected_app and app_id != expected_app:
        return "app_id_mismatch"
    expected_seller = str(_field(order, "seller_id") or "")
    if seller_id and expected_seller and seller_id != expected_seller:
        return "seller_id_mismatch"
    return None


async def settle_paid_order(
    *,
    out_trade_no: str,
    trade_no: str | None,
    trade_status: str,
    paid_amount_fen: int | None,
    success_time: datetime | None,
    payload: dict[str, Any],
    app_id: str | None = None,
    seller_id: str | None = None,
    notify_id: str | None = None,
) -> dict[str, Any]:
    """幂等结算一笔已支付订单：校验 → 单事务发放权益 → 置 granted。

    回调与主动查单共用。返回 ``{"status": ..., "replay": bool}``。
    校验不过的订单落 failed（钱已付、货未发），由后台在支付宝商家平台原路退款。
    """
    if trade_status not in PAID_TRADE_STATUSES:
        return {"status": "ignored", "replay": False}
    payload_json = json.dumps(safe_payload(payload), ensure_ascii=False)
    granted_now = False
    user_id: str | None = None
    grants_vip = False
    product_id = ""

    async with db.tx() as tx:
        rows = await tx.query_raw(
            """
            SELECT user_id, product_id, status, amount_fen, vip_days, ticket_amount,
                   app_id, seller_id
            FROM alipay_orders
            WHERE out_trade_no = $1
            FOR UPDATE
            """,
            out_trade_no,
        )
        if not rows:
            # 不是我方订单号：同一应用下的其它业务或伪造，交给调用方决定。
            return {"status": "unknown_order", "replay": False}

        order = rows[0]
        user_id = str(_field(order, "user_id"))
        status = str(_field(order, "status"))
        vip_days = int(_field(order, "vip_days") or 0)
        ticket_amount = int(_field(order, "ticket_amount") or 0)
        grants_vip = vip_days > 0
        product_id = str(_field(order, "product_id"))

        if status in _NO_GRANT_STATUSES:
            return {"status": status, "replay": True}
        if status == STATUS_CLOSED:
            logger.warning(
                "alipay paid after local close order=%s",
                out_trade_no,
                extra={
                    "event": "alipay_paid_after_close",
                    "out_trade_no": out_trade_no,
                    "user_id": user_id,
                },
            )

        mismatch = _mismatch_reason(
            order=order, paid_amount_fen=paid_amount_fen, app_id=app_id, seller_id=seller_id
        )
        if mismatch is None and str(_field(order, "product_id")) == catalog.TRIAL_PRODUCT_ID:
            # 下单时的检查挡不住"先下两单再分别付款"，也挡不住下单后在别的渠道
            # 先体验或买了会员：这里在钱包行锁内按下单时同一判据复核，不满足就
            # 不发放、落 failed，由后台原路退回。
            await wallet.ensure_wallet(user_id, client=tx)
            locked = await tx.query_raw(
                "SELECT vip_trial_used, vip_until FROM user_wallets WHERE user_id = $1 FOR UPDATE",
                user_id,
            )
            if locked and not wallet.vip_trial_available_from_row(locked[0]):
                mismatch = "trial_already_used"
        if mismatch is not None:
            await tx.execute_raw(
                """
                UPDATE alipay_orders
                SET status = 'failed', trade_status = $2,
                    paid_amount_fen = $3, fail_reason = $7,
                    trade_no = COALESCE($4, trade_no),
                    notify_id = COALESCE($5, notify_id),
                    success_time = COALESCE($8::timestamp, success_time),
                    raw_payload = $6::jsonb, updated_at = CURRENT_TIMESTAMP
                WHERE out_trade_no = $1
                """,
                out_trade_no,
                trade_status,
                paid_amount_fen,
                trade_no,
                notify_id,
                payload_json,
                mismatch,
                _naive(success_time),
            )
            log = logger.warning if mismatch == "trial_already_used" else logger.error
            log(
                "alipay settle rejected %s order=%s",
                mismatch,
                out_trade_no,
                extra={
                    "event": "alipay_settle_rejected",
                    "reason": mismatch,
                    "out_trade_no": out_trade_no,
                    "user_id": user_id,
                },
            )
            return {"status": STATUS_FAILED, "replay": False}

        if ticket_amount > 0:
            await wallet.credit_tickets(
                user_id,
                ticket_amount,
                source=catalog.SOURCE_ALIPAY,
                source_id=out_trade_no,
                metadata={
                    "product_id": str(_field(order, "product_id")),
                    "provider": catalog.PROVIDER_ALIPAY,
                    "trade_no": trade_no,
                },
                client=tx,
            )
        if str(_field(order, "product_id")) == catalog.TRIAL_PRODUCT_ID:
            await tx.execute_raw(
                """
                UPDATE user_wallets
                SET vip_trial_used = TRUE, updated_at = CURRENT_TIMESTAMP
                WHERE user_id = $1
                """,
                user_id,
            )

        await tx.execute_raw(
            """
            UPDATE alipay_orders
            SET status = 'granted', trade_status = $2,
                trade_no = COALESCE($3, trade_no),
                paid_amount_fen = COALESCE($4, paid_amount_fen),
                success_time = COALESCE($5::timestamp, success_time),
                granted_at = CURRENT_TIMESTAMP,
                closed_at = NULL,
                wallet_ledger_source_id = $1,
                notify_id = COALESCE($6, notify_id),
                fail_reason = NULL,
                raw_payload = $7::jsonb,
                updated_at = CURRENT_TIMESTAMP
            WHERE out_trade_no = $1
            """,
            out_trade_no,
            trade_status,
            trade_no,
            paid_amount_fen,
            _naive(success_time),
            notify_id,
            payload_json,
        )
        if grants_vip:
            # vip_until 由 entitlements 从所有渠道的已发放订单重算，不就地累加。
            await recompute_vip_entitlements(user_id, client=tx, clear_lapse=False)
        granted_now = True

    if granted_now and grants_vip and user_id is not None:
        # 与 Apple / 微信一致：VIP 到账后立即发当月权益，失败不影响已生效 VIP。
        fire_background(_grant_vip_monthly_safe(user_id))
    # 走到这里一定是本次调用刚置为 granted；沙箱联调不是真实收款，不推。
    if not settings.alipay_use_sandbox:
        product = catalog.product_for(product_id)
        fire_background(admin_alerts.notify_payment_succeeded(
            provider=catalog.PROVIDER_ALIPAY,
            order_id=out_trade_no,
            user_id=user_id,
            amount_text=admin_alerts.fen_text(paid_amount_fen or 0),
            product_title=product.title if product else product_id,
        ))

    logger.info(
        "alipay grant ok order=%s user=%s",
        out_trade_no,
        (user_id or "")[:8],
        extra={
            "event": EVT_PAYMENT_GRANT,
            "provider": catalog.PROVIDER_ALIPAY,
            "out_trade_no": out_trade_no,
            "user_id": user_id,
        },
    )
    return {"status": STATUS_GRANTED, "replay": False}


async def _grant_vip_monthly_safe(user_id: str) -> None:
    try:
        await vip_grants.grant_monthly(user_id)
    except Exception:
        logger.exception("alipay monthly vip grant failed user=%s", user_id[:8])


async def mark_order_closed(out_trade_no: str, *, reason: str) -> None:
    """只关未支付订单。已支付/已发放的订单绝不被关单逻辑改状态。"""
    await db.execute_raw(
        """
        UPDATE alipay_orders
        SET status = 'closed', closed_at = CURRENT_TIMESTAMP,
            fail_reason = $2, updated_at = CURRENT_TIMESTAMP
        WHERE out_trade_no = $1 AND status = 'created'
        """,
        out_trade_no,
        reason,
    )
