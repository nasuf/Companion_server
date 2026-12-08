from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.admin import payment_audit
from app.api.jwt_auth import require_admin_jwt
from app.models.alipay import (
    AdminAlipayOrderList,
    AdminAlipayRefundRequest,
    AdminAlipayRefundResponse,
)
from app.services.payments import audit
from app.services.payments.alipay import admin as alipay_admin
from app.services.payments.alipay import refunds
from app.services.payments.alipay.errors import (
    AlipayConfigError,
    AlipayOrderStateError,
    AlipaySignatureError,
    AlipayUpstreamError,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin-api/alipay",
    tags=["admin", "alipay"],
    dependencies=[Depends(require_admin_jwt)],
)
payment_audit.register(router, channel=audit.ALIPAY, bill_channel="alipay")


@router.get("/orders", response_model=AdminAlipayOrderList)
async def list_orders(
    status: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    query: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    return await alipay_admin.list_orders(
        status=status, user_id=user_id, query=query, limit=limit, offset=offset
    )


@router.post("/refunds", response_model=AdminAlipayRefundResponse)
async def refund_order(
    data: AdminAlipayRefundRequest,
    payload: dict = Depends(require_admin_jwt),
):
    """人工全额退款（内测规则：未使用的可全额退）。

    这是一次**不可逆的出款**：金额取订单实付，前端只传订单号；同一订单已有
    进行中的退款单时沿用原退款请求号重提，支付宝保证同一请求号只退一次。
    """
    actor_id = str(payload.get("sub") or "")
    try:
        result = await alipay_admin.refund_order(
            out_trade_no=data.out_trade_no, actor_id=actor_id, reason=data.reason
        )
    except AlipayOrderStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except AlipayConfigError as exc:
        logger.exception("alipay refund misconfigured")
        raise HTTPException(status_code=503, detail="alipay_unavailable") from exc
    except (AlipayUpstreamError, AlipaySignatureError) as exc:
        if isinstance(exc, AlipayUpstreamError) and refunds.is_rejected(exc):
            logger.warning("alipay refund rejected: %s", exc.sub_code or exc.code)
            raise HTTPException(
                status_code=502, detail=f"alipay_refund_failed:{exc.sub_code or exc.code}"
            ) from exc
        # 超时 / 系统错误 / 应答验签失败：支付宝可能已受理，退款单留在 pending，
        # cron 按原请求号查询 / 重提收尾。
        logger.warning("alipay refund result uncertain: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="alipay_refund_uncertain") from exc
    return AdminAlipayRefundResponse(**result)
